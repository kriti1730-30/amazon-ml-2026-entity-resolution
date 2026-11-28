"""Subword-aware character tokenizer for the neural name encoder (nn_pair.py).

Design choices (inputs are already normalized by normalize.py: lowercase a-z, 0-9, space, '|' between the core name and
the legal form, <= ~56 characters):
* The sequence unit is the CHARACTER: typos / OCR confusions / truncations change one position instead of the whole
  token, and the vocabulary is tiny (39 symbols) so nothing is out-of-vocabulary.
* Each character additionally carries the id of the BPE SUBWORD it belongs to. BPE merges are learned on S1 names
  (clean, one per entity) with an end-of-word marker, so frequent units ('hold', 'ings</w>', 'enter', 'prises</w>')
  get their own embeddings and can carry meaning (sibling qualifiers, legal forms), while rare or misspelt words fall
  back to smaller pieces / single characters - graceful degradation instead of an <unk>.
* encode() returns two aligned id arrays (char ids, subword ids); decode() inverts either representation back to text
  (char ids -> string; subword ids -> pieces joined, '</w>' -> space), which is how the vocabulary was inspected.
"""
import json
from collections import Counter, defaultdict

EOW = "</w>"


class SubwordCharTokenizer:
    """Character tokenizer with BPE sub-word pieces learned on S1 names
    (each character gets its own id and its piece id).
    """
    PAD, UNK = 0, 1

    def __init__(self, chars=None, merges=None):
        """Build the id tables from the character set and the learned BPE merges."""
        self.chars = sorted(set(chars or []) | {" "})
        self.cid = {c: i + 2 for i, c in enumerate(self.chars)}
        self.merges = [tuple(m) for m in (merges or [])]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        pieces = sorted({a + b for a, b in self.merges} | set(self.chars) | {c + EOW for c in self.chars})
        self.pieces = pieces
        self.sid = {p: i + 2 for i, p in enumerate(pieces)}          # 0 pad, 1 = space / separator / unknown piece
        self._cache = {}

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, texts, n_merges=2000, min_freq=5):
        """Learn BPE merges from a list of names (most frequent adjacent pairs first)."""
        words = Counter(w for t in texts for w in t.replace("|", " ").split())
        chars = sorted({ch for t in texts for ch in t} - {" "})
        vocab = {tuple(w[:-1]) + (w[-1] + EOW,): f for w, f in words.items() if f >= min_freq and w}
        seqs = list(vocab.items())
        pair_cnt = Counter(); where = defaultdict(set)
        for i, (s, f) in enumerate(seqs):
            for p in zip(s, s[1:]):
                pair_cnt[p] += f; where[p].add(i)
        merges = []
        for _ in range(n_merges):
            if not pair_cnt:
                break
            best, cnt = pair_cnt.most_common(1)[0]
            if cnt < min_freq:
                break
            merges.append(best)
            for i in list(where[best]):
                s, f = seqs[i]
                for p in zip(s, s[1:]):                              # remove old pair counts of this word
                    pair_cnt[p] -= f
                    if pair_cnt[p] <= 0:
                        del pair_cnt[p]
                    where[p].discard(i)
                out, j = [], 0
                while j < len(s):
                    if j + 1 < len(s) and (s[j], s[j + 1]) == best:
                        out.append(s[j] + s[j + 1]); j += 2
                    else:
                        out.append(s[j]); j += 1
                s = tuple(out); seqs[i] = (s, f)
                for p in zip(s, s[1:]):
                    pair_cnt[p] += f; where[p].add(i)
            where.pop(best, None)
        return cls(chars, merges)

    # ---------------------------------------------------------------- encoding
    def word_pieces(self, w):
        """Split one word into its BPE pieces (cached)."""
        if w in self._cache:
            return self._cache[w]
        s = list(w[:-1]) + [w[-1] + EOW]
        while len(s) > 1:
            ranks = [(self.rank.get((a, b), 1 << 30), k) for k, (a, b) in enumerate(zip(s, s[1:]))]
            r, k = min(ranks)
            if r == 1 << 30:
                break
            s[k:k + 2] = [s[k] + s[k + 1]]
        self._cache[w] = s
        return s

    def encode(self, text, max_len=56):
        """-> (char_ids, subword_ids), aligned per character, truncated to max_len."""
        c_ids, s_ids = [], []
        for tok in text.split(" "):
            if not tok:
                continue
            if c_ids:
                c_ids.append(self.cid[" "]); s_ids.append(1)
            if tok == "|":
                c_ids.append(self.cid.get("|", self.UNK)); s_ids.append(1); continue
            for piece in self.word_pieces(tok):
                pid = self.sid.get(piece, 1)
                for ch in piece.replace(EOW, ""):
                    c_ids.append(self.cid.get(ch, self.UNK)); s_ids.append(pid)
        return c_ids[:max_len], s_ids[:max_len]

    # ---------------------------------------------------------------- decoding
    def decode_chars(self, c_ids):
        """Character ids back to text (debugging helper)."""
        inv = {i: c for c, i in self.cid.items()}
        return "".join(inv.get(i, "?") if i != self.UNK else " " for i in c_ids if i != self.PAD)

    def decode_pieces(self, s_ids):
        """Piece ids back to the list of pieces (debugging helper)."""
        inv = {i: p for p, i in self.sid.items()}
        out, prev = [], None
        for i in s_ids:                                              # consecutive equal ids = one piece
            if i == self.PAD or i == prev:
                prev = i; continue
            out.append(" " if i == 1 else inv.get(i, "?")); prev = i
        return "".join(out).replace(EOW, " ").replace("  ", " ").strip()

    def save(self, path):
        """Save the tokenizer (characters + merges) as JSON."""
        json.dump({"chars": self.chars, "merges": self.merges}, open(path, "w"))

    @classmethod
    def load(cls, path):
        """Load a tokenizer saved with save()."""
        d = json.load(open(path))
        return cls(d["chars"], d["merges"])

    @property
    def n_chars(self):
        """Character vocabulary size (incl. padding and unknown)."""
        return len(self.chars) + 2

    @property
    def n_pieces(self):
        """Sub-word piece vocabulary size (incl. padding and unknown)."""
        return len(self.pieces) + 2
