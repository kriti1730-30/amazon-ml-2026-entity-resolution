"""Record normalization ("cleaning") for business names and addresses.

Design goals (from EDA):
  * S1 is clean; S2/S3 carry noise: case, accents injected, OCR digits (1<->l, 0<->o), legal-suffix variants,
    web/handle forms, DBA/pipe alternatives, "(ID: n)" tags, honorifics, "null" tokens, native Indic scripts,
    abbreviations, reordered components.
  * Native-script names are token-by-token transliterations -> learned dictionary (learn_dicts.py) with a
    rule-based romanizer fallback that works for all 9 Indic scripts via the ISCII-aligned Unicode offsets.
  * Nothing here is country-specific; the same rules run on every record (incl. unseen France).
"""
import re
import unicodedata
from functools import lru_cache

# ----------------------------------------------------------------------------------------------------------
# Regexes
# ----------------------------------------------------------------------------------------------------------
INDIC = re.compile("[ऀ-ൿ]")
SPLIT = re.compile(r"[\s!-/:-@\[-`{-~‘’“”–—°º«»]+")  # ASCII punct + quotes/dashes
ID_TAG = re.compile(r"\(\s*id\s*[:#]?\s*\d+\s*\)", re.I)
DOTTED = re.compile(r"\b((?:[A-Za-z]\.){2,}[A-Za-z]?)\.?")  # l.l.c. / p.c. / s.a.r.l.
APOS = re.compile(r"(?<=\w)['’](?=\w)")
WEB = re.compile(r"(?i)^\s*(?:https?://)?(?:www\.)?([a-z0-9À-ɏ\-]+(?:\.[a-z0-9\-]+)*)\.(?:com|in|co\.in|co|net|org|fr|biz|info|us|io)\s*$")
HANDLE = re.compile(r"^\s*@([\wÀ-ɏ]+)\s*$")
DBA = re.compile(r"(?i)\s+(?:dba|d/b/a|t/a|aka|a/k/a|trading as)\s+")
DIGIT = re.compile(r"\d+")
ORD_SFX = re.compile(r"^\d+(st|nd|rd|th|er|e|eme|ème)$")

LEGAL = {
    "inc": "inc", "incorporated": "inc", "llc": "llc", "lc": "llc", "ltd": "ltd", "limited": "ltd", "pvt": "pvt",
    "private": "pvt", "corp": "corp", "corporation": "corp", "co": "co", "company": "co", "cos": "co", "llp": "llp",
    "lp": "lp", "plc": "plc", "pc": "pc", "pllc": "pllc", "pa": "pa", "public": "public",
    "sarl": "sarl", "sas": "sas", "sasu": "sas", "sa": "sa", "eurl": "eurl", "sci": "sci", "ei": "ei", "snc": "snc",
    "gmbh": "gmbh", "ag": "ag", "bv": "bv", "nv": "nv",
}
STOP = {"the", "and", "of", "de", "du", "des", "la", "le", "les", "et", "a", "an", "l", "d"}
HONORIFIC = {"mr", "mrs", "ms", "dr", "smt", "ms", "messrs", "m/s", "mme", "mlle", "m"}
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "4": "a", "7": "t"})

ADDR_CANON = {
    # street types (US / IN / FR); both sides map to the same canonical token
    "street": "st", "str": "st", "st": "st", "avenue": "ave", "ave": "ave", "av": "ave", "avn": "ave",
    "road": "rd", "rd": "rd", "drive": "dr", "dr": "dr", "court": "ct", "ct": "ct", "lane": "ln", "ln": "ln",
    "boulevard": "blvd", "blvd": "blvd", "bd": "blvd", "bld": "blvd", "bvd": "blvd", "highway": "hwy", "hwy": "hwy",
    "parkway": "pkwy", "pkwy": "pkwy", "place": "pl", "pl": "pl", "circle": "cir", "cir": "cir", "trail": "trl",
    "trl": "trl", "terrace": "ter", "square": "sq", "sq": "sq", "crossing": "xing", "xing": "xing",
    "suite": "ste", "ste": "ste", "apartment": "apt", "apartments": "apt", "apt": "apt", "apts": "apt",
    "building": "bldg", "bldg": "bldg", "floor": "fl", "flr": "fl", "fl": "fl", "unit": "unit",
    "north": "n", "south": "s", "east": "e", "west": "w", "northeast": "ne", "northwest": "nw",
    "southeast": "se", "southwest": "sw", "near": "nr", "nr": "nr", "opposite": "opp", "opp": "opp",
    "number": "no", "no": "no", "nos": "no", "mount": "mt", "mt": "mt", "saint": "saint", "sainte": "sainte",
    "rue": "rue", "r": "rue", "impasse": "imp", "imp": "imp", "allee": "all", "allees": "all", "chemin": "chem",
    "ch": "chem", "chem": "chem", "route": "rte", "rte": "rte", "quai": "quai", "cours": "crs", "crs": "crs",
    "faubourg": "fbg", "fbg": "fbg", "residence": "res", "res": "res", "lieu": "lieu", "dit": "dit",
    "marg": "marg", "mrg": "marg", "nagar": "nagar", "ngr": "nagar", "colony": "colony", "col": "colony",
    "sector": "sec", "sec": "sec", "plot": "plot", "house": "h", "h": "h", "hno": "h", "hn": "h",
}
ORDINAL_WORDS = {
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th", "sixth": "6th",
    "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th", "eleventh": "11th", "twelfth": "12th",
    "thirteenth": "13th", "fourteenth": "14th", "fifteenth": "15th", "sixteenth": "16th", "seventeenth": "17th",
    "eighteenth": "18th", "nineteenth": "19th", "twentieth": "20th",
}
ADDR_NOISE = {"null", "none", "nan", "na"}

# ----------------------------------------------------------------------------------------------------------
# Generic Indic romanizer (fallback when a native token is not in the learned dictionary)
# All 9 Indic blocks share the ISCII layout, so we shift every script onto Devanagari and use one table.
# ----------------------------------------------------------------------------------------------------------
_CONS = dict(zip(range(0x915, 0x93A), "k kh g gh ng ch chh j jh ny t th d dh n t th d dh n n p ph b bh m y r r l l l v sh sh s h".split()))
_CONS.update({0x958: "q", 0x959: "kh", 0x95A: "g", 0x95B: "z", 0x95C: "r", 0x95D: "rh", 0x95E: "f", 0x95F: "y"})
_VOW = dict(zip(range(0x904, 0x915), "e a aa i ee u oo ri li e e e ai o o o au".split()))
_MATRA = dict(zip(range(0x93E, 0x94D), "aa i ee u oo ri ri e e e ai o o o au".split()))
_BLOCKS = [(0x900, 0x97F), (0x980, 0x9FF), (0xA00, 0xA7F), (0xA80, 0xAFF), (0xB00, 0xB7F), (0xB80, 0xBFF),
           (0xC00, 0xC7F), (0xC80, 0xCFF), (0xD00, 0xD7F)]
_CHILLU = {0xD7A: "n", 0xD7B: "n", 0xD7C: "r", 0xD7D: "l", 0xD7E: "l", 0xD7F: "k", 0x9CE: "t"}


def romanize_indic(word):
    """Romanize a native-script Indian word into Latin letters (fallback when the learned dictionary lacks it)."""
    out, pending_a = [], False
    for ch in word:
        cp = ord(ch)
        if cp in _CHILLU:
            if pending_a: out.append("a")
            out.append(_CHILLU[cp]); pending_a = False; continue
        for lo, hi in _BLOCKS:
            if lo <= cp <= hi:
                cp = cp - lo + 0x900
                break
        else:
            if pending_a: out.append("a")
            out.append(ch.lower()); pending_a = False; continue
        if cp in _CONS:
            if pending_a: out.append("a")
            out.append(_CONS[cp]); pending_a = True
        elif cp in _MATRA:
            out.append(_MATRA[cp]); pending_a = False
        elif cp == 0x94D:  # virama
            pending_a = False
        elif cp in (0x901, 0x902, 0xA70):  # candrabindu / anusvara / tippi
            if pending_a: out.append("a")
            out.append("n"); pending_a = False
        elif cp == 0x903:
            if pending_a: out.append("a")
            out.append("h"); pending_a = False
        elif cp in _VOW:
            if pending_a: out.append("a")
            out.append(_VOW[cp]); pending_a = False
        elif 0x966 <= cp <= 0x96F:
            if pending_a: out.append("a")
            out.append(str(cp - 0x966)); pending_a = False
        # nukta, avagraha, addak etc. ignored
    return "".join(out)  # final schwa dropped (schwa deletion)


_SKEL_SUBS = [("ph", "f"), ("ck", "k"), ("q", "k"), ("x", "ks"), ("w", "v"), ("z", "j"), ("c", "k"), ("y", "i")]
_VOWELS = re.compile(r"[aeiou]")
_DOUBLE = re.compile(r"(.)\1+")


@lru_cache(maxsize=1 << 20)
def skeleton(tok):
    """Phonetic consonant skeleton used to compare romanized native words with English words."""
    t = tok.lower()
    for a, b in _SKEL_SUBS:
        t = t.replace(a, b)
    t = t.replace("h", "") if len(t) > 1 else t
    return _DOUBLE.sub(r"\1", t[:1] + _VOWELS.sub("", t[1:]))


def strip_accents(s):
    """Remove accents (é -> e); plain ASCII strings are returned unchanged."""
    if s.isascii():
        return s
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# ----------------------------------------------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------------------------------------------
F_NATIVE, F_WEB, F_ALT, F_IDTAG, F_HONOR, F_LEET, F_UNKNATIVE = 1, 2, 4, 8, 16, 32, 64


def _name_tokens(s, tdict, flags):
    """Split a business name into clean lower-case tokens,
    fixing abbreviations, OCR digits and Indic words and recording noise flags.
    """
    s = DOTTED.sub(lambda m: m.group(1).replace(".", ""), s)
    s = APOS.sub("", s).replace("&", " and ")
    toks = []
    for w in SPLIT.split(s):
        if not w:
            continue
        if INDIC.search(w):
            flags[0] |= F_NATIVE
            t = tdict.get(w)
            if t is None:
                flags[0] |= F_UNKNATIVE
                t = romanize_indic(w)
            toks.extend(t.split())
            continue
        w = strip_accents(w).lower()
        if any(c.isdigit() for c in w) and sum(c.isalpha() for c in w) >= 3 and not ORD_SFX.match(w):
            w2 = w.translate(LEET)
            if w2.isalpha():
                w = w2; flags[0] |= F_LEET
        toks.append(w)
    # drop leading honorifics
    while len(toks) > 1 and toks[0] in HONORIFIC:
        toks = toks[1:]; flags[0] |= F_HONOR
    # collapse consecutive duplicates ("MINCTO, MINCTO")
    ded = []
    for t in toks:
        if not ded or ded[-1] != t:
            ded.append(t)
    return ded


def split_name(tokens):
    """Separate name tokens into the core name and the legal form (llc, pvt ltd, sarl, ...)."""
    core, legal = [], []
    for t in tokens:
        if t in LEGAL:
            legal.append(LEGAL[t])
        elif t not in STOP:
            core.append(t)
    return core, legal


def normalize_name(raw, tdict):
    """Returns (core, legal, alt_core, web_stem, flags). Strings are space-joined tokens."""
    flags = [0]
    s = unicodedata.normalize("NFKC", raw)
    if ID_TAG.search(s):
        s = ID_TAG.sub(" ", s); flags[0] |= F_IDTAG
    parts = [p for p in re.split(r"\s*\|\s*", s) if p.strip()]
    main_parts, web_stem = [], ""
    for p in parts:
        m = WEB.match(p) or HANDLE.match(p)
        if m:
            flags[0] |= F_WEB
            web_stem = re.sub(r"[^a-z0-9]", "", strip_accents(m.group(1)).lower().split(".")[0])
        else:
            main_parts.append(p)
    alt = ""
    if main_parts:
        dba = DBA.split(main_parts[0])
        if len(dba) > 1:
            flags[0] |= F_ALT
            main_parts = [dba[1]] + main_parts[1:]
            alt = dba[0]
        if len(main_parts) > 1:
            flags[0] |= F_ALT
            alt = (alt + " " + " ".join(main_parts[1:])).strip()
    main = main_parts[0] if main_parts else ""
    core, legal = split_name(_name_tokens(main, tdict, flags))
    alt_core = split_name(_name_tokens(alt, tdict, flags))[0] if alt else []
    return " ".join(core), " ".join(legal), " ".join(alt_core), web_stem, flags[0]


# ----------------------------------------------------------------------------------------------------------
# Addresses
# ----------------------------------------------------------------------------------------------------------
A_EMPTY, A_NULL, A_NATIVE = 1, 2, 4


def normalize_address(raw, tdict, region_alias):
    """Returns (tokens, numbers, flags). tokens: canonical tokens joined by ' ' with ' , ' between components."""
    flags = 0
    s = unicodedata.normalize("NFKC", raw).strip()
    if not s:
        return "", "", A_EMPTY
    comps = []
    for c in s.split(","):
        c = c.strip().strip('"').strip()
        if not c:
            continue
        key = strip_accents(c).lower() if not INDIC.search(c) else c
        if key in region_alias:
            c = region_alias[key]
        toks = []
        for w in SPLIT.split(c):
            if not w:
                continue
            if INDIC.search(w):
                flags |= A_NATIVE
                w = tdict.get(w) or romanize_indic(w)
            w = strip_accents(w).lower()
            if w in ADDR_NOISE:
                flags |= A_NULL
                continue
            w = ORDINAL_WORDS.get(w, w)
            w = ADDR_CANON.get(w, w)
            toks.append(w)
        if toks and toks[-1] == "city" and len(toks) > 1:
            toks = toks[:-1]
        if toks:
            comps.append(" ".join(toks))
    txt = " , ".join(comps)
    nums = [n.lstrip("0") or "0" for n in DIGIT.findall(txt)]
    if not comps:
        flags |= A_EMPTY
    return txt, " ".join(nums), flags
