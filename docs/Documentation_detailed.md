# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** ChatpateOutliers  
**Team Members:** Kriti Kumari (Team Leader), Chanchal Vyas, Shivani Singh  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
We resolve each Source-1 business against the noisy Source-2/Source-3 records with a classic but carefully engineered
**blocking → pairwise classifier → one-to-one assignment** pipeline: rarity-ordered composite keys with a hashed
IDF retrieval produce ~29 candidates per S1 entity. A LightGBM model with 90 name / address / house-number / candidate-graph
features, two of them produced by our own **Siamese character/subword BiLSTM**, scores them; the ~9 % of pairs
where it is uncertain are re-scored by **attention cross-encoders** (stage 2: a from-scratch ESIM BiLSTM and a fine-tuned
multilingual DistilBERT), and each record is assigned to at most one S1 entity only when the model is confident and unambiguous
(threshold tuned for macro-F0.5). The key innovations are (i) decoding the data generator's **adversarial "sibling"
businesses** (house number shifted by a fixed offset set, qualifier/legal-form/word swaps) into explicit features,
(ii) **learned (not hand-written) normalization**, including a transliteration dictionary for Indian native-script names
and address-alias maps, and (iii) **label-free test-time adaptation** for the unseen country (France): self-aligned
address aliases, self-trained word log-odds, a word-substitution sibling filter and pseudo-label self-training. All of
it uses only the provided data. Validation macro-F0.5 is **0.9892**; the public leaderboard score went from 0.968 to **0.988429**.

---

## 2. Methodology

### 2.1 Problem Analysis
Exploratory analysis of the labelled training set (scripts in `src/`, results summarised here):

* **Ground-truth structure.** The labels are a strict partition: every S2/S3 record belongs to at most one S1 entity.
  S1 and its matches are always in the same country. 5.6 % of S1 entities are singletons. A matched S1 has on average
  1.67 S2 + 1.79 S3 copies (0–11). This justifies a *one-S1-per-record* decision rule.
* **Distractors are adversarial "siblings".** ~26 % of S2/S3 records match nothing. Most are near-copies of a real S1:
  * the **house number shifted by an offset from {1,2,3,4,5,7,9,11,13,21}** (or kept);
  * a qualifier word added (group, holdings, partners, west, uptown …);
  * the legal form swapped;
  * one name word substituted.

  78 % of S1 entities have such a sibling. Name alone is not unique (36–64 % of core names are shared by several S1
  entities); name + address is.
* **Noise on true copies.**
  * *Case and characters:* case changes, token re-ordering, typos and OCR confusions (1↔l, 0↔o, 5↔s …), injected accents.
  * *Legal forms:* expanded or dropped (Pvt Ltd ↔ Private Limited, SARL, LLC …).
  * *Replaced names:* web-domain / @handle names (`logisticsstar.com`), acronyms (`MSC` for *Maison de Santé Chasse*),
    brand / DBA names, `(ID: n)` tags, honorifics, "null".
  * *Addresses:* empty for ~3–4 % of records, components re-ordered, US state code ↔ name, "CITY" suffixes, city
    aliases, **truncated house numbers** (last digit dropped).
* **Languages.** Indian names in S2/S3 are often written in the state's native script (≈24 % of S2 and 13 % of S3 India
  records: Devanagari, Tamil, Bengali, Kannada, Malayalam, Gurmukhi, Gujarati …). They are **token-by-token
  transliterations** of the English name (100 % token-alignable on train). French test records carry accents and French
  address vocabulary.
* **Train → test shift (found through label-free diagnostics and leaderboard feedback).**
  * The test set has **more distractors**: 5.8 vs 4.7 records per S1, i.e. ~1.9× the distractor density.
  * Siblings come in **clusters** that corroborate each other.
  * **France is unseen** in training (the country set is open), and has many *same-number word-substitution* siblings.

### 2.2 Solution Strategy
**Approach Type:** Blocking + gradient-boosted pair classifier + constrained assignment, with label-free test-time
adaptation.  
**Core Innovation:**
1. Generator-aware features: sibling house-number offsets, number edit types, learned word and legal-form log-odds.
2. Normalization learned from the training pairs (transliteration dictionary, address aliases).
3. Validation-backed, label-free adaptation to the test distribution and the unseen country, using exact-vs-shifted
   house-number statistics as a free supervisory signal.

Every stage has its own metric (blocking recall ceiling / oracle F0.5, pair ROC-AUC / log-loss, macro-F0.5 at the
decision) on a **leak-free validation split**. The split takes 3 % of S1 entities (`id % 100 < 3`) plus *all* records that
have any of them among their candidates, so the one-record-one-S1 decision is evaluated exactly as at test time.

---

## 3. Candidate Generation (Blocking)

**Normalization first (`normalize.py`, `learn_dicts.py`, `prepare.py`, `self_align.py`).**
* *Names* are reduced to a core:
  * case, accents and punctuation folded;
  * leet/OCR characters mapped back;
  * web domains and handles stemmed;
  * legal forms canonicalised into a separate field (LLC, Pvt Ltd, SARL …);
  * honorifics and ID tags removed.
* *Native-script tokens* are mapped to Latin with a **dictionary learned from train pairs** (1,347 tokens, 98.8 %
  consistent, covering 96.4 % of test native tokens). A rule-based ISCII-offset romanizer and a phonetic skeleton handle
  the remaining tokens.
* *Addresses:* components are canonicalised with a learned alias map (927 aliases, e.g. `mh → maharashtra`,
  `north carolina → nc`), and house numbers are extracted.
* *Test-only aliases:* for the test set, `self_align.py` mines additional aliases *without labels* from near-certain
  pairs, e.g. `nord → hauts de france` and `gironde → nouvelle aquitaine`. A component the S1 table itself uses is
  never rewritten.

**Blocking keys used (`blocking.py`):**
* *Families:* name tokens (`n:`), first name token (`nf:`), name bigrams (`nn:`), house number (`#:`), name+number
  (`n#:`), web stem + number (`w#:`), address tokens (`a:`), name+address (`na:`, `wa:`, `aa:`) and alternative
  (transliterated) name forms (`x:`).
* *Selection:* keys are chosen **by rarity**, the rarest first. The key budget is asymmetric: S1 entities get more keys
  than records, which recovers truncated / partial record addresses.
* *Scoring:* keys are hashed (24-bit) into a sparse TF-IDF matrix. Each record retrieves its **top-10 S1 entities by
  cosine similarity within the same country**, with very frequent keys pruned (`max_df = 300`). The **top-5** feed the
  model.

**Candidate pairs generated:** 49,784,670 test pairs (≈28.7 per S1 entity, 1,732,544 S1 entities, 9,969,589 S2/S3
records) — `output/candidate_pairs.tsv`. Every submitted match is one of these pairs.

**How we ensured true matches were not lost:**
* **Measuring the ceiling.** We tracked the blocking recall ceiling on validation at every change. At K = 5 the pair
  recall is **0.978 (India) / 0.985 (US)**, and the *oracle* macro-F0.5 (perfect decisions on our candidates) is
  **0.993 / 0.995**. Recall by K: K1 0.959/0.972, K3 0.974/0.981, K5 0.978/0.985, K10 0.982/0.987.
* **Key design.** Transliteration, aliasing, the asymmetric key budgets and rarity ordering were each added to close a
  measured recall gap.
* **A bug found through this metric.** An in-place `sum_duplicates` row drift in the sparse matrix had silently dropped
  recall to 2 %.
* **What remains missed.** Most remaining misses are records with an **empty address** whose name is shared by several S1
  entities. These are ambiguous for any method: only 1–3 % of them have a name that is unique among S1 entities.

---

## 4. Matching Model

**Features used (90, `features.py`, `dataset.py`, `llr.py`, `numedit.py`, `nn_pair.py`):**
- **Name features:** Levenshtein ratio, token-sort / token-set / partial ratios, Jaro-Winkler, token Jaccard, lengths,
  extra / missing tokens, first-token and core equality, phonetic-skeleton equality, IDF coverage of either side, IDF mass
  of extra tokens, rarest-token document frequency, similarity of the transliterated alternative form, and web-stem match /
  prefix. **Learned log-odds** of the added and removed words and of legal-form changes (cross-fitted on train, e.g.
  *holdings* / *group* / *west* strongly negative, *services* / *center* ≈ 0) capture the generator's qualifier siblings.
  Legal-form equality / conflict / missing / extra are also included.
- **Address features:** Levenshtein / token ratios, component and word Jaccard, extra / missing words, empty / null flags.
  House numbers are compared as a multiset (common, missing, extra, substituted) with **sibling-offset detectors**: the
  first- and last-number delta, whether it lies in the sibling offset set, and whether any substitution is a sibling offset.
  **House-number edit types** cover a truncated / deleted / inserted / substituted / transposed digit and "truncated
  sibling", because a sibling whose shifted number is later truncated looks like a truncated true copy.
- **Other (candidate-graph context):**
  * blocking score, rank, margin to the next candidate, top-1 / top-2 scores, number of close candidates;
  * whether the record is S2 or S3;
  * how many S1 entities share the name / the address, expressed relative to the country's S1 table size so they
    transfer to test tables of different size;
  * how many candidates of the record share the name;
  * noise flags (native script, unknown native token, leet, ID tag, honorific).

  Graph "corroboration" counts (how many other records vouch for the same S1) were **removed**: test siblings come in
  clusters that corroborate each other, and removing them was worth +0.0095 on the leaderboard.
- **Learned neural name-match features (`nn_pair.py`, `subword.py`):** `nn_logit` and `nn_cos` from a small Siamese
  BiLSTM (211k parameters, trained from scratch on CPU; no pretrained model).
  * *Tokenizer design:* the sequence unit is the **character**, because typos and OCR errors then change a single
    position and the 41-symbol vocabulary has no out-of-vocabulary tokens. Each character also carries the embedding of
    the **BPE subword** it belongs to (3,000 merges learned on S1 names with an end-of-word marker), so frequent units
    such as `holdings`, `enterprises`, `llc` and `infratech` get their own meaning while misspelt words degrade to
    smaller pieces (`entrparses` → `ent·r·par·ses`). `encode` returns aligned character / subword ids and `decode`
    inverts both.
  * *Encoder:* character embedding (24) + subword embedding (32) → BiLSTM (hidden 64, packed sequences) → masked
    max- and mean-pooling → 64-d vector. The pair head is an MLP over `[u, v, |u−v|, u·v]`.
  * *Leak-free stacking:* the network is trained on candidate pairs of train-split records that are in **neither** the
    LightGBM training set nor the validation set, with the generator's siblings as natural hard negatives.
  * *Result:* name-only held-out AUC 0.956. `nn_logit` became the **3rd most important** LightGBM feature, raising
    validation macro-F0.5 from 0.9864 to 0.9866 and singleton accuracy from 0.984 to 0.986 (fewer false merges), and
    the leaderboard score from 0.98438 to 0.98452.

**Stage-2 re-ranking with an attention cross-encoder (`ce_prep.py`, `cross_encoder.py`, `stage2_lgb.py`):**
* *Why a band:* pairs whose own or record-best LightGBM probability lies in **[0.003, 0.997]** are only ~9 % of the
  candidate pairs but contain **~98.5 % of all decision errors**. Only these need a second, more expensive opinion.
  That is 668k validation pairs and 4.6M of the 49.8M test pairs.
* *Cross-encoder:* an **ESIM-style attention BiLSTM** trained from scratch (539k parameters) reads the S1 record and
  the S2/S3 record **jointly**. The input is the normalized `name | legal || address`, encoded with the subword-aware
  character tokenizer.
  * Both sides are encoded by a BiLSTM (hidden 64).
  * A **soft-alignment attention** matrix aligns every character of one record with the other.
  * The aligned differences `[a, ã, a−ã, a·ã]` feed a second BiLSTM, then max/mean pooling and an MLP.

  This lets it see *which* characters were edited, a distractor-style suffix edit versus an OCR typo, which summary
  similarity scores cannot express.
* *Training data:* 357k hard band pairs selected with **out-of-fold** LightGBM scores (2-fold) on the training
  records, so the band definition is not optimistic. One CPU epoch; band AUC on its own is 0.968.
* *Combiner:* a small **stage-2 LightGBM** (31 leaves) over the 90 features + LightGBM logit + cross-encoder logit,
  trained on the validation band with **2-fold record-grouped cross-fitting**, so the reported score stays
  out-of-sample. Band AUC rises from 0.99367 to 0.99464, validation macro-F0.5 from 0.9866 to 0.9871, singleton
  accuracy at τ = 0.8 from 0.990 to 0.9915, and the leaderboard from 0.98452 to **0.98505**.
  France keeps its self-trained model, because the validation band contains no French labels.
* *Transformer cross-encoder (v14):* `distilbert/distilbert-base-multilingual-cased` (Apache-2.0, 134M parameters;
  licence checked on the model card) fine-tuned as a pair classifier.
  * *Input:* raw `name ; address` of both records, jointly, max 128 tokens.
  * *Training:* 2 epochs, batch 64, fp16, on a single 6 GB laptop GPU (RTX 3050); about 2 hours.
  * *Quality:* held-out band AUC **0.988** on its own (ESIM: 0.968). The pretrained multilingual subword model reads
    raw text including native scripts and learns the generator's edit patterns during fine-tuning.
  * *Effect:* in stage 2 its logit takes 26 % of the gain; validation rises from 0.9871 to 0.9886, singleton accuracy
    to 0.993, and the leaderboard from 0.98505 to **0.98667**.
* *Record-level competition features (v15):* each record goes to at most one S1, so stage 2 also sees, per record
  inside the band, the best *other* candidate's cross-encoder / LightGBM score, this pair's rank and its margin.
  Recall at equal precision improves (validation 0.9892, recall 0.9657 → 0.9690) and the leaderboard reaches
  **0.98752**. A larger stage-2 model (63 leaves, 1,500 rounds) gave the same score, so stage 2 is not
  capacity-limited.

**France: a French specialist and a two-vote consensus (`france_combine.py`, v16).** There are no French labels, so
the US/India-trained stage 2 cannot be applied to France directly.
* *What went wrong without French knowledge.* Label-free checks showed that it misjudged French-specific generator
  patterns:
  * it dropped true copies that carry **benign French noise suffixes** (*fils, groupe, développement, cie*…), which
    the exact-vs-shifted house-number share shows to be true-copy noise;
  * it accepted **same-name siblings at shifted numbers**.
* *The French specialist.* We fine-tuned **CamemBERT-base** (MIT, 110M; licence checked) as a cross-encoder: one
  epoch on 240k French pseudo-labelled pairs (the rule-based set verified on train) plus 240k US/India hard pairs with
  true labels. It reaches held-out AUC 0.991, and its French scores correlate only 0.64 with DistilBERT's, so it is a
  genuinely independent vote. Sentence-*similarity* models (e.g. sentence-camembert) were deliberately not used:
  they score "Rotary club" and "Rotary collectif" as near-identical, which is exactly the generator's sibling edit.
* *Decision rule.* A French band decision changes only when the stage 2 **and** CamemBERT agree, subject to three
  label-free guard rails:
  1. keep benign-suffix matches at the exact number or without a number;
  2. never add a same-name match at a sibling-shifted number;
  3. never add a single non-benign word swap.
* *Result.* The consensus mainly **adds** acronym, brand and empty names at the exact address, which is where France
  was under-accepting, and **removes** same-name siblings at other numbers. France rose from about 0.978 to about
  0.982, and the leaderboard from 0.98752 to 0.988042.
  A bolder variant changed only 18 more matches, and a stricter French threshold undid part of the gain. Both were
  rejected.
* *Second self-training round (v18).* The consensus decisions became the new French pseudo-labels (positives: best
  candidate p >= 0.9, not sibling-shifted, not a word-substitution sibling; negatives as before) and the France base
  model was retrained on them (`make_pseudo.py` with `ER_POS_P=0.9` -> `lgb_v18f`; neutral on US/India validation,
  0.9864). The saved stage 2 was re-applied on this new base (`france_rebase.py`) and the same two-vote consensus with
  guard rails was run again. Label-free check: the extra matches are again mainly brand/acronym and empty names at the
  exact address, identical names without a house number, and typo copies (fougeres / fougere); removals are same-name
  siblings at shifted numbers. Leaderboard 0.98821.

**Larger candidate lists for unmatched records (K = 10, v29).** Top entity-matching solutions (e.g. the Foursquare
Location Matching winners) keep many more candidates per record for the final model than we did (5). On validation,
18-19 % of the blocking misses sit at ranks 5-9 of the stored top-10 lists. For every record left unmatched by the
decisions above, ranks 5-9 are scored with the stage-1 model using exactly the same features (pair features, candidate
context over the 10-list, house-number edits, BiLSTM; the French model v18f with the test-adapted word log-odds for
France), and the record takes its best new S1 when p >= 0.9 and it beats its previous best (`k10_test.py`). On
validation the added matches are 95-99 % precise; on test this adds 3,645 US/India and 445 French matches (additions
only; no record receives a second S1).
* *Rejected: tri-training arbiter.* A France-only LightGBM trained on "silver" labels where the base model, the stage 2
  and CamemBERT all agree was used to break ties between the two votes. The silver labels under-represent true
  matches without a house number, so it removed ~6,400 correct no-number matches; restricted to numbered rows its
  changes were mixed, so it was not used.

**Model type:** LightGBM gradient-boosted trees (MIT) plus two fine-tuned pretrained cross-encoders, DistilBERT-multilingual
(Apache-2.0, 134M) and CamemBERT-base (MIT, 110M), and two small BiLSTMs trained from scratch; all far below the
8B-parameter limit. No external data. The stage-1 pair model below is LightGBM (a few MB).
* *Parameters:* binary log-loss, 127 leaves, learning rate 0.05, ≤ 800 rounds with early stopping on validation,
  feature / bagging fraction 0.8, L2 = 1.
* *Training data:* 450k records per country with their 5 candidates (~4.5M pairs).
* *Model comparison* on the same features (Appendix B):
  * XGBoost ties LightGBM (0.98671 vs 0.98669);
  * an MLP with BatchNorm and dropout reaches 0.9842–0.9844 (Adam ≈ AdaGrad; dropout did not help);
  * L2-logistic regression reaches 0.9729, PCA + LR 0.9689, LDA 0.9447.

  Boosted trees win because the signal is highly non-linear and interaction-driven (for example, a shifted number matters
  only when the names agree).

**Threshold selection method:**
* **Assignment rule.** Each record goes to its single most probable S1 if **p ≥ τ = 0.7** (τ maximises validation
  macro-F0.5). The record is left unmatched if the runner-up S1 also has **p ≥ 0.5**, which is precision-first
  abstention on ambiguous records.
* **Robustness to the test's distractor density.** The test has ~1.9× the training distractor density, so we rescaled
  distractor false positives ×1.6 / ×2 on validation (`shift_sim.py`). This simulation predicted every recent
  leaderboard change in sign and size (for example, predicted 0.9873 against 0.98752 actual for v15). It selects
  **τ = 0.8 for India / US** with the final stage 2; France keeps τ = 0.7.
* **Word-substitution filter.** A matched record at the S1's exact house number, whose name differs by exactly one
  swapped word, is dropped when that word is a sibling word. Sibling words are learned without labels from their
  exact-vs-shifted number share; on train this rule is ≈ 99 % precise.

**Test-time adaptation for the unseen country (label-free, test inputs only):**
1. **Address aliases:** `self_align.py` learns French region / department aliases from confident pairs.
2. **Word log-odds:** `adapt_llr.py` learns log-odds for French words the train dictionary lacks. Records at a
   sibling-offset number serve as pseudo-negatives (true only 2–10 % of the time on validation); confident exact-number
   pairs serve as pseudo-positives.
3. **Self-training:** `make_pseudo.py` builds ~2M French pairs from confident decisions. Positives are p ≥ 0.97, not
   sibling-shifted and unambiguous. Negatives are sibling-shifted with p < 0.1, the word-swap rule, and p < 0.03 away
   from the exact number. The model is retrained on US/India + these pairs.

   A first attempt with coarser rules was caught before submission. Diffing French decisions by house-number relation
   showed it dropped ~8k empty-address matches that are 99.5 % precise on validation.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro), validation:** **0.9892** (final stage 2; LightGBM alone 0.9866).
  * Pair precision 0.9989, pair recall 0.969.
  * Singleton accuracy 0.994.
  * Blocking oracle 0.993 / 0.995.

  **Public leaderboard:**

  | Version | Change | Score |
  |---|---|---|
  | v2 | first submission | 0.968 |
  | v3 | corroboration features removed, relative counts, abstention | 0.9775 |
  | v4 | French word log-odds | 0.9797 |
  | v5 | word-swap filter | 0.9836 |
  | v6b | French self-training | 0.98419 |
  | v9 | house-number edit features (India / US) | 0.98431 |
  | v9t | v9 with τ = 0.8 for India / US | 0.98438 |
  | v11 | + Siamese BiLSTM name features | 0.98446 |
  | v11t | v11 with τ = 0.75 for India / US | 0.984515 |
  | v13gt | + stage-2 attention cross-encoder (ESIM) on the uncertain band, τ = 0.8 | 0.985049 |
  | v14t75 | + fine-tuned multilingual DistilBERT cross-encoder, τ = 0.75 | 0.986669 |
  | v15t | + record-level competition features in stage 2, τ = 0.8 | 0.98752 |
  | v16ft | + France consensus (DistilBERT stage 2 + CamemBERT French specialist, guard rails) | 0.988042 |
  | v18ct | + second French self-training round from the consensus decisions, stage 2 re-applied, consensus again | 0.98821 |
  | v29t | + K = 10 candidates for unmatched records (ranks 5-9 scored by the stage-1 models, p >= 0.9) | **0.988429** |

- **Where the remaining validation loss is (upper bounds if fixed):** removing all false positives +0.0024 / +0.0026;
  recovering rejected true candidates +0.0055 / +0.0054; recovering blocking misses +0.0074 / +0.0051 (India / US).
- **Common false positives (wrong merges):**
  * **Look-alike distractors at or next to the S1's address.** These are near-identical names with a typo-like edit
    (`Solis Trading` → `*** Solisa Tráding` at the same address, `ZG Dynamic Praetorian` → `AG Dynamic Praetorian`).
    78 % of false positives are distractors; the rest are records of a different S1 entity.
  * **Siblings whose shifted house number was then truncated** (2311 → 231), indistinguishable by number from a
    truncated true copy.
  * **Pure additions of a legal form or qualifier to a short name** (`Rapid Peak Ship` → `RAPID PEAK SHIP CORP`).
- **Common false negatives (missed matches):**
  * **Records with an empty address whose name is shared by several S1 entities** (chains / same-name businesses). These
    are 55–83 % of misses and are genuinely ambiguous: with 2 same-name S1s the best candidate is right only 61–65 % of
    the time.
  * Heavily noisy names combined with a truncated address: typos, website names, native script with a partial address.
  * Records whose name was replaced by an acronym or brand name when the address is also weak.

---

## 6. Conclusion
A precision-first, generator-aware pipeline reaches a validation macro-F0.5 of 0.9864, within ~0.007 of its own blocking
oracle. Most of the remaining gap is records that carry no discriminating information. The largest leaderboard gains did
not come from bigger models. They came from understanding how the distractors were generated and from **label-free
diagnostics of the train→test shift** (sibling clusters, unseen French vocabulary, same-number word swaps). Each fix was
verified to be neutral on labelled validation before it was applied to test. The main lesson: in entity resolution the
features and decision rules that encode the data-generating process matter more than model capacity, and every
self-training step must be audited against labelled behaviour.

---

## Appendix

### A. Code Artefacts
`code/business_entity_resolution/` contains:
* `src/` — all source;
* `README.md` — exact run order;
* `requirements.txt` — pinned; Python 3.10, CPU only;
* `artifacts/` — learned dictionaries and the two final models, for exact reproduction.

Pipeline and entry points (details and commands in the README):

| Stage | Script(s) | Output |
|---|---|---|
| Learn normalization from train pairs | `learn_dicts.py` | `dicts.json` |
| Normalize all records | `prepare.py` | `work/norm/*.parquet` |
| Blocking (top-10 S1 per record) | `run_blocking.py` | `work/cands/*.parquet` |
| Label-free test address aliases | `self_align.py test` | patched test norms |
| Train / validation pair sets + features | `make_trainset.py`, `add_llr.py`, `add_numedit.py` | `work/ds/*.parquet` |
| Train + evaluate (all stage metrics) | `train_eval.py` | `work/models/lgb_<tag>.txt/.json` |
| France adaptation | `adapt_llr.py`, `make_pseudo.py`, `train_eval.py` | `llr_test.json`, pseudo pairs, model |
| Test inference + both output files | `predict.py` (+ `swap_rule.py`) | `output/matching_results.tsv`, `output/candidate_pairs.tsv` |

Analysis and diagnostic scripts:
* `compare_models.py` — model comparison;
* `error_analysis.py`, `stage_metrics.py` — error and per-stage analysis;
* `shift_sim.py` — distractor-density simulation;
* `adversarial.py` — train-vs-test adversarial validation;
* `evaluate.py` — official metric re-implementation.

### B. Additional Results

**Model comparison (validation, same 83 features, v2 feature set):**

| Model | ROC-AUC | Log-loss | macro-F0.5 | India | US |
|---|---|---|---|---|---|
| LightGBM | 0.99995 | 0.00605 | 0.98669 | 0.98528 | 0.98764 |
| XGBoost | 0.99995 | 0.00606 | 0.98671 | 0.98549 | 0.98752 |
| Ensemble LGB+XGB | 0.99995 | 0.00599 | 0.98676 | 0.98545 | 0.98764 |
| MLP (Adam, dropout 0.2) | 0.99992 | 0.00777 | 0.98418 | 0.98246 | 0.98533 |
| MLP (AdaGrad, dropout 0.2) | 0.99992 | 0.00770 | 0.98435 | 0.98264 | 0.98550 |
| MLP (Adam, no dropout) | 0.99993 | 0.00759 | 0.98440 | 0.98276 | 0.98549 |
| Logistic regression (L2) | 0.99968 | 0.01576 | 0.97294 | 0.97030 | 0.97471 |
| PCA (95 %) + LR | 0.99931 | 0.02090 | 0.96886 | 0.96486 | 0.97154 |
| LDA | 0.99671 | 0.08498 | 0.94469 | 0.92483 | 0.95796 |

**Ablations and experiments that were rejected (validation / label-free evidence):**
* larger trees (over-fit);
* a per-entity expected-F optimiser (−0.0001);
* lowering τ for exact-number records (hurts);
* treating pure word additions as siblings (they are ~84 % true);
* translating English sibling-word log-odds to French (*fils* is benign in French);
* removing the candidate-graph context features for France (validation −0.0017, no French gain);
* OCR digit normalisation (only ~3 % of errors).
