# Business Entity Resolution for the Amazon ML Challenge 2026

**Team ChatpateOutliers.** A reproducible machine-learning pipeline that identifies which records from two noisy business
sources describe the same real-world business as an entry in a clean reference register. It was built for the Amazon ML
Challenge 2026 (Business Entity Resolution track).

| Result | Score |
|---|---|
| Public leaderboard, final submission | **0.988516** (rank 201) |
| Validation macro-F0.5 (US and India, leak-free split) | **0.9892** |

---

## Table of Contents
1. [Project Description](#project-description)
2. [Repository Structure](#repository-structure)
3. [Installation](#installation)
4. [Reproducing the Submitted Results](#reproducing-the-submitted-results)
5. [Using the Project](#using-the-project)
6. [Optional: Retraining All Models](#optional-retraining-all-models)
7. [Credits](#credits)
8. [License](#license)

---

## Project Description

### What the project does
The challenge provides three sources of business listings for the United States, India and France:
- **S1:** a clean reference register of 1.73 million entities.
- **S2 and S3:** 9.97 million noisy records.

For every S1 entity, the pipeline lists the S2/S3 records that refer to the same business, or nothing if there are none.
Results are scored with the macro-averaged F0.5, which weights precision more heavily than recall.

The pipeline has six stages (Figure 1):
1. **Normalise:** clean names and addresses (legal forms, accents, OCR digit errors, web handles, Indian native-script
   names, city and state aliases).
2. **Block:** retrieve the ten most similar S1 entities for every record with IDF-weighted hashed keys.
3. **Score:** a LightGBM classifier rates every candidate pair on 90 engineered features.
4. **Re-rank:** transformer cross-encoders re-score the uncertain pairs (9 % of all pairs, 98.5 % of the errors).
5. **Decide:** each record is assigned to its most probable S1 entity when the probability clears a tuned threshold.
6. **Expand:** records left unmatched are re-examined against lower-ranked candidates.

France has no training labels. It is handled by self-training and by requiring two independent models to agree before a
French decision changes.

![Pipeline overview](docs/pipeline_overview.png)

*Figure 1. Pipeline stages, the France adaptation branch, and the offline validation used to accept each change.*

### Why these technologies
- **Hashed sparse IDF retrieval for blocking.** It scales to 10 million records against 1.7 million entities on a
  laptop CPU, and keeps 97.8–98.5 % of true matches among the top five candidates.
- **LightGBM for pairwise scoring.** On identical features it matched XGBoost (0.9867) and outperformed a neural MLP
  (0.9844) and logistic regression (0.9729). It also scores 50 million pairs quickly on a CPU.
- **Transformer cross-encoders only for uncertain pairs.** A cross-encoder reads both records together, which captures
  typos and reordered words better than hand-built features. Limiting it to uncertain pairs keeps the cost manageable.
- **DistilBERT-multilingual and CamemBERT.** These are compact, permissively licensed models that handle Indian
  native scripts and French text.
- **Self-training and model agreement for France.** They let the system adapt to a country with no labelled data.

### Challenges we faced
- **Decoy records ("siblings").** About a quarter of S2/S3 records are deliberate near-copies of real businesses: the
  same name with an extra word, or a house number shifted by a small fixed amount. Separating them from genuine
  copies drove most of the feature engineering.
- **Train–test shift.** The test set contains more decoys per entity, and they appear in clusters. We built a
  validation stress test that doubles the decoy rate, so that every change was judged under test-like conditions.
- **An unlabelled country.** France appears only in the test set, so every French decision had to be justified
  without ground truth.
- **Limited hardware.** Development ran on a laptop without a GPU. The transformers were fine-tuned on borrowed and
  free cloud GPUs, and their precomputed scores are shipped so that the pipeline reproduces on a CPU.

### Future work
- Train the stage-1 model on the full training set (a subsample was used because of memory limits).
- Score every candidate pair, not only the uncertain ones, with a larger cross-encoder.
- Add dense (embedding-based) retrieval alongside the sparse blocking to recover more candidates.

The complete methodology is in `Documentation_template.pdf` at the repository root; every experiment is logged
in `docs/Documentation_detailed.md`.

---

## Repository Structure
```
amazon-ml-2026-entity-resolution/
├── README.md                 this file
├── Documentation_template.pdf  methodology document submitted to the challenge
├── requirements.txt          pinned Python dependencies
├── src/                      all source code (entry points are listed in the reproduction steps)
│   └── analysis/             exploratory analysis and diagnostics, not needed to reproduce the results
├── artifacts/                everything learned during training
│   ├── dicts.json, llr.json, llr_test.json   transliteration/alias dictionaries, word log-odds
│   ├── models/               stage-1 LightGBM models (US/India and France)
│   ├── nn/                   BiLSTM name encoder and its tokenizer
│   ├── ce/                   ESIM network and stage-2 LightGBM combiners
│   └── ce_scores/            transformer scores for the test uncertain band
└── docs/                     pipeline figure and detailed experiment log
```
The competition dataset is not included. It is provided by the organisers (2.5 GB), and the pipeline reads it from
the location described under [Installation](#installation).

---

## Installation

### Requirements
| Item | Requirement |
|---|---|
| Python | 3.10 (tested with 3.10.11) |
| Memory | 16 GB RAM minimum, 32 GB recommended; the largest step (`second_pass.py`) peaks at about 13 GB, so close other large applications |
| Disk | about 15 GB free |
| Hardware | CPU only; no GPU needed |
| Shell | bash: a Linux/macOS terminal, or Git Bash on Windows (in VS Code: *Terminal → New Terminal*, then choose *Git Bash* from the ˅ menu) |

### 1. Place the challenge data
Clone the repository and copy the organisers' `student_resource/` folder into it, next to `src/`:
```
amazon-ml-2026-entity-resolution/
├── src/
├── artifacts/
└── student_resource/           <- copy here: dataset/train/, dataset/test/, utils/validate_submission.py
```
`student_resource/` is listed in `.gitignore`, so the data is never committed.
The pipeline then finds the data automatically. If the data is stored elsewhere, run
`export ER_DATA=/path/to/dataset` (the folder containing `train/` and `test/`) before the steps below.

### 2. Create the environment
```bash
git clone https://github.com/<your-username>/amazon-ml-2026-entity-resolution.git
cd amazon-ml-2026-entity-resolution
python -m venv .venv
source .venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Reproducing the Submitted Results
The pipeline runs end to end on the provided test data, using the trained models in `artifacts/`. It regenerates
`matching_results.tsv` and `candidate_pairs.tsv` in about **5–6 hours** on a 16-core laptop. Run every command from
the repository root in the same terminal, one step at a time.

**Step 0: choose the output folder and copy the trained artifacts** (seconds)
```bash
export ER_OUT="$PWD/output_reproduced"          # where the two result files are written
W=work
mkdir -p "$W/models" "$W/nn" "$W/ce"
cp artifacts/dicts.json artifacts/llr.json artifacts/llr_test.json "$W/"
cp artifacts/models/* "$W/models/"
cp artifacts/nn/* "$W/nn/"
cp artifacts/ce/* artifacts/ce_scores/* "$W/ce/"
cd src
```

**Step 1: normalise the test data and generate candidates** (about 30 min)
```bash
python prepare.py test            # clean names and addresses
python run_blocking.py test       # top-10 S1 candidates per record
python self_align.py test         # label-free address-alias alignment
```

**Step 2: stage-1 scoring** (about 1 h 45 min)
```bash
python nn_pair.py test India US France                                         # BiLSTM name features
python predict.py v11  --countries India US --score-only                       # US and India
python predict.py v6b  --llr llr_test.json --countries France --score-only     # France (defines the uncertain band)
python predict.py v18f --llr llr_test.json --countries France --score-only     # France, final self-trained model
```

**Step 3: stage-2 re-ranking of the uncertain pairs** (about 45 min)
```bash
python ce_prep.py export_test              # uncertain pairs as text
python ce_test_feats.py India US France    # stage-1 features of those pairs
python stage2_lgb.py esim,hf v15 --apply   # combine stage 1 with the shipped transformer scores
```

**Step 4: France consensus** (about 5 min)
```bash
python france_rebase.py v18f v15 v18s
python france_combine.py v18c --p0 v18f_France --p1 v18s_France --ce camfr --base-ui v15
```

**Step 5: final decisions and candidate expansion** (about 1 h 30 min)
```bash
python predict.py v11 --out-tag v18ct --countries --base v18c --swap --tau 0.7 --tau-map India=0.8,US=0.8
python k10_test.py v18c v18ct v28t 0.9 India US
python k10_test.py v18c v28t v29t 0.9 France --model v18f --llr llr_test.json
ER_SP_MODE=k20 ER_K20_HI=15 python second_pass.py test v18c v29t final 0.9 India US
```
The regenerated files are written to `output_reproduced/`, and each intermediate version is kept under
`submissions/<tag>/`.

**Step 6: verify the results**
```bash
cd ..
PYTHONIOENCODING=utf-8 python student_resource/utils/validate_submission.py --matching output_reproduced/matching_results.tsv \
       --candidate output_reproduced/candidate_pairs.tsv --test-dir student_resource/dataset/test --check-ids
```
Expected result: `PASS` from the official validator. The regenerated files were checked to be byte-identical to the
submitted ones, which scored 0.988516 on the public leaderboard. The result files themselves are not in this
repository: they are derived from the organisers' test data and are over 1 GB.

---

## Using the Project

### Output format
Both files contain one row per S1 entity. `matching_results.tsv` lists the matched records:
```
source1_entity_id	matched_entity_ids
S1-714132312	S2-187020300,S2-637340732,S3-625880872
S1-106407869	S2-705547832,S3-585937637,S3-613056593
```
`candidate_pairs.tsv` has the same layout with the column `candidate_entity_ids` and lists every pair the model
scored. Every match is also a candidate, and no record is assigned to more than one S1 entity.

### How a match is decided
1. Take the record's most probable S1 candidate.
2. Accept it if its probability is at least τ (0.8 for the US and India, 0.7 for France) and no other candidate reaches
   0.5.
3. Remove word-substitution decoys: matches at the S1's exact house number whose name differs by a single decoy word,
   learned without labels (`swap_rule.py`).
4. Give records that are still unmatched a second chance on candidate ranks 5–14, accepting only at a probability of
   0.9 or more.

### Configuration
Paths are set in one place (`src/common.py`) and can be overridden with environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `ER_DATA` | `<root>/student_resource/dataset` | folder containing `train/` and `test/` |
| `ER_WORK` | `<root>/work` | intermediate files and installed artifacts (about 12 GB) |
| `ER_OUT` | `<root>/output` | the two submission files |
| `ER_WORKERS` | `4` | worker processes used by `k10_test.py` and `second_pass.py`; lower it to reduce memory use |

### Troubleshooting
| Symptom | What to do |
|---|---|
| `MemoryError`, `ArrowMemoryError` or a crash in Step 5 | Close other programs and re-run the same command with fewer workers, e.g. `ER_WORKERS=2 python k10_test.py ...`; Step 5 is the most memory-intensive (up to about 13 GB). The number of workers does not change the results. |
| A step was interrupted | Re-run the same command; scoring resumes from its checkpoints. |
| `FileNotFoundError` for a `.tsv` file | Check the data location (Installation, step 1) or set `ER_DATA`. |

---

## Optional: Retraining All Models
The trained models are shipped so that the results can be reproduced without retraining. For a complete rebuild from
the training data, the commands below regenerate every artifact, after which Steps 4–5 produce the final files. This
path needs a GPU for the two transformer cross-encoders and takes about 8–10 hours. Retrained models reproduce the
method and the score closely, but not bit for bit, because GPU fine-tuning is not deterministic.

The fine-tuned DistilBERT-multilingual (541 MB) and CamemBERT-base (443 MB) checkpoints are not included, because the
submission must stay under 1,024 MB. The reproduction steps do not need them, since the exact scores they produced for
the test set are shipped in `artifacts/ce_scores/`. The commands below retrain them.
```bash
cd src
# 1. normalisation, blocking and training sets
python learn_dicts.py && python prepare.py train test && python run_blocking.py train test && python self_align.py test
python make_trainset.py && python add_llr.py && python add_numedit.py train_India train_US val_India val_US
# 2. base model and French word dictionary
ER_TAG=v3 ER_ROBUST=1 ER_AMBIG=0.5 python train_eval.py
python predict.py v3 --countries France --score-only && python adapt_llr.py v3 France
# 3. French self-training, round 1
python predict.py v3 --out-tag v4 --llr llr_test.json --countries France --score-only
python make_pseudo.py France v4_France pseudo2
ER_TAG=v6b ER_ROBUST=1 ER_AMBIG=0.5 ER_EXTRA_TRAIN=pseudo2_France python train_eval.py
python predict.py v6b --llr llr_test.json --countries France --score-only
# 4. BiLSTM name encoder and the US/India model
python nn_pair.py tokenizer && python nn_pair.py train
python nn_pair.py ds train_India train_US val_India val_US && python nn_pair.py test India US France
ER_TAG=v11 ER_ROBUST=1 ER_AMBIG=0.5 ER_NUMEDIT=1 ER_NN=1 python train_eval.py
python predict.py v11 --countries India US --score-only
# 5. stage 2: cross-encoders (GPU) and combiner
python ce_prep.py oof && python ce_prep.py export
python cross_encoder.py train --arch esim --epochs 1 --bs 256 --lr 2e-3 --maxlen 96 --hidden 64 --band-only
python cross_encoder.py score --arch esim
python cross_encoder.py train --arch hf --model distilbert/distilbert-base-multilingual-cased --epochs 2 --bs 64 --maxlen 128
python cross_encoder.py score --arch hf --model distilbert/distilbert-base-multilingual-cased
python ce_test_feats.py India US France && python stage2_lgb.py esim,hf v15
# 6. France: CamemBERT specialist and consensus
python ce_prep.py export_fr && python ce_prep.py export_camfr
python cross_encoder.py train --arch hf --model almanach/camembert-base --tag camfr --train-file train_camfr.parquet --epochs 1 --bs 32 --maxlen 128 --lr 3e-5
python cross_encoder.py score --arch hf --model almanach/camembert-base --tag camfr --files val,test_France
cp ../work/ce/stage2_v15.txt ../work/ce/stage2_v15f.txt && python stage2_lgb.py esim,hf v15f --apply --france
python france_combine.py v16f --ce camfr --base-ui v15
# 7. French self-training, round 2
ER_POS_P=0.9 python make_pseudo.py France v16f_France pseudo4
python add_numedit.py pseudo4_France && python nn_pair.py ds pseudo4_France
ER_TAG=v18f ER_ROBUST=1 ER_AMBIG=0.5 ER_NUMEDIT=1 ER_NN=1 ER_EXTRA_TRAIN=pseudo4_France python train_eval.py
python predict.py v18f --llr llr_test.json --countries France --score-only
# 8. final decisions: Steps 4 and 5 of the reproduction section
```
`train_eval.py` prints every validation metric: blocking recall ceiling, ROC-AUC, PR-AUC, log-loss, and macro-F0.5,
precision and recall per threshold and country.

---

## Credits
**Team ChatpateOutliers**
- Kriti Kumari (Team Leader)
- Chanchal Vyas
- Shivani Singh

Built on open-source software and models:
- [LightGBM](https://github.com/microsoft/LightGBM)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [DistilBERT-multilingual](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)
- [CamemBERT](https://huggingface.co/almanach/camembert-base)
- [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)
- pandas, NumPy, SciPy, scikit-learn and PyArrow

The ESIM cross-encoder follows Chen et al., *Enhanced LSTM for Natural Language Inference* (ACL 2017).

---

## License
**Our code:** © 2026 Kriti Kumari, Chanchal Vyas and Shivani Singh. Built for, and submitted to, the Amazon ML
Challenge 2026.

**Third-party components:**
- LightGBM: MIT;
- DistilBERT-multilingual: Apache-2.0 (134M parameters);
- CamemBERT-base: MIT (110M parameters);
- the BiLSTM and ESIM networks were trained from scratch.

All models comply with the challenge's licence and 8B-parameter rules, and no external data, APIs or geocoding
services were used.

**Data:** the competition data belongs to the organisers and is not redistributed in this repository.
