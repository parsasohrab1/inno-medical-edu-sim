# Data card — inno-medical-edu-sim

## Public datasets (maturity level 5)

### MedQA USMLE 4-options (primary)
| Field | Value |
|---|---|
| Source URL | https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options |
| Upstream | Jin et al., *What Disease does this Patient Have?* arXiv:2009.13081; https://github.com/jind11/MedQA |
| Licence | **CC-BY-4.0** (Hugging Face card) |
| Files | `phrases_no_exclude_train.jsonl` (10,178), `phrases_no_exclude_test.jsonl` (1,273) |
| SHA256 train | `3a65baf760f17c395058d6699315a7ce8aa767c50cb193fea87ceb94dd790324` |
| SHA256 test | `c3b905ccfa66152dc25afbcb2c10e86c0bdb208824f0658fcdb2c040f60a2beb` |
| Download date | recorded in `data/raw/medqa/MANIFEST.json` at fetch time |
| Role | Clinical vignette bank, gold keys, MetaMap concept phrases for feedback retrieval |

### PubMedQA labeled (external)
| Field | Value |
|---|---|
| Source URL | https://huggingface.co/datasets/bigbio/pubmed_qa (`pqal.zip`) |
| Upstream | Jin et al., PubMedQA (EMNLP 2019) |
| Licence | **MIT** |
| SHA256 zip | `c9d448dc284448472c4a3a0db9e11c3bedea6edff8c96f0d1b046f03b4dac61a` |
| Splits used | `pqal_test_set.json` (500), `pqal_train_dev_set.json` (500) |
| Role | External automated scoring + MeSH-concept feedback transfer |

Reproduce download:

```bash
PYTHONPATH=src python -m inno_medical_edu_sim download-data
```

Raw files live under `data/raw/` (gitignored); checksums are verified on every fetch.

## Synthetic OSCE lab (not maturity level 5 evidence)
- Generator: `python -m inno_medical_edu_sim generate --seed N`
- Sample tables: `data/sample/*.csv`
- Assumptions: latent-ability IRT students; no human rater noise; not real patients.

## Privacy / ethics
Public exam/QA corpora only. No patient records. Outputs do not replace educator judgment or clinical care.
