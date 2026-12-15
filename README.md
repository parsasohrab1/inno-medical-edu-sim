# inno-medical-edu-sim

**Clinical Training & Evaluation Simulator** — automated scoring and concept-aware feedback for clinical vignette practice (education informatics).

**Maturity level 5** — validated prototype on **real public** MedQA USMLE-4-options with held-out official test and external PubMedQA-labeled evaluation. Not a classroom deployment and not clinical decision support. See [docs/MATURITY.md](docs/MATURITY.md).

## Need
Objective clinical-vignette practice and checklist-style feedback when educator capacity is limited.

## Product
- Public vignette bank ingest (MedQA)
- Automated MCQ / label scoring against gold keys
- Concept-aware feedback retrieval (MetaMap phrases / MeSH)
- Progress / mastery analytics module (simulation-backed demos + OSCE lab tools)

## Users
Medical schools and clinical-skills centres (software study audience).

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m inno_medical_edu_sim download-data   # MedQA + PubMedQA, checksum-verified
python -m inno_medical_edu_sim run_maturity5  # one-command maturity level 5 pipeline
python -m unittest discover -s tests -v
```

Synthetic OSCE lab (optional):

```bash
python -m inno_medical_edu_sim generate --out data/sample
python -m inno_medical_edu_sim validate
python -m inno_medical_edu_sim demo
```

## Maturity level 5 evidence

| Item | Location |
|---|---|
| Datasets | MedQA USMLE 4-options (CC-BY-4.0); PubMedQA labeled (MIT) — [docs/DATA_CARD.md](docs/DATA_CARD.md) |
| How to reproduce | `python -m inno_medical_edu_sim run_maturity5` |
| Results | [docs/maturity5/results.json](docs/maturity5/results.json) · mirrored [docs/results.json](docs/results.json) |
| Figures | [docs/maturity5/figures/](docs/maturity5/figures/) |
| Limits | No real student logs; concept tags are proxies; not high-stakes or clinical use |

Headline metrics are written by the pipeline into `results.json` (scoring accuracy on public gold keys; TF-IDF concept Jaccard@5 vs random on MedQA test and PubMedQA external; step1→step2&3 transfer; clearly labeled simulated mastery correlations).

## Risks and limits
Fairness of automated feedback; educator review required; public exam items may appear in model pretraining corpora; no claim of learning-outcome improvement in live courses.

## Note
Part of the `inno-medical-*` line. Outputs support educators; they never replace clinical judgment.
