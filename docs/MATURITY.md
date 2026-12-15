# Maturity evidence — inno-medical-edu-sim

**Claim: maturity level 5** — validated prototype on **real public** MedQA (+ PubMedQA external) with reproducible outputs.

| Level | Evidence |
|---|---|
| 2 | Product need and success criteria in README |
| 3 | Synthetic OSCE checklist lab + unit tests |
| 5 | Public MedQA ingest, automated scoring, concept-aware feedback, held-out test + PubMedQA external, figures + `docs/maturity5/results.json` |

## Reproduce (one command)

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m inno_medical_edu_sim run_maturity5
```

Outputs: `docs/maturity5/results.json`, `docs/results.json`, `docs/maturity5/figures/fig*.png`.

## What is / is not claimed
- **Is:** software evaluation of vignette practice scoring and concept-overlap feedback on public question banks.
- **Is not:** medical-school deployment, high-stakes OSCE replacement, clinical decision support, or measured classroom learning gains (learner analytics use a documented simulation).
