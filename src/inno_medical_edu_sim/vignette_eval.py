"""Automated scoring and concept-aware feedback for public clinical vignettes.

Maturity level 5 evaluation on real MedQA (+ PubMedQA external). Learner-ability
recovery uses a documented IRT simulation and is reported separately from
real-content metrics (scoring, retrieval, concept overlap).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import public_data

ROOT = Path(__file__).resolve().parents[2]


def normalize_answer(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def score_mcq(selected: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score a student selection against the public gold key (letter or text)."""
    sel = str(selected or "").strip()
    gold_idx = str(item["answer_idx"]).strip().upper()
    opts = item.get("options") or {}
    norm = normalize_answer(sel)
    letter = None
    # Prefer gold answer-text match (handles option values that look like letters, e.g. A:"B").
    if norm and norm == normalize_answer(item.get("answer")):
        letter = gold_idx
    if letter is None:
        for k, v in opts.items():
            if normalize_answer(v) == norm:
                letter = str(k).upper()
                break
    if letter is None and len(sel) == 1 and sel.upper() in {str(k).upper() for k in opts}:
        letter = sel.upper()
    if letter is None:
        for k in opts:
            if normalize_answer(k) == norm:
                letter = str(k).upper()
                break
    correct = letter == gold_idx
    return {
        "selected_letter": letter,
        "gold_letter": gold_idx,
        "correct": bool(correct),
        "score": 1.0 if correct else 0.0,
        "feedback": _feedback_text(item, letter, correct),
    }


def score_pubmedqa(selected: str, item: dict[str, Any]) -> dict[str, Any]:
    sel = normalize_answer(selected)
    gold = normalize_answer(item["answer"])
    correct = sel == gold
    return {
        "selected_letter": sel,
        "gold_letter": gold,
        "correct": bool(correct),
        "score": 1.0 if correct else 0.0,
        "feedback": f"Gold label is '{gold}'. Selected '{sel}'."
        + (" Correct." if correct else " Incorrect — review abstract evidence."),
    }


def _feedback_text(item: dict[str, Any], letter: str | None, correct: bool) -> str:
    concepts = item.get("concepts") or []
    top = ", ".join(concepts[:8]) if concepts else "(no MetaMap phrases)"
    if correct:
        return f"Correct ({item['answer_idx']}). Key concepts: {top}."
    chosen = ""
    if letter and letter in (item.get("options") or {}):
        chosen = f" You chose {letter}: {item['options'][letter]}."
    return (
        f"Incorrect.{chosen} Gold is {item['answer_idx']}: {item.get('answer')}."
        f" Review concepts: {top}."
    )


def jaccard(a: list[str] | set[str], b: list[str] | set[str]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return float(len(A & B) / len(A | B))


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


class FeedbackIndex:
    def __init__(self, bank: list[dict[str, Any]], seed: int = 0):
        self.bank = bank
        self.seed = seed
        self.texts = [f"{r['question']} " + " ".join(r.get("concepts") or []) for r in bank]
        self.vectorizer = TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2))
        self.X = self.vectorizer.fit_transform(self.texts)

    def retrieve(self, query_text: str, k: int = 5) -> list[int]:
        q = self.vectorizer.transform([query_text])
        sims = cosine_similarity(q, self.X).ravel()
        if len(sims) <= k:
            return list(np.argsort(-sims))
        return list(np.argpartition(-sims, k)[:k][np.argsort(-sims[np.argpartition(-sims, k)[:k]])])

    def random_retrieve(self, k: int = 5, rng: np.random.Generator | None = None) -> list[int]:
        rng = rng or np.random.default_rng(self.seed)
        n = len(self.bank)
        return list(rng.choice(n, size=min(k, n), replace=False))


def evaluate_retrieval(
    index: FeedbackIndex,
    queries: list[dict[str, Any]],
    k: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tfidf_scores, random_scores = [], []
    for q in queries:
        qtext = f"{q['question']} " + " ".join(q.get("concepts") or [])
        hit = index.retrieve(qtext, k=k)
        rnd = index.random_retrieve(k=k, rng=rng)
        q_concepts = q.get("concepts") or []
        tfidf_scores.append(np.mean([jaccard(q_concepts, index.bank[i].get("concepts") or []) for i in hit]))
        random_scores.append(np.mean([jaccard(q_concepts, index.bank[i].get("concepts") or []) for i in rnd]))
    tfidf_scores = np.asarray(tfidf_scores, float)
    random_scores = np.asarray(random_scores, float)
    return {
        "k": k,
        "n_queries": len(queries),
        "tfidf_mean_concept_jaccard": float(tfidf_scores.mean()),
        "tfidf_ci95": bootstrap_ci(tfidf_scores, seed=seed + 1),
        "random_mean_concept_jaccard": float(random_scores.mean()),
        "random_ci95": bootstrap_ci(random_scores, seed=seed + 2),
        "lift_vs_random": float(tfidf_scores.mean() - random_scores.mean()),
    }


def evaluate_scoring(items: list[dict[str, Any]], scorer=score_mcq) -> dict[str, Any]:
    """Verify automated scorer against gold keys (letter + full-text forms)."""
    letter_ok = text_ok = noisy_ok = 0
    for it in items:
        r1 = scorer(it["answer_idx"], it)
        r2 = scorer(it["answer"], it)
        # noisy: lowercase + extra spaces
        r3 = scorer("  " + str(it["answer"]).lower() + " ", it)
        letter_ok += int(r1["correct"])
        text_ok += int(r2["correct"])
        noisy_ok += int(r3["correct"])
    n = len(items)
    return {
        "n": n,
        "letter_accuracy": letter_ok / n if n else float("nan"),
        "text_accuracy": text_ok / n if n else float("nan"),
        "noisy_text_accuracy": noisy_ok / n if n else float("nan"),
    }


def simulate_learners_and_mastery(
    items: list[dict[str, Any]],
    n_students: int = 80,
    n_sessions: int = 5,
    items_per_session: int = 25,
    seed: int = 0,
    top_concepts: int = 80,
) -> dict[str, Any]:
    """Documented IRT-style simulation for progress / mastery recovery (not real learners)."""
    rng = np.random.default_rng(seed)
    # Focus on frequent concepts so each student sees enough repeats for recovery.
    from collections import Counter

    freq = Counter(c for it in items for c in (it.get("concepts") or []))
    concept_list = [c for c, _ in freq.most_common(top_concepts)]
    if not concept_list:
        concept_list = ["fallback"]
    concept_index = {c: i for i, c in enumerate(concept_list)}
    usable = []
    for it in items:
        kept = [c for c in (it.get("concepts") or []) if c in concept_index][:3]
        if kept:
            usable.append({**it, "concepts": kept})
    if len(usable) < 50:
        usable = items
    items = usable

    mastery0 = rng.normal(0.0, 1.0, size=(n_students, len(concept_list)))
    growth = rng.uniform(0.08, 0.25, size=(n_students, len(concept_list)))
    item_b = rng.normal(0.0, 0.6, size=len(items))

    attempts = []
    for s in range(n_students):
        for sess in range(n_sessions):
            mastery = mastery0[s] + growth[s] * sess
            chosen = rng.choice(len(items), size=min(items_per_session, len(items)), replace=False)
            for j in chosen:
                it = items[j]
                idxs = [concept_index[c] for c in (it.get("concepts") or []) if c in concept_index]
                theta = float(mastery[idxs].mean()) if idxs else float(mastery.mean())
                p = 1.0 / (1.0 + np.exp(-(1.3 * (theta - item_b[j]))))
                correct = bool(rng.random() < p)
                opts = list((it.get("options") or {}).keys()) or ["A", "B", "C", "D"]
                if correct:
                    sel = it["answer_idx"]
                else:
                    wrong = [o for o in opts if str(o).upper() != str(it["answer_idx"]).upper()]
                    sel = rng.choice(wrong) if wrong else opts[0]
                scored = score_mcq(sel, it)
                attempts.append(
                    {
                        "student": s,
                        "session": sess,
                        "item_id": it["id"],
                        "correct": scored["correct"],
                        "score": scored["score"],
                        "concepts": it.get("concepts") or [],
                        "true_theta": theta,
                    }
                )

    est = np.zeros((n_students, len(concept_list)))
    counts = np.zeros_like(est)
    for a in attempts:
        for c in a["concepts"]:
            if c not in concept_index:
                continue
            ci = concept_index[c]
            est[a["student"], ci] += a["score"]
            counts[a["student"], ci] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(counts > 0, est / np.maximum(counts, 1.0), np.nan)
    # student-level predicted ability = nanmean concept rates
    pred_mu = np.nanmean(rate, axis=1)
    true_final = mastery0 + growth * (n_sessions - 1)
    true_mu = true_final.mean(axis=1)
    mask = np.isfinite(pred_mu)
    corr = (
        float(np.corrcoef(pred_mu[mask], true_mu[mask])[0, 1])
        if mask.sum() > 2 and pred_mu[mask].std() > 0 and true_mu[mask].std() > 0
        else 0.0
    )

    slopes = []
    for s in range(n_students):
        sess_acc = []
        for sess in range(n_sessions):
            xs = [a["score"] for a in attempts if a["student"] == s and a["session"] == sess]
            sess_acc.append(float(np.mean(xs)) if xs else 0.0)
        slopes.append(float(np.polyfit(np.arange(n_sessions), sess_acc, 1)[0]))
    slopes = np.asarray(slopes)
    true_growth = growth.mean(axis=1)
    progress_detected = float((slopes > 0).mean())
    growth_corr = (
        float(np.corrcoef(slopes, true_growth)[0, 1])
        if slopes.std() > 0 and true_growth.std() > 0
        else 0.0
    )

    return {
        "simulation": True,
        "n_students": n_students,
        "n_sessions": n_sessions,
        "n_concepts_tracked": len(concept_list),
        "n_items_usable": len(items),
        "n_attempts": len(attempts),
        "mastery_corr": corr,
        "mastery_corr_ci95": _corr_ci(pred_mu[mask], true_mu[mask], seed=seed + 10),
        "progress_detected_fraction": progress_detected,
        "growth_slope_corr": growth_corr,
        "mean_session_accuracy": float(np.mean([a["score"] for a in attempts])),
    }


def _corr_ci(x: np.ndarray, y: np.ndarray, seed: int = 0, n_boot: int = 1000) -> list[float]:
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    corrs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xx, yy = x[idx], y[idx]
        if xx.std() == 0 or yy.std() == 0:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(xx, yy)[0, 1]))
    lo, hi = np.quantile(corrs, [0.025, 0.975])
    return [float(lo), float(hi)]


def step_transfer_eval(train: list[dict[str, Any]], test: list[dict[str, Any]], seed: int = 0) -> dict[str, Any]:
    step1 = [r for r in train if r.get("meta_info") == "step1"]
    step23_queries = [r for r in test if r.get("meta_info") == "step2&3"]
    step1_queries = [r for r in test if r.get("meta_info") == "step1"]
    idx = FeedbackIndex(step1, seed=seed)
    return {
        "index_bank": "MedQA train step1 only",
        "within_step1_test": evaluate_retrieval(idx, step1_queries, k=5, seed=seed),
        "transfer_to_step2and3_test": evaluate_retrieval(idx, step23_queries, k=5, seed=seed + 1),
    }


def run_maturity5(seed: int = 0, write_figures: bool = True) -> dict[str, Any]:
    medqa_meta = public_data.ensure_medqa()
    pq_meta = public_data.ensure_pubmedqa()
    train = public_data.load_medqa("train")
    test = public_data.load_medqa("test")
    pq_test = public_data.load_pubmedqa("test")

    # subsample train bank for speed while keeping coverage (deterministic)
    rng = np.random.default_rng(seed)
    bank_n = min(4000, len(train))
    bank_idx = rng.choice(len(train), size=bank_n, replace=False)
    bank = [train[i] for i in bank_idx]

    index = FeedbackIndex(bank, seed=seed)
    scoring_test = evaluate_scoring(test, score_mcq)
    scoring_pq = evaluate_scoring(pq_test, score_pubmedqa)
    retrieval_test = evaluate_retrieval(index, test, k=5, seed=seed + 3)
    # PubMedQA external: TF-IDF from MedQA bank vs MeSH concepts
    retrieval_pq = evaluate_retrieval(index, pq_test, k=5, seed=seed + 4)
    transfer = step_transfer_eval(train, test, seed=seed + 5)
    mastery = simulate_learners_and_mastery(bank, seed=seed + 6)

    # baseline: majority letter on MedQA test (should be ~0.25)
    letters = [t["answer_idx"] for t in test]
    maj = max(set(letters), key=letters.count)
    majority_acc = float(np.mean([1.0 if t["answer_idx"] == maj else 0.0 for t in test]))

    results = {
        "maturity_level": 5,
        "claim": (
            "Maturity level 5: clinical-education vignette simulator validated on real public "
            "MedQA USMLE-4-options with held-out official test and external PubMedQA-labeled "
            "scoring/feedback transfer (software study; not classroom or clinical deployment)."
        ),
        "datasets": {
            "primary": medqa_meta,
            "external": pq_meta,
        },
        "n_train": len(train),
        "n_test": len(test),
        "n_feedback_bank": len(bank),
        "n_pubmedqa_test": len(pq_test),
        "scoring_medqa_test": scoring_test,
        "scoring_pubmedqa_test": scoring_pq,
        "feedback_retrieval_medqa_test": retrieval_test,
        "feedback_retrieval_pubmedqa_external": retrieval_pq,
        "step_transfer": transfer,
        "learner_simulation": mastery,
        "baselines": {
            "majority_letter_accuracy_medqa_test": majority_acc,
            "majority_letter": maj,
            "random_retrieval_reported_inside_feedback_blocks": True,
        },
        "limits": [
            "No real student attempt logs; mastery/progress recovery uses documented IRT simulation only.",
            "MetaMap phrases and MeSH tags are proxy concept labels, not expert OSCE checklists.",
            "Not a claim of medical school deployment, high-stakes exam use, or clinical decision support.",
            "Feedback retrieval optimizes concept overlap, not pedagogical quality judged by educators.",
        ],
    }

    out_dir = ROOT / "docs" / "maturity5"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # also mirror at docs/results.json for pack convenience
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if write_figures:
        _write_figures(results, out_dir / "figures")

    return results


def _write_figures(results: dict[str, Any], fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: retrieval vs random on MedQA and PubMedQA
    labels = ["MedQA test", "PubMedQA external"]
    tfidf = [
        results["feedback_retrieval_medqa_test"]["tfidf_mean_concept_jaccard"],
        results["feedback_retrieval_pubmedqa_external"]["tfidf_mean_concept_jaccard"],
    ]
    rnd = [
        results["feedback_retrieval_medqa_test"]["random_mean_concept_jaccard"],
        results["feedback_retrieval_pubmedqa_external"]["random_mean_concept_jaccard"],
    ]
    tfidf_err = [
        [
            tfidf[i] - results[k]["tfidf_ci95"][0],
            results[k]["tfidf_ci95"][1] - tfidf[i],
        ]
        for i, k in enumerate(
            ["feedback_retrieval_medqa_test", "feedback_retrieval_pubmedqa_external"]
        )
    ]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - w / 2, tfidf, w, yerr=np.array(tfidf_err).T, capsize=4, label="TF-IDF feedback")
    ax.bar(x + w / 2, rnd, w, label="Random retrieval")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean concept Jaccard @5")
    ax.set_title("Concept-aware feedback retrieval vs random")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_feedback_retrieval.png", dpi=160)
    plt.close(fig)

    # Figure 2: step transfer
    st = results["step_transfer"]
    labs = ["Within step1 test", "Transfer → step2&3 test"]
    vals = [
        st["within_step1_test"]["tfidf_mean_concept_jaccard"],
        st["transfer_to_step2and3_test"]["tfidf_mean_concept_jaccard"],
    ]
    bases = [
        st["within_step1_test"]["random_mean_concept_jaccard"],
        st["transfer_to_step2and3_test"]["random_mean_concept_jaccard"],
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labs))
    ax.bar(x - w / 2, vals, w, label="TF-IDF (step1 index)")
    ax.bar(x + w / 2, bases, w, label="Random")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Mean concept Jaccard @5")
    ax.set_title("Held-out step transfer (train index = step1 only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_step_transfer.png", dpi=160)
    plt.close(fig)

    # Figure 3: scoring accuracies
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = [
        "MedQA letter",
        "MedQA text",
        "MedQA noisy",
        "PubMedQA label",
        "Majority letter",
    ]
    vals = [
        results["scoring_medqa_test"]["letter_accuracy"],
        results["scoring_medqa_test"]["text_accuracy"],
        results["scoring_medqa_test"]["noisy_text_accuracy"],
        results["scoring_pubmedqa_test"]["letter_accuracy"],
        results["baselines"]["majority_letter_accuracy_medqa_test"],
    ]
    ax.bar(names, vals, color=["#2a6f97"] * 4 + ["#adb5bd"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Automated gold-key scoring (real public keys)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_scoring_accuracy.png", dpi=160)
    plt.close(fig)

    # Figure 4: simulated mastery (explicitly labeled)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    m = results["learner_simulation"]
    ax.bar(
        ["Mastery corr", "Growth-slope corr", "Progress detected"],
        [m["mastery_corr"], m["growth_slope_corr"], m["progress_detected_fraction"]],
    )
    ax.set_ylim(0, 1.05)
    ax.set_title("Simulated learner analytics (not real students)")
    ax.set_ylabel("Value")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_simulated_mastery.png", dpi=160)
    plt.close(fig)
