"""Download and load public clinical-education vignette banks.

Primary: MedQA USMLE 4-options (GBaker/HuggingFace mirror of Jin et al., CC-BY-4.0).
External: PubMedQA labeled (Jin et al. / bigbio mirror, MIT).
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MEDQA_DIR = RAW / "medqa"
PUBMEDQA_DIR = RAW / "pubmedqa"

MEDQA_FILES = {
    "train": {
        "name": "phrases_no_exclude_train.jsonl",
        "url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/main/phrases_no_exclude_train.jsonl",
        "sha256": "3a65baf760f17c395058d6699315a7ce8aa767c50cb193fea87ceb94dd790324",
        "license": "CC-BY-4.0",
        "source": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options",
        "citation": "Jin et al., MedQA (arXiv:2009.13081); HF mirror GBaker/MedQA-USMLE-4-options",
    },
    "test": {
        "name": "phrases_no_exclude_test.jsonl",
        "url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/main/phrases_no_exclude_test.jsonl",
        "sha256": "c3b905ccfa66152dc25afbcb2c10e86c0bdb208824f0658fcdb2c040f60a2beb",
        "license": "CC-BY-4.0",
        "source": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options",
        "citation": "Jin et al., MedQA (arXiv:2009.13081); HF mirror GBaker/MedQA-USMLE-4-options",
    },
}

PUBMEDQA_ZIP = {
    "name": "pqal.zip",
    "url": "https://huggingface.co/datasets/bigbio/pubmed_qa/resolve/main/pqal.zip",
    "sha256": "c9d448dc284448472c4a3a0db9e11c3bedea6edff8c96f0d1b046f03b4dac61a",
    "license": "MIT",
    "source": "https://huggingface.co/datasets/bigbio/pubmed_qa",
    "citation": "Jin et al., PubMedQA (EMNLP 2019); bigbio/pubmed_qa mirror",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "inno-medical-edu-sim/0.5"})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def ensure_medqa(force: bool = False) -> dict[str, Any]:
    MEDQA_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": "MedQA-USMLE-4-options",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }
    for split, info in MEDQA_FILES.items():
        path = MEDQA_DIR / info["name"]
        if force or not path.exists() or _sha256(path) != info["sha256"]:
            _download(info["url"], path)
        digest = _sha256(path)
        if digest != info["sha256"]:
            raise RuntimeError(f"checksum mismatch for {path}: got {digest}")
        meta["files"][split] = {
            **info,
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "verified_sha256": digest,
        }
    manifest = MEDQA_DIR / "MANIFEST.json"
    manifest.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def ensure_pubmedqa(force: bool = False) -> dict[str, Any]:
    PUBMEDQA_DIR.mkdir(parents=True, exist_ok=True)
    zpath = PUBMEDQA_DIR / PUBMEDQA_ZIP["name"]
    if force or not zpath.exists() or _sha256(zpath) != PUBMEDQA_ZIP["sha256"]:
        _download(PUBMEDQA_ZIP["url"], zpath)
    digest = _sha256(zpath)
    if digest != PUBMEDQA_ZIP["sha256"]:
        raise RuntimeError(f"checksum mismatch for {zpath}: got {digest}")
    test_json = PUBMEDQA_DIR / "pqal_test_set.json"
    train_json = PUBMEDQA_DIR / "pqal_train_dev_set.json"
    if force or not test_json.exists() or not train_json.exists():
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(PUBMEDQA_DIR)
    meta = {
        "dataset": "PubMedQA-labeled",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "file": {
            **PUBMEDQA_ZIP,
            "path": str(zpath.relative_to(ROOT)),
            "bytes": zpath.stat().st_size,
            "verified_sha256": digest,
        },
        "splits": {
            "train_dev": str(train_json.relative_to(ROOT)),
            "test": str(test_json.relative_to(ROOT)),
        },
    }
    (PUBMEDQA_DIR / "MANIFEST.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_medqa(split: str) -> list[dict[str, Any]]:
    ensure_medqa()
    path = MEDQA_DIR / MEDQA_FILES[split]["name"]
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            opts = r.get("options") or {}
            rows.append(
                {
                    "id": f"medqa_{split}_{i}",
                    "split": split,
                    "question": r["question"],
                    "options": opts,
                    "answer": r["answer"],
                    "answer_idx": str(r["answer_idx"]).strip().upper(),
                    "meta_info": r.get("meta_info"),
                    "concepts": [str(p).strip().lower() for p in (r.get("metamap_phrases") or []) if str(p).strip()],
                }
            )
    return rows


def load_pubmedqa(split: str = "test") -> list[dict[str, Any]]:
    ensure_pubmedqa()
    path = PUBMEDQA_DIR / ("pqal_test_set.json" if split == "test" else "pqal_train_dev_set.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for pid, r in raw.items():
        label = str(r.get("final_decision") or "").strip().lower()
        meshes = [str(m).strip().lower() for m in (r.get("MESHES") or []) if str(m).strip()]
        ctx = " ".join(r.get("CONTEXTS") or [])
        rows.append(
            {
                "id": f"pubmedqa_{split}_{pid}",
                "split": split,
                "question": r.get("QUESTION") or "",
                "context": ctx,
                "answer": label,
                "answer_idx": label,
                "options": {"yes": "yes", "no": "no", "maybe": "maybe"},
                "concepts": meshes,
                "meta_info": "pubmedqa",
            }
        )
    return rows
