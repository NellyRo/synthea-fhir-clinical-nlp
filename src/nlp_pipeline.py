"""Clinical NLP pipeline: biomedical NER + cardiometabolic phenotype classification.

Stage 1: entity extraction (``d4data/biomedical-ner-all``)
------------------------------------------------------------
A DistilBERT token classifier trained on MACCROBAT case reports (84 BIO tags,
42 entity types) is run over each sampled note. Entities are aggregated to
word level (``aggregation_strategy="max"``) and kept if score >= 0.5.

**Coverage vs. FHIR ground truth.** Each note belongs to one Encounter. The
Conditions, MedicationRequests and Procedures that FHIR records for that
encounter are the reference. A structured item counts as *recovered* if at least half
of its content words occur in entities of a compatible type extracted from
the note:

    Condition         -> Disease_disorder, Sign_symptom, History
    MedicationRequest -> Medication
    Procedure         -> Therapeutic_procedure, Diagnostic_procedure

As an upper bound, the share of items whose name appears verbatim in the note
text is also reported.

Stage 2: phenotype classifier
-----------------------------
Five labels are predicted per note: hypertension, diabetes spectrum (prediabetes,
T2DM and its complications), obesity, metabolic syndrome and ischemic heart
disease. Ground truth is the FHIR ``Condition`` active on the note date (see
``parse_fhir.py``).

Synthea notes can state diagnoses verbatim ("Patient is presenting with
essential hypertension (disorder)"), which risks a classifier that only copies
the label. Two input variants are therefore evaluated:

* ``full``   - raw note text, diagnosis names left in. Because Synthea only names a
  condition in the note of the visit where it is first recorded, positive notes
  rarely contain it (see ``explicit_mention_rates`` in the metrics), so this
  variant turns out to add little over the masked one;
* ``masked`` - every Condition name occurring in the corpus, plus residual
  diagnosis word stems (hypertens*, diabet*, obes*, ...), is replaced by
  ``[dx]``. The model must infer the phenotype from medications, procedures,
  labs, care plans and social history. **This is the primary analysis.**

Models: TF-IDF (1-2 grams) + logistic regression (one-vs-rest), and
``emilyalsentzer/Bio_ClinicalBERT`` mean-pooled embeddings + logistic regression.

Validation: 5-fold GroupKFold with groups = patient_id, so no patient
contributes notes to both a training and a test fold. Metrics are computed per
label on the out-of-fold predictions (AUROC, average precision, F1 at 0.5, Brier),
then macro- and micro-averaged.

Usage:
    python src/nlp_pipeline.py [--max-notes-per-patient 12] [--folds 5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR = REPO_ROOT / "models"
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "data" / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoModel, AutoTokenizer, pipeline  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_fhir import LABELS  # noqa: E402

NER_MODEL = "d4data/biomedical-ner-all"
NER_REVISION = "015a4050c9ac99722e61c547aa9b4282bcbedc7f"
EMB_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
EMB_REVISION = "d5892b39a4adaed74b92212a44081509db72f87b"
SEED = 42
NER_MIN_SCORE = 0.5
MAX_TOKENS = 512

LABEL_NAMES = {
    "hypertension": "Hypertension",
    "diabetes_spectrum": "Diabetes spectrum",
    "obesity": "Obesity",
    "metabolic_syndrome": "Metabolic syndrome",
    "ischemic_heart_disease": "Ischemic heart disease",
}
COMPATIBLE_TYPES = {
    "Condition": {"Disease_disorder", "Sign_symptom", "History"},
    "MedicationRequest": {"Medication"},
    "Procedure": {"Therapeutic_procedure", "Diagnostic_procedure"},
}
DX_STEMS = re.compile(
    r"\b\w*(?:hypertens|prediabet|diabet|hyperglyc|obes|coronary|ischemi|ischaemi|myocard|infarct|"
    r"angina|metabolic syndrome|body mass index)\w*\b", re.IGNORECASE)
STOP = set("""a an and the of in on for to with by or from at as is was are be due without
other than not no unspecified procedure disorder finding situation regime therapy
oral tablet injection solution product mg ml hr unt extended release injectable""".split())

# Categorical slots 1-3 of the validated reference palette.
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

warnings.filterwarnings("ignore", category=UserWarning)
hf_logging.set_verbosity_error()
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3")
log = logging.getLogger("nlp_pipeline")


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #
def build_mask_vocab(condition_displays: pd.Series) -> list[str]:
    """Condition names (with and without semantic tag), longest first."""
    terms: set[str] = set()
    for d in condition_displays.dropna().str.lower():
        terms.add(d)
        if d.endswith(")") and " (" in d:
            terms.add(d[: d.rfind(" (")])
    return sorted((t for t in terms if len(t) >= 4), key=len, reverse=True)


def mask_diagnoses(text: str, vocab: list[str]) -> str:
    t = text.lower()
    for term in vocab:
        if term in t:
            t = t.replace(term, "[dx]")
    return DX_STEMS.sub("[dx]", t)


def content_tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) >= 3 and w not in STOP}


# --------------------------------------------------------------------------- #
# Stage 1: NER
# --------------------------------------------------------------------------- #
def load_ner():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return pipeline("token-classification", model=NER_MODEL, revision=NER_REVISION,
                    aggregation_strategy="max", device=-1)


def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    """Split on line boundaries so each chunk stays under the 512-token limit."""
    chunks, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > max_chars and cur:
            chunks.append(cur)
            cur = ""
        cur += line
    if cur.strip():
        chunks.append(cur)
    return chunks


def extract_entities(texts: list[str], ner=None, batch_size: int = 8) -> list[list[dict]]:
    ner = ner or load_ner()
    flat, owner = [], []
    for i, t in enumerate(texts):
        for c in chunk_text(t):
            flat.append(c)
            owner.append(i)
    results: list[list[dict]] = [[] for _ in texts]
    for i, ents in zip(owner, ner(flat, batch_size=batch_size)):
        for e in ents:
            word = e["word"].strip()
            if float(e["score"]) >= NER_MIN_SCORE and len(word) >= 2 and not word.startswith("##"):
                results[i].append({"entity_group": e["entity_group"], "text": word,
                                   "score": float(e["score"])})
    return results


def coverage(notes: pd.DataFrame, entities: list[list[dict]], items: pd.DataFrame) -> dict:
    items = items.dropna(subset=["display"])
    by_enc = {k: g for k, g in items.groupby("encounter_id")}
    rows = []
    for (_, note), ents in zip(notes.iterrows(), entities):
        g = by_enc.get(note["encounter_id"])
        if g is None:
            continue
        text_l = note["text"].lower()
        tok_by_type: dict[str, set[str]] = {}
        for e in ents:
            tok_by_type.setdefault(e["entity_group"], set()).update(content_tokens(e["text"]))
        for _, it in g.drop_duplicates(["resource_type", "display"]).iterrows():
            toks = content_tokens(it["display"])
            if not toks:
                continue
            compat = set().union(*(tok_by_type.get(t, set()) for t in COMPATIBLE_TYPES[it["resource_type"]]))
            any_type = set().union(*tok_by_type.values()) if tok_by_type else set()
            name = it["display"].lower()
            name = name[: name.rfind(" (")] if name.endswith(")") and " (" in name else name
            rows.append({
                "resource_type": it["resource_type"],
                "recovered_typed": len(toks & compat) / len(toks) >= 0.5,
                "recovered_any_type": len(toks & any_type) / len(toks) >= 0.5,
                "verbatim_in_text": name in text_l,
            })
    df = pd.DataFrame(rows)
    out = {}
    for rt, g in [("all", df), *df.groupby("resource_type")]:
        out[rt] = {"n_items": int(len(g)),
                   "recall_type_matched": float(g["recovered_typed"].mean()),
                   "recall_any_type": float(g["recovered_any_type"].mean()),
                   "verbatim_mention_rate": float(g["verbatim_in_text"].mean())}
    return out


# --------------------------------------------------------------------------- #
# Stage 2: embeddings + classifiers
# --------------------------------------------------------------------------- #
class ClinicalBertEmbedder:
    def __init__(self):
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        # The pinned revision ships only pytorch_model.bin. Loading from a local snapshot
        # of exactly that revision stops transformers from fetching an auto-converted
        # safetensors copy from another ref of the Hub repository.
        local = snapshot_download(EMB_MODEL, revision=EMB_REVISION,
                                  allow_patterns=["config.json", "vocab.txt", "pytorch_model.bin"])
        self.tok = AutoTokenizer.from_pretrained(local)
        self.model = AutoModel.from_pretrained(local, use_safetensors=False).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            batch = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                             max_length=MAX_TOKENS, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((hidden * mask).sum(1) / mask.sum(1)).numpy()
        return out


def cached_embeddings(texts: list[str], tag: str, cache_dir: Path) -> np.ndarray:
    key = hashlib.sha256(("\x00".join(texts) + EMB_REVISION + "bin").encode()).hexdigest()[:16]
    path = cache_dir / f"emb_{tag}_{key}.npy"
    if path.exists():
        log.info("Loaded cached %s embeddings %s", tag, path.name)
        return np.load(path)
    log.info("Embedding %d notes with Bio_ClinicalBERT (%s)...", len(texts), tag)
    emb = ClinicalBertEmbedder().encode(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def tfidf_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True,
                                  token_pattern=r"(?u)\[dx\]|\b[a-z][a-z0-9]+\b")),
        ("clf", OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))),
    ])


def embedding_model() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", OneVsRestClassifier(LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))),
    ])


def patient_folds(groups: np.ndarray, n_splits: int = 5, seed: int = SEED):
    """GroupKFold by patient: no patient_id appears in both train and test."""
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(gkf.split(np.zeros(len(groups)), groups=groups))


def mention_rates(notes: pd.DataFrame, conditions: pd.DataFrame) -> dict:
    """Among label-positive notes, how often is any condition name of that phenotype written in the note?"""
    from parse_fhir import PHENOTYPES
    out = {}
    text_l = notes["text"].str.lower()
    for lab, codes in PHENOTYPES.items():
        names = build_mask_vocab(conditions.loc[conditions["code"].isin(codes), "display"].drop_duplicates())
        pos = notes[lab] == 1
        hit = text_l[pos].map(lambda t: any(n in t for n in names))
        neg_hit = text_l[~pos].map(lambda t: any(n in t for n in names))
        out[lab] = {"positive_notes": int(pos.sum()),
                    "positive_notes_naming_condition": float(hit.mean()) if pos.any() else None,
                    "negative_notes_naming_condition": float(neg_hit.mean())}
    return out


def evaluate(Y: np.ndarray, P: np.ndarray) -> dict:
    per = {}
    for j, lab in enumerate(LABELS):
        y, p = Y[:, j], P[:, j]
        per[lab] = {"prevalence": float(y.mean()), "auroc": float(roc_auc_score(y, p)),
                    "average_precision": float(average_precision_score(y, p)),
                    "f1_at_0.5": float(f1_score(y, p >= 0.5)), "brier": float(brier_score_loss(y, p))}
    macro = {k: float(np.mean([per[l][k] for l in LABELS]))
             for k in ("auroc", "average_precision", "f1_at_0.5", "brier")}
    micro = {"auroc": float(roc_auc_score(Y.ravel(), P.ravel())),
             "average_precision": float(average_precision_score(Y.ravel(), P.ravel())),
             "f1_at_0.5": float(f1_score(Y.ravel(), P.ravel() >= 0.5))}
    return {"per_label": per, "macro": macro, "micro": micro}


def cross_validate(make_model, X, Y: np.ndarray, folds) -> tuple[dict, np.ndarray]:
    P = np.zeros_like(Y, dtype=float)
    for tr, te in folds:
        Xtr = X[tr] if not isinstance(X, list) else [X[i] for i in tr]
        Xte = X[te] if not isinstance(X, list) else [X[i] for i in te]
        P[te] = make_model().fit(Xtr, Y[tr]).predict_proba(Xte)
    return evaluate(Y, P), P


# --------------------------------------------------------------------------- #
# Inference API
# --------------------------------------------------------------------------- #
def predict_note(text: str, bundle: dict, ner=None) -> dict:
    """Entities + phenotype probabilities for one raw clinical note."""
    entities = extract_entities([text], ner=ner)[0]
    masked = mask_diagnoses(text, bundle["mask_vocab"])
    model = bundle["models"][bundle["primary_model"]]
    if bundle["primary_model"].startswith("clinicalbert"):
        X = ClinicalBertEmbedder().encode([masked])
    else:
        X = [masked]
    probs = model.predict_proba(X)[0]
    return {"entities": entities, "masked_text": masked,
            "probabilities": {lab: float(p) for lab, p in zip(bundle["labels"], probs)}}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_entities(counts: pd.Series, cov: dict, n_notes: int, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]})
    top = counts.head(15)[::-1]
    a1.barh(top.index, top.values, color=COLORS[0], height=0.65)
    for y, v in enumerate(top.values):
        a1.text(v, y, f" {v:,}", va="center", fontsize=8, color=INK_2)
    a1.set_xlabel("Extracted entities (score >= 0.5)")
    a1.set_title(f"Entity types extracted from {n_notes:,} notes", loc="left", color=INK, fontsize=11)
    _style(a1)
    a1.tick_params(axis="y", colors=INK)

    types = ["Condition", "MedicationRequest", "Procedure"]
    x = np.arange(len(types))
    w = 0.38
    typed = [cov[t]["recall_type_matched"] for t in types]
    verb = [cov[t]["verbatim_mention_rate"] for t in types]
    a2.bar(x - w / 2, typed, w, color=COLORS[0], label="NER recall (type-matched)")
    a2.bar(x + w / 2, verb, w, color=COLORS[1], label="Name appears verbatim in note")
    for xi, v in zip(x - w / 2, typed):
        a2.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    for xi, v in zip(x + w / 2, verb):
        a2.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    a2.set_xticks(x, [f"{t}\n(n={cov[t]['n_items']:,})" for t in types])
    a2.set_ylim(0, 1.1)
    a2.set_ylabel("Share of FHIR items for the note's encounter")
    a2.set_title("Coverage vs. FHIR ground truth", loc="left", color=INK, fontsize=11)
    _style(a2, "y")
    a2.tick_params(axis="x", colors=INK)
    a2.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_classification(results: dict, path: Path) -> None:
    configs = list(results)
    labels = LABELS + ["macro"]
    names = [LABEL_NAMES.get(l, "Macro average") for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=200, sharey=True)
    for ax, metric, title in zip(axes, ("auroc", "average_precision"),
                                 ("AUROC", "Average precision (PR-AUC)")):
        y = np.arange(len(labels))[::-1]
        h = 0.8 / len(configs)
        for k, cfg in enumerate(configs):
            r = results[cfg]
            vals = [r["per_label"][l][metric] if l != "macro" else r["macro"][metric] for l in labels]
            ax.barh(y + (len(configs) - 1) / 2 * h - k * h, vals, h * 0.92, color=COLORS[k],
                    label=results[cfg]["display_name"])
            for yi, v in zip(y + (len(configs) - 1) / 2 * h - k * h, vals):
                ax.text(v + 0.005, yi, f"{v:.2f}", va="center", fontsize=7, color=INK_2)
        if metric == "average_precision":
            prev = [results[configs[0]]["per_label"][l]["prevalence"] for l in LABELS]
            for yi, pv in zip(y[:-1], prev):
                ax.plot([pv, pv], [yi - 0.42, yi + 0.42], color=INK, lw=1.2, ls=":")
            ax.plot([], [], color=INK, lw=1.2, ls=":", label="Prevalence (no-skill)")
        else:
            ax.axvline(0.5, color=INK, lw=1.2, ls=":", label="Chance (0.5)")
        ax.set_xlim(0, 1.1)
        ax.set_yticks(y, names)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        _style(ax)
        ax.tick_params(axis="y", colors=INK)
    handles, labels_ = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    handles.append(h2[-1] if l2[-1].startswith("Prevalence") else h2[0])
    labels_.append("Prevalence (no-skill AP)")
    fig.legend(handles, labels_, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Out-of-fold performance, 5-fold patient-grouped CV", color=INK_2, fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def sample_notes(notes: pd.DataFrame, max_per_patient: int, seed: int = SEED) -> pd.DataFrame:
    if max_per_patient <= 0:
        return notes.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in sorted(notes.groupby("patient_id").groups.items()):
        idx = np.sort(np.asarray(idx))
        keep.extend(idx if len(idx) <= max_per_patient else rng.choice(idx, max_per_patient, replace=False))
    return notes.loc[sorted(keep)].sort_values(["patient_id", "note_date", "note_id"]).reset_index(drop=True)


def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    return o


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clinical NER + phenotype classification")
    p.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    p.add_argument("--models", type=Path, default=MODELS_DIR)
    p.add_argument("--max-notes-per-patient", type=int, default=12, help="0 = use every note")
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    all_notes = pd.read_parquet(args.processed / "fhir_clinical_notes.parquet")
    conditions = pd.read_parquet(args.processed / "conditions.parquet")
    items = pd.read_parquet(args.processed / "encounter_items.parquet")
    notes = sample_notes(all_notes, args.max_notes_per_patient)
    log.info("Using %d of %d notes from %d patients", len(notes), len(all_notes), notes["patient_id"].nunique())

    # ---------------- Stage 1: NER ----------------
    ner_key = hashlib.sha256(("\x00".join(notes["note_id"]) + NER_REVISION + str(NER_MIN_SCORE))
                             .encode()).hexdigest()[:16]
    ner_cache = args.processed / f"note_entities_{ner_key}.parquet"
    if ner_cache.exists():
        log.info("Loaded cached NER output %s", ner_cache.name)
        ent_df = pd.read_parquet(ner_cache)
        grouped = {k: g.drop(columns="note_id").to_dict("records") for k, g in ent_df.groupby("note_id")}
        entities = [grouped.get(nid, []) for nid in notes["note_id"]]
    else:
        log.info("Running biomedical NER...")
        entities = extract_entities(notes["text"].tolist(), ner=load_ner())
        ent_df = pd.DataFrame([{"note_id": nid, **e} for nid, ents in zip(notes["note_id"], entities)
                               for e in ents])
        ent_df.to_parquet(ner_cache, index=False)
    counts = ent_df["entity_group"].value_counts()
    cov = coverage(notes, entities, items)
    log.info("NER: %d entities; coverage %s", len(ent_df), json.dumps(_round(cov, 3)))

    # ---------------- Stage 2: phenotype classifier ----------------
    vocab = build_mask_vocab(conditions["display"])
    full_text = notes["text"].str.lower().tolist()
    masked_text = [mask_diagnoses(t, vocab) for t in notes["text"]]
    residual = float(np.mean([bool(re.search(r"\((?:disorder|finding|situation)\)", t)) for t in masked_text]))
    Y = notes[LABELS].to_numpy()
    groups = notes["patient_id"].to_numpy()
    folds = patient_folds(groups, args.folds)
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(groups[te])

    emb_masked = cached_embeddings(masked_text, "masked", args.processed / "embeddings")
    configs = {
        "tfidf_full": ("TF-IDF + LR, full text (diagnoses unmasked)", tfidf_model, full_text),
        "tfidf_masked": ("TF-IDF + LR, diagnosis-masked", tfidf_model, masked_text),
        "clinicalbert_masked": ("Bio_ClinicalBERT + LR, diagnosis-masked", embedding_model, emb_masked),
    }
    results = {}
    for key, (name, factory, X) in configs.items():
        res, _ = cross_validate(factory, X, Y, folds)
        res["display_name"] = name
        results[key] = res
        log.info("%-45s macro AUROC %.3f  macro AP %.3f  macro F1 %.3f", name,
                 res["macro"]["auroc"], res["macro"]["average_precision"], res["macro"]["f1_at_0.5"])

    masked_keys = ["tfidf_masked", "clinicalbert_masked"]
    primary = max(masked_keys, key=lambda k: results[k]["macro"]["auroc"])
    final = {"tfidf_masked": tfidf_model().fit(masked_text, Y),
             "clinicalbert_masked": embedding_model().fit(emb_masked, Y)}
    args.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "labels": LABELS, "mask_vocab": vocab, "models": final, "primary_model": primary,
        "ner_model": {"name": NER_MODEL, "revision": NER_REVISION},
        "embedding_model": {"name": EMB_MODEL, "revision": EMB_REVISION},
    }, args.models / "phenotype_classifier.joblib")

    args.reports.mkdir(parents=True, exist_ok=True)
    plot_entities(counts, cov, len(notes), args.reports / "entity_distribution.png")
    plot_classification(results, args.reports / "classification_performance.png")
    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"source": "Synthea 100-patient sample, FHIR R4", "patients": int(notes["patient_id"].nunique()),
                 "notes_total": int(len(all_notes)), "notes_used": int(len(notes)),
                 "max_notes_per_patient": args.max_notes_per_patient, "sampling_seed": SEED,
                 "label_prevalence_used_notes": {l: float(notes[l].mean()) for l in LABELS},
                 "patients_ever_positive_used_notes": {l: int(notes.groupby("patient_id")[l].max().sum())
                                                       for l in LABELS}},
        "ner": {"model": NER_MODEL, "revision": NER_REVISION, "min_score": NER_MIN_SCORE,
                "entities_total": int(len(ent_df)),
                "entities_per_note_mean": float(len(ent_df) / len(notes)),
                "entity_type_counts": {k: int(v) for k, v in counts.items()},
                "coverage_vs_fhir": cov},
        "classification": {
            "validation": f"{args.folds}-fold GroupKFold by patient_id (out-of-fold predictions)",
            "masking": {"vocab_terms": len(vocab),
                        "notes_with_residual_semantic_tag_after_masking": residual},
            "embedding_model": {"name": EMB_MODEL, "revision": EMB_REVISION, "max_tokens": MAX_TOKENS,
                                "pooling": "attention-masked mean of last hidden layer"},
            "explicit_mention_rates": mention_rates(notes, conditions),
            "primary_model": primary,
            "results": results,
        },
    }
    (args.reports / "nlp_metrics.json").write_text(json.dumps(_round(metrics), indent=2))
    log.info("Primary model: %s. Wrote reports and models.", primary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
