"""Tests for FHIR parsing, patient-level splitting and end-to-end NLP inference.

Unit tests use small hand-built FHIR resources (always run). Integration tests
use the real Synthea data and trained models produced by the pipeline, and are
skipped only if the pipeline has not been run yet.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parse_fhir import (LABELS, FHIRParseError, assign_labels, decode_attachment,  # noqa: E402
                        load_bundle, parse_bundle)

RAW = ROOT / "data" / "raw"
NOTES = ROOT / "data" / "processed" / "fhir_clinical_notes.parquet"
MODEL = ROOT / "models" / "phenotype_classifier.joblib"
needs_raw = pytest.mark.skipif(not any(RAW.glob("*.json")), reason="run src/download_data.py first")
needs_notes = pytest.mark.skipif(not NOTES.exists(), reason="run src/parse_fhir.py first")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run src/nlp_pipeline.py first")

NOTE_TEXT = (
    "2021-03-04\n\n# Chief Complaint\nNo complaints.\n\n# History of Present Illness\n"
    "Pat is a 61 year-old male. Patient has a history of essential hypertension (disorder).\n\n"
    "# Medications\nlisinopril 10 mg oral tablet; 24 hr metformin hydrochloride 500 mg extended release oral tablet\n\n"
    "# Assessment and Plan\nPatient is presenting with prediabetes (finding).\n\n## Plan\n"
    "The following procedures were conducted:\n- depression screening (procedure)\n"
)


def b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def make_bundle(note_data: str | None = None) -> dict:
    enc = "enc-1"
    return {
        "resourceType": "Bundle", "type": "transaction",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "p1", "gender": "male", "birthDate": "1960-01-01"}},
            {"resource": {"resourceType": "Encounter", "id": enc}},
            {"resource": {"resourceType": "Condition", "id": "c1", "encounter": {"reference": f"urn:uuid:{enc}"},
                          "code": {"coding": [{"system": "http://snomed.info/sct", "code": "59621000",
                                               "display": "Essential hypertension (disorder)"}]},
                          "onsetDateTime": "2021-03-04T09:30:00+00:00"}},
            {"resource": {"resourceType": "Medication", "id": "m1",
                          "code": {"coding": [{"code": "314076", "display": "lisinopril 10 MG Oral Tablet"}]}}},
            {"resource": {"resourceType": "MedicationRequest", "id": "mr1",
                          "encounter": {"reference": f"urn:uuid:{enc}"},
                          "medicationReference": {"reference": "urn:uuid:m1"}}},
            {"resource": {"resourceType": "DocumentReference", "id": "d1",
                          "date": "2021-03-04T09:00:00+00:00",
                          "type": {"coding": [{"display": "History and physical note"}]},
                          "context": {"encounter": [{"reference": f"urn:uuid:{enc}"}]},
                          "content": [{"attachment": {"contentType": "text/plain; charset=utf-8",
                                                      "data": note_data if note_data is not None else b64(NOTE_TEXT)}}]}},
        ],
    }


# --------------------------------------------------------------------------- #
# 1. FHIR R4 parsing and base64 note decoding
# --------------------------------------------------------------------------- #
def test_decode_attachment_roundtrip():
    assert decode_attachment(b64(NOTE_TEXT)) == NOTE_TEXT


@pytest.mark.parametrize("bad", ["", "   ", "not*base64!!", b64("   \n "),
                                 base64.b64encode(b"\xff\xfe\xfa").decode()])
def test_decode_attachment_rejects_empty_or_corrupt(bad):
    with pytest.raises(FHIRParseError):
        decode_attachment(bad)


def test_parse_bundle_extracts_resources():
    out = parse_bundle(make_bundle())
    assert out["patients"][0]["patient_id"] == "p1"
    assert out["notes"][0]["text"] == NOTE_TEXT
    assert out["notes"][0]["encounter_id"] == "enc-1"
    assert out["conditions"][0]["code"] == "59621000"
    meds = [i for i in out["items"] if i["resource_type"] == "MedicationRequest"]
    assert meds[0]["display"] == "lisinopril 10 MG Oral Tablet"  # resolved via medicationReference


def test_parse_bundle_raises_on_corrupt_note():
    with pytest.raises(FHIRParseError):
        parse_bundle(make_bundle(note_data="%%%corrupt%%%"))


def test_non_patient_bundle_is_skipped(tmp_path):
    path = tmp_path / "hospitalInformation.json"
    path.write_text(json.dumps({"resourceType": "Bundle", "type": "batch",
                                "entry": [{"resource": {"resourceType": "Organization", "id": "o1"}}]}))
    assert parse_bundle(load_bundle(path)) is None


def test_load_bundle_rejects_non_bundle(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"resourceType": "Patient", "id": "p"}))
    with pytest.raises(FHIRParseError):
        load_bundle(path)


def test_label_uses_day_resolution_onset():
    out = parse_bundle(make_bundle())
    notes = pd.DataFrame(out["notes"])
    labelled = assign_labels(notes, pd.DataFrame(out["conditions"]))
    # onset 09:30 is after the note timestamp 09:00 but on the same day -> active
    assert labelled.loc[0, "hypertension"] == 1
    assert labelled.loc[0, "obesity"] == 0


@needs_raw
def test_real_bundles_are_valid_fhir():
    files = sorted(RAW.glob("*.json"))
    n_patient = 0
    for f in files:
        b = load_bundle(f)
        assert b["resourceType"] == "Bundle"
        if parse_bundle(b) is not None:
            n_patient += 1
    assert n_patient >= 100


@needs_notes
def test_real_notes_decoded_cleanly():
    notes = pd.read_parquet(NOTES)
    assert len(notes) > 1000
    assert notes["text"].str.strip().str.len().min() > 50
    assert not notes["text"].str.contains("�").any(), "replacement characters -> bad decoding"
    assert notes["text"].str.contains("# ").all(), "every Synthea note has markdown section headers"
    assert notes["patient_id"].notna().all() and notes["note_date"].notna().all()
    assert set(LABELS) <= set(notes.columns)
    assert notes[LABELS].isin([0, 1]).all().all()


# --------------------------------------------------------------------------- #
# 2. Zero patient leakage between train and test splits
# --------------------------------------------------------------------------- #
def _check_disjoint(groups, folds):
    assert len(folds) >= 2
    tested = np.concatenate([te for _, te in folds])
    assert np.array_equal(np.sort(tested), np.arange(len(groups))), "each note tested exactly once"
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(set(groups[te])), "patient_id in both train and test"


def test_patient_folds_disjoint_synthetic():
    from nlp_pipeline import patient_folds
    rng = np.random.default_rng(0)
    groups = np.repeat([f"p{i}" for i in range(40)], rng.integers(1, 30, 40))
    for seed in range(5):
        _check_disjoint(groups, patient_folds(groups, 5, seed))


@needs_notes
def test_patient_folds_disjoint_real():
    from nlp_pipeline import patient_folds, sample_notes
    notes = sample_notes(pd.read_parquet(NOTES), 12)
    groups = notes["patient_id"].to_numpy()
    _check_disjoint(groups, patient_folds(groups, 5))


# --------------------------------------------------------------------------- #
# 3. End-to-end inference: entities + valid probabilities
# --------------------------------------------------------------------------- #
def test_masking_removes_diagnosis_mentions():
    from nlp_pipeline import build_mask_vocab, mask_diagnoses
    vocab = build_mask_vocab(pd.Series(["Essential hypertension (disorder)", "Prediabetes (finding)"]))
    masked = mask_diagnoses(NOTE_TEXT, vocab)
    assert "hypertension" not in masked and "prediabetes" not in masked
    assert "(disorder)" not in masked and "(finding)" not in masked
    assert "lisinopril" in masked and "metformin" in masked  # treatment evidence is kept


@needs_model
def test_end_to_end_inference_on_sample_note():
    import joblib
    from nlp_pipeline import predict_note
    bundle = joblib.load(MODEL)
    out = predict_note(NOTE_TEXT, bundle)

    ents = out["entities"]
    assert len(ents) > 0
    assert all({"entity_group", "text", "score"} <= set(e) for e in ents)
    assert all(0.0 <= e["score"] <= 1.0 for e in ents)
    groups = {e["entity_group"] for e in ents}
    assert "Medication" in groups, groups

    probs = out["probabilities"]
    assert set(probs) == set(LABELS)
    assert all(np.isfinite(p) and 0.0 <= p <= 1.0 for p in probs.values())
    assert "hypertension" not in out["masked_text"]


@needs_model
@needs_notes
def test_saved_models_probabilities_on_real_notes():
    import joblib
    from nlp_pipeline import mask_diagnoses
    bundle = joblib.load(MODEL)
    notes = pd.read_parquet(NOTES).sample(20, random_state=1)
    masked = [mask_diagnoses(t, bundle["mask_vocab"]) for t in notes["text"]]
    P = bundle["models"]["tfidf_masked"].predict_proba(masked)
    assert P.shape == (20, len(LABELS))
    assert np.all((P >= 0) & (P <= 1))
