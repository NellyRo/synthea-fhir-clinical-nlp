"""Parse Synthea HL7 FHIR R4 patient Bundles into analysis-ready tables.

For every patient ``Bundle`` (``resourceType == "Bundle"`` containing a
``Patient``), this extracts:

* ``Patient``            -> demographics
* ``Condition``          -> SNOMED-CT coded conditions with onset / abatement
* ``DocumentReference``  -> free-text clinical notes (base64 ``attachment.data``)
  ``DiagnosticReport``   -> ``presentedForm`` notes, used only for encounters
                            that have no DocumentReference (avoids duplicates)
* ``MedicationRequest`` / ``Procedure`` / ``Condition`` per encounter -> the
  structured "ground truth" that the NER coverage evaluation compares against.

Phenotype labels (SNOMED-CT value sets in ``PHENOTYPES``) are assigned per
note: a phenotype is *active* for a note if the patient has a matching
Condition with onset date <= note date and no abatement before the note date.
Dates are compared at day resolution because Synthea stamps a Condition's
onset a few minutes *after* the encounter whose note already lists it.

Hospital / practitioner bundles in the archive are skipped.

Outputs (``data/processed/``):
    fhir_clinical_notes.parquet  one row per note, with demographics + labels
    patients.parquet, conditions.parquet, encounter_items.parquet
and ``reports/parse_summary.json``.

Usage:
    python src/parse_fhir.py [--raw data/raw] [--out data/processed]
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

SNOMED = "http://snomed.info/sct"

# Cardiovascular / metabolic phenotypes (SNOMED-CT concept ids).
PHENOTYPES: dict[str, dict[str, str]] = {
    "hypertension": {
        "59621000": "Essential hypertension",
    },
    "diabetes_spectrum": {
        "714628002": "Prediabetes",
        "44054006": "Diabetes mellitus type 2",
        "127013003": "Disorder of kidney due to diabetes mellitus",
        "90781000119102": "Microalbuminuria due to type 2 diabetes mellitus",
        "157141000119108": "Proteinuria due to type 2 diabetes mellitus",
        "368581000119106": "Neuropathy due to type 2 diabetes mellitus",
        "1551000119108": "Nonproliferative diabetic retinopathy due to type 2 diabetes mellitus",
        "1501000119109": "Proliferative diabetic retinopathy due to type II diabetes mellitus",
        "97331000119101": "Macular edema and retinopathy due to type 2 diabetes mellitus",
    },
    "obesity": {
        "162864005": "Body mass index 30+ - obesity",
        "408512008": "Body mass index 40+ - severely obese",
    },
    "metabolic_syndrome": {
        "237602007": "Metabolic syndrome X",
    },
    "ischemic_heart_disease": {
        "414545008": "Ischemic heart disease",
        "53741008": "Coronary arteriosclerosis",
        "22298006": "Myocardial infarction",
        "401303003": "Acute ST segment elevation myocardial infarction",
        "401314000": "Acute non-ST segment elevation myocardial infarction",
        "399211009": "History of myocardial infarction",
        "399261000": "History of coronary artery bypass grafting",
    },
}
LABELS = list(PHENOTYPES)

log = logging.getLogger("parse_fhir")


class FHIRParseError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def decode_attachment(data: str) -> str:
    """Strictly decode a base64 FHIR ``Attachment.data`` to UTF-8 text."""
    if not isinstance(data, str) or not data.strip():
        raise FHIRParseError("empty attachment data")
    try:
        raw = base64.b64decode(data, validate=True)
        text = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise FHIRParseError(f"corrupt attachment: {exc}") from exc
    if not text.strip():
        raise FHIRParseError("attachment decodes to empty text")
    return text


def ref_id(ref: dict | None) -> str | None:
    """'urn:uuid:abc' / 'Encounter/abc' -> 'abc'."""
    if not ref or "reference" not in ref:
        return None
    r = ref["reference"]
    return r.split(":")[-1].split("/")[-1]


def first_coding(concept: dict | None, system: str | None = None) -> dict:
    for c in (concept or {}).get("coding", []):
        if system is None or c.get("system") == system:
            return c
    return {}


def day(ts: str | None) -> pd.Timestamp | pd.NaT:
    return pd.Timestamp(ts[:10]) if ts else pd.NaT


def strip_semantic_tag(display: str) -> str:
    """'Essential hypertension (disorder)' -> 'Essential hypertension'."""
    if display.endswith(")") and " (" in display:
        return display[: display.rfind(" (")]
    return display


# --------------------------------------------------------------------------- #
# Bundle parsing
# --------------------------------------------------------------------------- #
def load_bundle(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        bundle = json.load(fh)
    if bundle.get("resourceType") != "Bundle" or not isinstance(bundle.get("entry"), list):
        raise FHIRParseError(f"{path.name} is not a FHIR Bundle")
    return bundle


def parse_bundle(bundle: dict) -> dict[str, list[dict]] | None:
    """Return row lists for one patient bundle, or None for non-patient bundles."""
    resources = [e["resource"] for e in bundle["entry"] if "resource" in e]
    patients = [r for r in resources if r.get("resourceType") == "Patient"]
    if not patients:
        return None
    if len(patients) != 1:
        raise FHIRParseError("bundle has more than one Patient")
    pat = patients[0]
    pid = pat["id"]

    by_id = {r.get("id"): r for r in resources}
    out: dict[str, list[dict]] = {"patients": [], "conditions": [], "notes": [], "items": []}
    out["patients"].append({
        "patient_id": pid,
        "gender": pat.get("gender"),
        "birth_date": pd.Timestamp(pat["birthDate"]) if pat.get("birthDate") else pd.NaT,
        "deceased_date": day(pat.get("deceasedDateTime")),
    })

    note_encounters: set[str] = set()
    dr_notes: list[dict] = []
    for r in resources:
        rt = r.get("resourceType")
        enc = ref_id(r.get("encounter")) if rt != "DocumentReference" else None

        if rt == "Condition":
            c = first_coding(r.get("code"), SNOMED)
            out["conditions"].append({
                "patient_id": pid, "encounter_id": enc, "code": c.get("code"),
                "display": c.get("display"), "onset": day(r.get("onsetDateTime")),
                "abatement": day(r.get("abatementDateTime")),
            })
            out["items"].append({"patient_id": pid, "encounter_id": enc, "resource_type": "Condition",
                                 "code": c.get("code"), "display": c.get("display")})

        elif rt == "MedicationRequest":
            concept = r.get("medicationCodeableConcept")
            if concept is None:
                med = by_id.get(ref_id(r.get("medicationReference")), {})
                concept = med.get("code")
            c = first_coding(concept)
            out["items"].append({"patient_id": pid, "encounter_id": enc, "resource_type": "MedicationRequest",
                                 "code": c.get("code"), "display": c.get("display")})

        elif rt == "Procedure":
            c = first_coding(r.get("code"))
            out["items"].append({"patient_id": pid, "encounter_id": enc, "resource_type": "Procedure",
                                 "code": c.get("code"), "display": c.get("display")})

        elif rt == "DocumentReference":
            enc_id = ref_id((r.get("context", {}).get("encounter") or [None])[0])
            for content in r.get("content", []):
                att = content.get("attachment", {})
                if not str(att.get("contentType", "")).startswith("text/plain"):
                    continue
                out["notes"].append({
                    "note_id": r["id"], "patient_id": pid, "encounter_id": enc_id,
                    "note_date": day(r.get("date") or r.get("context", {}).get("period", {}).get("start")),
                    "note_type": first_coding(r.get("type")).get("display"),
                    "source": "DocumentReference",
                    "text": decode_attachment(att.get("data", "")),
                })
                note_encounters.add(enc_id)

        elif rt == "DiagnosticReport":
            for form in r.get("presentedForm", []):
                if str(form.get("contentType", "")).startswith("text/plain") and form.get("data"):
                    dr_notes.append({
                        "note_id": r["id"], "patient_id": pid, "encounter_id": enc,
                        "note_date": day(r.get("effectiveDateTime") or r.get("issued")),
                        "note_type": first_coding(r.get("code")).get("display"),
                        "source": "DiagnosticReport",
                        "text": decode_attachment(form["data"]),
                    })
    out["notes"] += [n for n in dr_notes if n["encounter_id"] not in note_encounters]
    return out


def assign_labels(notes: pd.DataFrame, conditions: pd.DataFrame) -> pd.DataFrame:
    """Phenotype active at note date (day resolution) from FHIR Condition resources."""
    notes = notes.copy()
    for label, codes in PHENOTYPES.items():
        cond = conditions[conditions["code"].isin(codes)][["patient_id", "onset", "abatement"]]
        m = notes[["note_id", "patient_id", "note_date"]].merge(cond, on="patient_id", how="inner")
        active = (m["onset"] <= m["note_date"]) & (m["abatement"].isna() | (m["abatement"] >= m["note_date"]))
        positive = set(m.loc[active, "note_id"])
        notes[label] = notes["note_id"].isin(positive).astype(int)
    return notes


def parse_directory(raw_dir: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    rows: dict[str, list[dict]] = {"patients": [], "conditions": [], "notes": [], "items": []}
    stats = Counter()
    for path in sorted(raw_dir.glob("*.json")):
        bundle = load_bundle(path)
        parsed = parse_bundle(bundle)
        if parsed is None:
            stats["non_patient_bundles"] += 1
            continue
        stats["patient_bundles"] += 1
        for k in rows:
            rows[k] += parsed[k]

    tables = {k: pd.DataFrame(v) for k, v in rows.items()}
    notes = tables["notes"].merge(tables["patients"][["patient_id", "gender", "birth_date"]],
                                  on="patient_id", how="left")
    notes["age_at_note"] = ((notes["note_date"] - notes["birth_date"]).dt.days / 365.25).round(1)
    notes["n_chars"] = notes["text"].str.len()
    notes = assign_labels(notes, tables["conditions"])
    tables["notes"] = notes.sort_values(["patient_id", "note_date", "note_id"]).reset_index(drop=True)

    stats.update({
        "notes": len(notes),
        "notes_from_documentreference": int((notes["source"] == "DocumentReference").sum()),
        "notes_from_diagnosticreport": int((notes["source"] == "DiagnosticReport").sum()),
        "empty_or_corrupt_notes": 0,  # decode_attachment raises on any; reaching here means none
        "conditions": len(tables["conditions"]),
        "encounter_items": len(tables["items"]),
    })
    return tables, dict(stats)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Parse Synthea FHIR R4 bundles")
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    tables, stats = parse_directory(args.raw)
    args.out.mkdir(parents=True, exist_ok=True)
    tables["notes"].to_parquet(args.out / "fhir_clinical_notes.parquet", index=False)
    tables["patients"].to_parquet(args.out / "patients.parquet", index=False)
    tables["conditions"].to_parquet(args.out / "conditions.parquet", index=False)
    tables["items"].to_parquet(args.out / "encounter_items.parquet", index=False)

    notes = tables["notes"]
    summary = {
        **stats,
        "patients": int(notes["patient_id"].nunique()),
        "notes_per_patient_median": float(notes.groupby("patient_id").size().median()),
        "note_words_median": float(notes["text"].str.split().str.len().median()),
        "label_prevalence_notes": {lab: round(float(notes[lab].mean()), 4) for lab in LABELS},
        "label_patients_ever_positive": {lab: int(notes.groupby("patient_id")[lab].max().sum()) for lab in LABELS},
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "parse_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Parsed %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
