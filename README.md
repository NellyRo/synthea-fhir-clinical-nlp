# Clinical NLP on HL7 FHIR R4: Synthea Notes → Entities → Cardiometabolic Phenotypes

## At a glance

| | |
|---|---|
| **Question** | How much clinical information can NLP recover from notes, and can note text identify cardiometabolic conditions recorded in the structured FHIR record? |
| **Data** | Synthea FHIR R4 sample: 112 synthetic patients, 7,548 clinical notes (1,342 analysed). |
| **Methods** | FHIR R4 parsing and base64 note decoding, biomedical NER (d4data/biomedical-ner-all), TF-IDF and Bio_ClinicalBERT classifiers, diagnosis masking, patient-grouped cross-validation. |
| **Key result** | NER recovers **88.5%** of prescribed medications but only 48% of diagnoses and 26% of procedures. Diagnosis-masked classifier: macro AUROC **0.88** (hypertension 0.96). |
| **Engineering** | 18 tests (FHIR parsing, patient leakage, end-to-end inference), Docker. |

![Phenotype classification performance](reports/classification_performance.png)

A reproducible pipeline that:

1. **downloads** the public [Synthea](https://synthetichealth.github.io/synthea/) 100-patient sample in **HL7 FHIR R4** format;
2. **parses** the patient `Bundle`s into tidy tables (demographics, SNOMED-CT `Condition`s, medications, procedures) and **decodes** the base64 clinical notes in `DocumentReference`;
3. runs a **pretrained biomedical NER model** on the notes and measures how much of the structured FHIR record it recovers;
4. trains and validates a **multi-label phenotype classifier** that predicts five cardiovascular/metabolic conditions from note text, using FHIR `Condition` resources as ground truth.

Every number and chart below comes from a real end-to-end run on the downloaded data. A clean Docker run reproduces them exactly.

> All data are **synthetic** (Synthea), so there is no PHI. Synthea notes are generated from templates. The results describe how the method behaves on this corpus and do not reflect real-world clinical performance.

---

## 1. HL7 FHIR R4 data model

Each Synthea patient is one FHIR `Bundle` (`type: transaction`) holding every resource for that patient, cross-linked by `urn:uuid:` references:

```
Bundle (one per patient)
├── Patient ─────────────── demographics (gender, birthDate, deceasedDateTime)
├── Encounter ◄──────────── every clinical event below points to its encounter
│   ├── DocumentReference ─ clinical note: content[].attachment.data (base64, text/plain)
│   │                       context.encounter → Encounter, date
│   ├── Condition ────────── code.coding (SNOMED-CT), onsetDateTime, abatementDateTime
│   ├── MedicationRequest ── medicationCodeableConcept (RxNorm)
│   │                        or medicationReference → Medication.code
│   ├── Procedure ────────── code.coding (SNOMED-CT)
│   ├── DiagnosticReport ─── presentedForm (base64), used only if an encounter has no note
│   └── Observation, Claim, ExplanationOfBenefit, Immunization, ...
```

The archive also contains two non-patient bundles (`hospitalInformation*`, `practitionerInformation*`), which the parser skips.

**Parsed corpus** (`reports/parse_summary.json`):

| Item | Count |
|---|---:|
| Patient bundles | 112 |
| Clinical notes (`DocumentReference`) | 7,548 (median 36 per patient, 207 words) |
| Empty or corrupt notes | **0** |
| `Condition` resources | 4,017 |
| Encounter-linked Conditions + MedicationRequests + Procedures | 29,730 |

Base64 notes are decoded strictly: `b64decode(validate=True)`, then UTF-8 decoding in strict mode. Empty, whitespace-only or corrupt attachments raise an error instead of being skipped silently.

## 2. Methodology

### 2.1 Phenotype ground truth from FHIR

Five labels are defined as SNOMED-CT value sets (`src/parse_fhir.py::PHENOTYPES`):

| Label | SNOMED-CT concepts |
|---|---|
| Hypertension | 59621000 essential hypertension |
| Diabetes spectrum | prediabetes, type 2 diabetes and its complications (nephropathy, microalbuminuria, proteinuria, neuropathy, retinopathy) |
| Obesity | BMI 30+ / BMI 40+ findings |
| Metabolic syndrome | 237602007 |
| Ischemic heart disease | ischemic heart disease, coronary arteriosclerosis, MI / STEMI / NSTEMI, history of MI or CABG |

A note is positive for a phenotype if the patient has a matching `Condition` with **onset on or before the note date and no abatement before it**. Dates are compared by calendar day because Synthea stamps a Condition's onset a few minutes after the encounter whose note already lists it.

### 2.2 Note sample

To keep a CPU run under about 15 minutes, and to stop patients with hundreds of visits from dominating the metrics, the pipeline uses **up to 12 notes per patient** (fixed seed 42). That gives **1,342 notes from 112 patients**. `--max-notes-per-patient 0` runs the full corpus.

| Label | Positive notes | Patients ever positive |
|---|---:|---:|
| Hypertension | 25.3% | 36 |
| Diabetes spectrum | 39.2% | 54 |
| Obesity | 36.7% | 48 |
| Metabolic syndrome | 17.5% | 24 |
| Ischemic heart disease | 13.0% | 21 |

### 2.3 Entity extraction

* **Model:** [`d4data/biomedical-ner-all`](https://huggingface.co/d4data/biomedical-ner-all) (DistilBERT trained on MACCROBAT, 42 entity types), pinned to revision `015a4050`. It runs on CPU.
* Notes are split on line boundaries into chunks of up to 512 tokens. Predictions are aggregated to word level, and entities scoring below 0.5 are discarded.
* **Coverage evaluation against FHIR:** for each note, the Conditions, MedicationRequests and Procedures that FHIR records *for that note's encounter* are the reference. An item counts as **recovered** if at least half of its content words appear among entities of a compatible type:
  * Condition → `Disease_disorder`, `Sign_symptom`, `History`
  * MedicationRequest → `Medication`
  * Procedure → `Therapeutic_procedure`, `Diagnostic_procedure`

  As an upper bound, the share of items whose name appears verbatim in the note is also reported.

### 2.4 Phenotype classifier & leakage control

Synthea notes can state a diagnosis verbatim ("Patient is presenting with essential hypertension (disorder)"), so a text classifier could simply copy its label. Two inputs are compared:

* **Full text:** the raw note.
* **Diagnosis-masked text (primary):** all 372 Condition names in the corpus, plus residual diagnosis stems (`hypertens*`, `diabet*`, `obes*`, `coronary`, `myocard*`, ...), are replaced with `[dx]`. Only 0.45% of notes keep any semantic tag afterwards. The model must infer the phenotype from **medications, procedures, labs, care plans and social history**, and those clues are kept (for example metformin, amlodipine, lipid panels).

**Models**

| Model | Features | Classifier |
|---|---|---|
| TF-IDF + LR | word 1–2-grams, sublinear TF, min_df 3 | one-vs-rest logistic regression, balanced class weights |
| Bio_ClinicalBERT + LR | [`emilyalsentzer/Bio_ClinicalBERT`](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) (revision `d5892b39`), attention-masked mean of last layer, 512 tokens | standardise → one-vs-rest LR (C = 0.05), balanced |

**Validation:** 5-fold **GroupKFold with groups = `patient_id`**, so no patient contributes notes to both a training and a test fold. The pipeline asserts this, and the tests check it too. Metrics are computed on out-of-fold predictions.

## 3. Results (real run; source: [`reports/nlp_metrics.json`](reports/nlp_metrics.json))

### 3.1 Entity extraction

The model extracted 53,495 entities (39.9 per note). The most common types are History (10,767), Medication (8,506), Dosage (6,601), Administration (4,750) and Sign_symptom (4,140).

| FHIR resource (for the note's encounter) | Items | NER recall, type-matched | NER recall, any type | Name appears verbatim in note |
|---|---:|---:|---:|---:|
| MedicationRequest | 774 | **88.5%** | 95.7% | 100% |
| Condition | 1,021 | 48.4% | 64.0% | 100% |
| Procedure | 3,774 | 25.5% | 53.6% | 100% |
| **All** | 5,569 | 38.5% | 61.4% | 100% |

Every structured item is written verbatim in its note, so the gaps come from the NER model, not from missing documentation. The model trained on MACCROBAT case reports recovers medications reliably. It often labels Synthea's social-determinant "findings" (employment, stress, education) as `History` rather than as disorders, and it fragments or misses long SNOMED procedure names such as "assessment of health and social care needs". For this templated corpus, a dictionary or rule-based extractor keyed to SNOMED/RxNorm would outperform general biomedical NER. That conclusion is specific to synthetic, templated notes.

![Entity distribution and coverage](reports/entity_distribution.png)

### 3.2 Phenotype classification (out-of-fold, 1,342 notes, 112 patients)

**Primary model: TF-IDF + LR on diagnosis-masked text**

| Label | Prevalence | AUROC | Avg. precision | F1 @ 0.5 | Brier |
|---|---:|---:|---:|---:|---:|
| Hypertension | 0.253 | 0.964 | 0.913 | 0.858 | 0.074 |
| Diabetes spectrum | 0.392 | 0.890 | 0.851 | 0.776 | 0.137 |
| Obesity | 0.367 | 0.824 | 0.697 | 0.638 | 0.167 |
| Metabolic syndrome | 0.175 | 0.936 | 0.847 | 0.738 | 0.076 |
| Ischemic heart disease | 0.130 | 0.793 | 0.315 | 0.379 | 0.121 |
| **Macro average** | | **0.881** | **0.725** | **0.678** | **0.115** |

**Model comparison** (macro average across the five labels; micro AUROC in the last column)

| Configuration | AUROC | Avg. precision | F1 @ 0.5 | Brier | Micro AUROC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR, full text (diagnoses unmasked) | 0.891 | 0.736 | 0.669 | 0.114 | 0.907 |
| **TF-IDF + LR, diagnosis-masked** | **0.881** | **0.725** | **0.678** | **0.115** | **0.903** |
| Bio_ClinicalBERT + LR, diagnosis-masked | 0.862 | 0.687 | 0.646 | 0.130 | 0.884 |

![Classification performance](reports/classification_performance.png)

**Interpretation**

* **Masking barely changes performance (0.891 → 0.881).** Synthea names a condition only in the note of the visit where it was first recorded. Among label-positive notes, the condition is named in just **1.8% (hypertension) to 17.1% (ischemic heart disease)** of cases (`explicit_mention_rates` in the metrics). So even the full-text model mostly reads indirect evidence. The largest drop is for ischemic heart disease (AP 0.41 → 0.32), the label most often named explicitly.
* **Strong labels have specific treatment signatures.** Hypertension (AUROC 0.96) has antihypertensives and hypertension care plans; metabolic syndrome (0.94) and diabetes (0.89) have metformin, HbA1c and lipid panels. Obesity (0.82) and ischemic heart disease (0.79, AP 0.32 against 0.13 prevalence) are hardest: their signals are sparser or shared with other conditions.
* **TF-IDF beats frozen ClinicalBERT here.** Templated notes reward exact lexical cues such as drug names. Mean-pooled embeddings from a frozen model, pretrained on MIMIC-III notes, blur them. Fine-tuning ClinicalBERT is the natural next step, but it isn't practical to run on CPU in this pipeline.
* `models/phenotype_classifier.joblib` contains both fitted classifiers and the masking vocabulary. The masked TF-IDF model is used for inference because it has the best masked AUROC.

## 4. Repository layout

```
.
├── Dockerfile                  # download → parse → NLP pipeline → pytest (CPU only)
├── requirements.txt            # pinned versions (CPU PyTorch)
├── README.md
├── src/
│   ├── download_data.py        # fetch Synthea FHIR R4 zip, verify SHA-256, safe extraction
│   ├── parse_fhir.py           # Bundle → patients / conditions / notes / encounter items; labels
│   └── nlp_pipeline.py         # NER + FHIR coverage, masking, TF-IDF & ClinicalBERT classifiers,
│                               #   patient-grouped CV, plots, predict_note() inference API
├── tests/
│   └── test_fhir_nlp.py        # 18 tests: FHIR/base64 parsing, patient leakage, end-to-end inference
├── reports/                    # tracked outputs of the real run
│   ├── nlp_metrics.json
│   ├── parse_summary.json
│   ├── data_manifest.json      # source URL + SHA-256 of the archive used
│   ├── entity_distribution.png
│   └── classification_performance.png
├── models/
│   └── phenotype_classifier.joblib
└── data/                       # git-ignored; recreated by the scripts
    ├── raw/*.json              # 114 FHIR bundles
    ├── processed/*.parquet     # fhir_clinical_notes, conditions, encounter_items, entities
    └── hf_cache/               # downloaded Hugging Face models
```

## 5. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/parse_fhir.py
```

```bash
python src/nlp_pipeline.py
```

```bash
python -m pytest -v
```

The NLP step takes about 10 minutes on 4 CPU cores. It caches NER output and embeddings in `data/processed/`, so later runs take about 1 minute. On macOS, install the default `torch==2.15.0` wheel instead of the CPU index.

**Reproducibility of the data:** the upstream file is named `..._latest.zip`, so Synthea may republish it. `download_data.py` verifies the archive against the SHA-256 behind these results (`171d47ce…`). If upstream has changed, the script stops and asks you to re-run with `--accept-new-version`.

### Docker

```bash
docker build -t synthea-fhir-nlp .
```

```bash
docker run --rm -v "$PWD/reports:/app/reports" -v "$PWD/models:/app/models" synthea-fhir-nlp
```

The container downloads the data and models, runs the full pipeline and the test suite, and exits non-zero on any failure. If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim`.

### Inference on a new note

```python
import joblib, sys
sys.path.insert(0, "src")
from nlp_pipeline import predict_note

bundle = joblib.load("models/phenotype_classifier.joblib")
out = predict_note(open("note.txt").read(), bundle)
out["entities"]        # [{'entity_group': 'Medication', 'text': 'metformin', 'score': 0.99}, ...]
out["probabilities"]   # {'hypertension': 0.87, 'diabetes_spectrum': 0.93, ...}
```

## 6. Tests

`pytest` runs 18 tests. All of them pass, both locally and inside Docker.

1. **FHIR R4 parsing and base64 decoding:**
   * round-trip decoding of a note;
   * rejection of empty, whitespace-only, invalid-base64 and invalid-UTF-8 attachments;
   * resource extraction from a hand-built Bundle, including resolving `medicationReference` to `Medication`;
   * skipping non-patient bundles and rejecting non-Bundle JSON;
   * day-resolution label logic;
   * every real bundle is a valid FHIR Bundle;
   * every real note is non-empty, free of decoding errors and has section headers.
2. **No patient leakage:** train and test `patient_id` sets are disjoint in every fold, and every note is tested exactly once. This is checked on synthetic multi-note patients across 5 seeds and on the real note sample.
3. **End-to-end inference:**
   * the diagnosis mask removes condition names but keeps medications;
   * `predict_note()` on a sample note returns structured entities (including `Medication`) with scores in [0, 1], plus finite probabilities in [0, 1] for all five phenotypes;
   * the saved model gives valid probabilities on 20 real notes.

## 7. Limitations

* Synthetic, template-generated notes are far more regular than real clinical text. NER coverage and classifier performance would differ on real EHR notes.
* There are 112 patients, so per-label estimates rest on 21–54 positive patients, and this is internal validation only.
* Notes from the same patient are correlated. Grouping by patient prevents leakage, but note-level metrics give more weight to patients with more notes. The 12-note cap limits this.
* ClinicalBERT is used frozen, with mean pooling and 512-token truncation. Notes have a median of about 290 tokens, and a few exceed 512.

## Data & model licences

* **Synthea sample data:** synthetic records generated with [Synthea](https://github.com/synthetichealth/synthea) (Apache-2.0 software). The records carry SNOMED CT, LOINC and RxNorm codes assigned by Synthea. This repository uses only those codes as they appear in the synthetic data, including the short SNOMED CT value sets in `src/parse_fhir.py`; it does not use or redistribute any SNOMED CT release files or OMOP/Athena vocabulary tables. SNOMED CT® is a registered trademark of SNOMED International.
  > Walonoski J, et al. *Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record.* JAMIA 2018;25(3):230–238.
* **`d4data/biomedical-ner-all`:** Apache-2.0.
* **`emilyalsentzer/Bio_ClinicalBERT`:** MIT.
  > Alsentzer E, et al. *Publicly Available Clinical BERT Embeddings.* Clinical NLP Workshop 2019.

## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Nelly Eke Okoroafo. The MIT License covers the code only. The datasets and pretrained models it downloads remain under their own licences and terms of use, as listed above.
