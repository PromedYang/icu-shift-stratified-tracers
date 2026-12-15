# Shift-Stratified ICU TRACERs Across US Hospitals

Analytic code, controlled 17-code medication ontology, deterministic JSON schema, and post-audit validation scripts accompanying the *Academic Medicine* Research Report:

> **Isolating the "Teaching-Hospital Night Effect": Multicenter Development and Generalizability Validation of Shift-Stratified TRACERs Across US Intensive Care Units**

## Data Access & PhysioNet Compliance

**No patient-level data or eICU Collaborative Research Database (eICU-CRD) extracts are included in this repository.**

To reproduce the analyses, researchers must obtain credentialed access to **eICU-CRD version 2.0** via [PhysioNet](https://doi.org/10.13026/C2WM1R) after completing required human subjects research training and signing the PhysioNet Data Use Agreement (DUA).

Place your local Parquet conversion of eICU-CRD tables in a directory and set the environment variable:

```bash
export EICU_PARQUET_DIR="/path/to/eicu_parquet"
```

*(On Windows PowerShell: `$env:EICU_PARQUET_DIR = "E:\eicu_parquet"`)*

## Repository Structure

```text
.
├── ontology/
│   ├── concept_dictionary.csv                # 17-code controlled medication ontology
│   ├── output_schema.json                    # Deterministic JSON schema for LLM harmonization
│   ├── validate_alignment.py                 # Automated structural validator
│   ├── vocab_fingerprint.json                # Input vocabulary reproducibility fingerprint
│   └── clinician_blind_audit_manual_v1.1.md  # Standardized clinician blind-audit manual
├── scripts/
│   ├── compute_clinician_audit_metrics.py    # Inter-rater Cohen's kappa (5,000 bootstraps)
│   ├── eval_kane_scoring.py                  # Kane Scoring metrics & deterministic post-audit guardrails
│   ├── phase4_4a_diagnostics.py              # Cohort derivation & diagnostics
│   ├── phase4_4b_table1.py                   # Baseline balance & SMDs (Table 1)
│   ├── phase4_4c_did.py                      # Hospital FE LPM & GLMM DiD models (Table 2)
│   ├── phase4_4d_gtheory.py                  # Unbalanced REML G-study & D-study
│   ├── phase4_5_reviewer_defense.py          # Sensitivity checks (S1-S6) & 4-hour landmark models
│   ├── phase4_6_wcb_and_dual_gtheory.py      # 2,000-resample Webb WCB & dual-object G/D-study
│   ├── phase4_7_final_lock.py                # Severity-stratified landmark & ICU Day 0 vs Day >= 1
│   └── generate_am_figures.py                # Main Figures 1-3 & Supplemental eFigure 1 (PNG + PDF)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Software Environment

Analyses were executed locally in **DuckDB 2.0.1** and **Python 3.13**. Install Python dependencies with:

```bash
pip install -r requirements.txt
```

## Execution Order

1. **Kane Scoring validation & dictionary guardrails**: `ontology/validate_alignment.py`, `scripts/compute_clinician_audit_metrics.py`, `scripts/eval_kane_scoring.py`
2. **Cohort diagnostics & Table 1**: `scripts/phase4_4a_diagnostics.py`, `scripts/phase4_4b_table1.py`
3. **Difference-in-differences, WCB, sensitivity & landmark models**: `scripts/phase4_4c_did.py`, `scripts/phase4_5_reviewer_defense.py`, `scripts/phase4_6_wcb_and_dual_gtheory.py`, `scripts/phase4_7_final_lock.py`
4. **Generalizability & Decision Studies (REML G/D-study)**: `scripts/phase4_4d_gtheory.py`, `scripts/phase4_6_wcb_and_dual_gtheory.py`
5. **Publication figures**: `scripts/generate_am_figures.py`

## License

Code and ontology files are released under the MIT License (see `LICENSE`). All eICU-CRD data remain governed by the PhysioNet Credentialed Health Data License.
