# Early postoperative hypotension and AKI after cardiac surgery

Analysis code for the study *"Early postoperative hypotension and acute kidney injury after cardiac surgery: an international three-database cohort study"* (submitted to *Journal of Intensive Care*).

The study uses three PhysioNet databases: MIMIC-IV v3.1, eICU-CRD v2.0 and SICdb v1.0.8. **No data are included in this repository.** Access requires credentialed PhysioNet accounts and signed data use agreements:

- MIMIC-IV: https://physionet.org/content/mimiciv/3.1/
- eICU-CRD: https://physionet.org/content/eicu-crd/2.0/
- SICdb: https://physionet.org/content/sicdb/1.0.8/

## Setup

- MIMIC-IV (with the `mimiciv_derived` concepts from the MIT-LCP `mimic-code` repository) and eICU-CRD loaded into PostgreSQL.
- SICdb CSV files (`cases`, `d_references`, `data_ref`, `laboratory`, `medication`, `data_float_h`) in one folder.
- Python 3.14 and `pip install -r requirements.txt`.

Environment variables:

| Variable | Meaning | Default |
| --- | --- | --- |
| `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` | PostgreSQL connection | localhost, 5432, postgres, (empty) |
| `MIMIC_DB`, `EICU_DB` | database names | mimiciv31, eicu |
| `SICDB_DIR` | folder with the SICdb CSV files | `sicdb` |

## Running

Run the scripts from the `analysis/` folder in this order. Intermediate files are written to the working folder.

| Step | Script | Purpose |
| --- | --- | --- |
| 1 | `mimic_build.py`, `eicu_build.py` | Extract cardiac surgery cohorts and variables from MIMIC-IV and eICU-CRD |
| 2 | `sic_extract.py`, `sic_float.py`, `sic_minute.py` | Extract SICdb cohort, laboratory and medication data, hourly and minute-level MAP |
| 3 | `harmonize.py` | Harmonise definitions across databases (exposure, baseline creatinine, KDIGO AKI) |
| 4 | `final.py` | Cohort flow, primary, secondary, sensitivity and subgroup analyses, splines, Table 1 |
| 5 | `figures.py` | Figures 1-4 |
| 6 | `sic_minute_final.py`, `supp_tables.py` | SICdb minute-level analysis; supplementary definitions and missing-data tables |
| 7 | `tv_extract.py`, `msm.py`, `figure5.py` | Time-varying covariates, marginal structural models (IPTW), Figure 5 |
| 8 | `cr_density.py`, `revision_checks.py` | Creatinine measurement density, RRT, Hartung-Knapp, central venous pressure and other revision analyses |
| 9 | `gcomp.py`, `msm_weights.py`, `round5_checks.py`, `dag.py` | Absolute risks (g-computation with bootstrap), MSM truncation and effective sample size, pre-exposure model, eICU-CRD excluded patients, MIMIC-IV surgery timing, DAG (Figure S1) |
| 10 | `make_addfile1.py` | Additional file 1 (supplementary tables S1-S9, Figure S1) |

Main methods: KDIGO creatinine-defined AKI 24 h to 7 days after ICU admission in a 24-hour landmark cohort; multivariable logistic regression per database pooled by DerSimonian-Laird random-effects meta-analysis (with Hartung-Knapp-Sidik-Jonkman and one-stage sensitivity analyses); marginal structural models with stabilised inverse probability of treatment weights for time-varying confounding.

## Licence

MIT (see `LICENSE`).
