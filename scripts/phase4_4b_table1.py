"""
audit/phase4_4b_table1.py
Task 4B: Enrich TRACER 1 & TRACER 2 event tables with patient/ICU/lab covariates
and generate publication Table 1 (Teaching vs Non-Teaching with SMD).
Strictly aggregate outputs only (zero patientunitstayid printed).
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute("SET preserve_insertion_order=false")

# Load patient covariates from raw patient.csv.gz (includes unittype & hospitaldischargestatus)
con.execute("""
    CREATE TEMP TABLE pat_cov AS
    SELECT
        patientunitstayid,
        CASE
            WHEN age = '> 89' THEN 90.0
            ELSE TRY_CAST(age AS DOUBLE)
        END AS age_num,
        CASE
            WHEN gender = 'Female' THEN 1
            WHEN gender = 'Male' THEN 0
            ELSE NULL
        END AS female,
        unittype,
        CASE
            WHEN unittype = 'MICU' THEN 'MICU'
            WHEN unittype = 'Med-Surg ICU' THEN 'Med-Surg'
            WHEN unittype IN ('CCU-CTICU', 'CSICU', 'CTICU', 'Cardiac ICU') THEN 'CCU-CTICU'
            WHEN unittype IN ('SICU', 'Neuro ICU') THEN 'SICU-Neuro'
            ELSE 'Other'
        END AS unittype_grp,
        CASE
            WHEN hospitaldischargestatus = 'Expired' THEN 1
            WHEN hospitaldischargestatus = 'Alive' THEN 0
            ELSE NULL
        END AS hosp_mort_pat
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/patient.csv.gz', header=true)
""")

# Apache mortality & score (prefer IVa, fallback IV)
con.execute("""
    CREATE TEMP TABLE ap_cov AS
    SELECT
        patientunitstayid,
        COALESCE(
            MAX(CASE WHEN apacheversion = 'IVa' AND apachescore >= 0 THEN apachescore END),
            MAX(CASE WHEN apachescore >= 0 THEN apachescore END)
        ) AS apache_best,
        MAX(CASE WHEN LOWER(actualhospitalmortality) = 'expired' THEN 1
                 WHEN LOWER(actualhospitalmortality) = 'alive' THEN 0 END) AS hosp_mort_ap
    FROM 'E:/eicu_parquet/apachepatientresult.parquet'
    GROUP BY 1
""")

def enrich_tracer(in_parquet: str, out_parquet: str, is_t1: bool):
    con.execute(f"CREATE OR REPLACE TEMP TABLE ev AS SELECT * FROM '{in_parquet}'")
    con.execute("CREATE OR REPLACE TEMP TABLE ev_pids AS SELECT DISTINCT patientunitstayid FROM ev")

    # Baseline creatinine (nearest within [-1440, +60] min of trigger_offset)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE cr_labs AS
        SELECT l.patientunitstayid, l.labresultoffset, l.labresult
        FROM 'E:/eicu_parquet/lab.parquet' l
        SEMI JOIN ev_pids p ON l.patientunitstayid = p.patientunitstayid
        WHERE LOWER(l.labname) = 'creatinine'
          AND l.labresult BETWEEN 0.1 AND 30.0
          AND l.labresultoffset IS NOT NULL
    """)

    if is_t1:
        # Also compute 24h severe/persistent hyperK (K >= 6.5 in (240, 1440] and in (60, 1440])
        con.execute("""
            CREATE OR REPLACE TEMP TABLE k_labs AS
            SELECT l.patientunitstayid, l.labresultoffset, l.labresult
            FROM 'E:/eicu_parquet/lab.parquet' l
            SEMI JOIN ev_pids p ON l.patientunitstayid = p.patientunitstayid
            WHERE LOWER(l.labname) LIKE '%potassium%'
              AND l.labresult BETWEEN 1.5 AND 12.0
              AND l.labresultoffset IS NOT NULL
        """)
        extra_cte = """,
        k24 AS (
            SELECT
                e.event_id,
                MAX(CASE WHEN k.labresultoffset > e.trigger_offset + 60 AND k.labresultoffset <= e.trigger_offset + 1440 AND k.labresult >= 6.5 THEN 1 ELSE 0 END) AS severe_k_60_24h,
                MAX(CASE WHEN k.labresultoffset > e.trigger_offset + 240 AND k.labresultoffset <= e.trigger_offset + 1440 AND k.labresult >= 6.5 THEN 1 ELSE 0 END) AS severe_k_4_24h
            FROM ev e
            LEFT JOIN k_labs k
              ON e.patientunitstayid = k.patientunitstayid
             AND k.labresultoffset > e.trigger_offset + 60
             AND k.labresultoffset <= e.trigger_offset + 1440
            GROUP BY e.event_id
        )"""
        extra_cols = ", COALESCE(k24.severe_k_60_24h, 0) AS severe_k_60_24h, COALESCE(k24.severe_k_4_24h, 0) AS severe_k_4_24h"
        extra_join = "LEFT JOIN k24 ON e.event_id = k24.event_id"
    else:
        extra_cte = ""
        extra_cols = ""
        extra_join = ""

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE enriched AS
        WITH cr_agg AS (
            SELECT
                e.event_id,
                ARG_MIN(c.labresult, ABS(c.labresultoffset - e.trigger_offset)) AS baseline_cr
            FROM ev e
            LEFT JOIN cr_labs c
              ON e.patientunitstayid = c.patientunitstayid
             AND c.labresultoffset BETWEEN e.trigger_offset - 1440 AND e.trigger_offset + 60
            GROUP BY e.event_id
        ){extra_cte}
        SELECT
            e.*,
            p.age_num,
            p.female,
            p.unittype_grp,
            ap.apache_best,
            COALESCE(ap.hosp_mort_ap, p.hosp_mort_pat) AS hosp_mortality,
            GREATEST(0.0, e.trigger_offset / 1440.0) AS icu_day,
            cr.baseline_cr
            {extra_cols}
        FROM ev e
        LEFT JOIN pat_cov p ON e.patientunitstayid = p.patientunitstayid
        LEFT JOIN ap_cov ap ON e.patientunitstayid = ap.patientunitstayid
        LEFT JOIN cr_agg cr ON e.event_id = cr.event_id
        {extra_join}
    """)
    con.execute(f"COPY enriched TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return con.execute("SELECT * FROM enriched").df()


def smd_cont(a: pd.Series, b: pd.Series) -> float:
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    denom = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((a.mean() - b.mean()) / denom) if denom > 0 else 0.0


def smd_bin(a: pd.Series, b: pd.Series) -> float:
    a, b = a.dropna(), b.dropna()
    if len(a) == 0 or len(b) == 0:
        return np.nan
    pa, pb = a.mean(), b.mean()
    denom = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2.0)
    return float((pa - pb) / denom) if denom > 0 else 0.0


def fmt_cont(s: pd.Series) -> str:
    s = s.dropna()
    if len(s) == 0:
        return "NA"
    return f"{s.mean():.1f} ± {s.std(ddof=1):.1f} | {s.median():.1f} [{s.quantile(0.25):.1f}, {s.quantile(0.75):.1f}]"


def fmt_bin(s: pd.Series) -> str:
    s = s.dropna()
    n = int(s.sum())
    pct = s.mean() * 100.0 if len(s) else 0.0
    n_str = "<11" if 0 < n < 11 else f"{n:,}"
    return f"{n_str} ({pct:.1f}%)"


def build_table1(df: pd.DataFrame, is_t1: bool) -> pd.DataFrame:
    t = df[df["teaching"] == True]
    nt = df[df["teaching"] == False]
    rows = []

    def add_row(var, t_val, nt_val, smd_val, miss_pct=None):
        rows.append({
            "Variable": var,
            f"Teaching (n={len(t):,})": t_val,
            f"Non-Teaching (n={len(nt):,})": nt_val,
            "SMD": f"{smd_val:+.3f}" if pd.notna(smd_val) else "—",
            "Missing (%)": f"{miss_pct:.1f}%" if miss_pct is not None else "0.0%",
        })

    # Continuous covariates
    cont_specs = [
        ("Age, years (Mean±SD | Med [IQR])", "age_num"),
        ("APACHE IV Score (Mean±SD | Med [IQR])", "apache_best"),
        ("ICU Day at Trigger (Mean±SD | Med [IQR])", "icu_day"),
        ("Baseline Creatinine, mg/dL (Mean±SD | Med [IQR])", "baseline_cr"),
    ]
    if is_t1:
        cont_specs.append(("Initial Potassium, mEq/L (Mean±SD | Med [IQR])", "k_val"))
    else:
        cont_specs.append(("Initial Glucose, mg/dL (Mean±SD | Med [IQR])", "bg_val"))
        cont_specs.append(("Pre-Trigger Insulin Rate (Mean±SD | Med [IQR])", "pre_rate"))

    for label, col in cont_specs:
        add_row(label, fmt_cont(t[col]), fmt_cont(nt[col]), smd_cont(t[col], nt[col]), df[col].isna().mean() * 100.0)

    # Binary covariates
    add_row("Female sex, n (%)", fmt_bin(t["female"]), fmt_bin(nt["female"]), smd_bin(t["female"], nt["female"]), df["female"].isna().mean() * 100.0)
    add_row("APACHE IV Missing, n (%)", fmt_bin(t["apache_best"].isna().astype(int)), fmt_bin(nt["apache_best"].isna().astype(int)), smd_bin(t["apache_best"].isna().astype(int), nt["apache_best"].isna().astype(int)), 0.0)
    add_row("Hospital Mortality, n (%)", fmt_bin(t["hosp_mortality"]), fmt_bin(nt["hosp_mortality"]), smd_bin(t["hosp_mortality"], nt["hosp_mortality"]), df["hosp_mortality"].isna().mean() * 100.0)

    # ICU unit type categories
    for ut in ["MICU", "Med-Surg", "CCU-CTICU", "SICU-Neuro", "Other"]:
        ts = (t["unittype_grp"] == ut).astype(int)
        nts = (nt["unittype_grp"] == ut).astype(int)
        add_row(f"ICU Unit: {ut}, n (%)", fmt_bin(ts), fmt_bin(nts), smd_bin(ts, nts), 0.0)

    # Shift distribution
    for sh in ["Day", "Handoff", "Deep_Night"]:
        ts = (t["shift"] == sh).astype(int)
        nts = (nt["shift"] == sh).astype(int)
        add_row(f"Shift: {sh}, n (%)", fmt_bin(ts), fmt_bin(nts), smd_bin(ts, nts), 0.0)

    return pd.DataFrame(rows)


df1 = enrich_tracer("E:/eicu_parquet/tracer1_hyperk_events.parquet", "E:/eicu_parquet/tracer1_analytic_enriched.parquet", is_t1=True)
df2 = enrich_tracer("E:/eicu_parquet/tracer2_hypogly_events.parquet", "E:/eicu_parquet/tracer2_analytic_enriched.parquet", is_t1=False)

t1_tbl = build_table1(df1, is_t1=True)
t2_tbl = build_table1(df2, is_t1=False)
t1_tbl.to_csv(OUT_DIR / "4b_table1_tracer1.csv", index=False)
t2_tbl.to_csv(OUT_DIR / "4b_table1_tracer2.csv", index=False)

print("=== TABLE 1: COHORT 1 (TRACER 1 HYPERKALEMIA) ===")
print(t1_tbl.to_string(index=False))
print("\n=== TABLE 1: COHORT 2 (TRACER 2 HYPOGLYCEMIA) ===")
print(t2_tbl.to_string(index=False))
