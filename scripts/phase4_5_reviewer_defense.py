"""
audit/phase4_5_reviewer_defense.py
Phase 4.5 Reviewer Defense Analyses for Academic Medicine:
  1. 4-hour Landmark Analysis for Kane Extrapolation (eliminating immortal time bias)
  2. Pre_Rounds (03-06) Mechanism Deep-Dive: 4h/6h/8h catch-up, severity stratification, TAT DiD
  3. Sensitivity Analysis S6: labresultrevisedoffset as trigger zero-point
  4. G-Theory Dual Object of Measurement comparison (aligned with AMEE Guide No. 68)
Strictly aggregate outputs only (PhysioNet DUA compliant; zero patientunitstayid printed).
"""
import json
import warnings
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute("SET preserve_insertion_order=false")

# Load v2 medication & infusion dictionaries for S6
with open(str(Path(__file__).resolve().parents[1] / "ontology" / "alignment_medication_v2_patched.jsonl"), encoding="utf-8") as f:
    med_rows = [json.loads(l) for l in f if l.strip()]
with open(str(Path(__file__).resolve().parents[1] / "ontology" / "alignment_infusion_full.jsonl"), encoding="utf-8") as f:
    inf_rows = [json.loads(l) for l in f if l.strip()]

con.execute("CREATE TEMP TABLE med_dict (drugname VARCHAR, dosage VARCHAR, routeadmin VARCHAR, concept_code VARCHAR, is_iv BOOLEAN)")
con.executemany("INSERT INTO med_dict VALUES (?, ?, ?, ?, ?)", [
    (r["drugname_raw"], r["dosage_raw"] or "", r["route_raw"] or "", r["concept_code"], r["is_iv"]) for r in med_rows
])
con.execute("CREATE TEMP TABLE inf_dict (drugname VARCHAR, concept_code VARCHAR, is_iv BOOLEAN)")
con.executemany("INSERT INTO inf_dict VALUES (?, ?, ?)", [
    (r["drugname_raw"], r["concept_code"], r["is_iv"]) for r in inf_rows
])

# Load enriched TRACER 1 events
con.execute("CREATE TEMP TABLE t1 AS SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'")
con.execute("CREATE TEMP TABLE t1_pids AS SELECT DISTINCT patientunitstayid FROM t1")

# Join discharge offsets & unitadmittime24 from raw patient.csv.gz
con.execute("""
    CREATE TEMP TABLE pat_disch AS
    SELECT
        p.patientunitstayid,
        p.unitdischargeoffset,
        p.hospitaldischargeoffset,
        p.unitdischargestatus,
        EXTRACT(HOUR FROM CAST(p.unitadmittime24 AS TIME))*60 + EXTRACT(MINUTE FROM CAST(p.unitadmittime24 AS TIME)) AS admit_min
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/patient.csv.gz', header=true) p
    SEMI JOIN t1_pids tp ON p.patientunitstayid = tp.patientunitstayid
""")

# Pull labresultrevisedoffset + labname for TRACER 1 trigger events from raw lab.csv.gz
con.execute("""
    CREATE TEMP TABLE raw_k_rev AS
    SELECT
        l.patientunitstayid,
        l.labresultoffset,
        l.labresult,
        MIN(l.labresultrevisedoffset) AS labresultrevisedoffset,
        MIN(l.labname) AS trig_labname
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/lab.csv.gz', header=true) l
    SEMI JOIN t1_pids tp ON l.patientunitstayid = tp.patientunitstayid
    WHERE LOWER(l.labname) LIKE '%potassium%'
      AND l.labresult BETWEEN 1.5 AND 12.0
      AND l.labresult >= 6.0
    GROUP BY 1, 2, 3
""")

# Pre-filter K+ labs and hyperK treatments for t1_pids
con.execute("""
    CREATE TEMP TABLE t1_k_labs AS
    SELECT l.patientunitstayid, l.labresultoffset, l.labresult
    FROM 'E:/eicu_parquet/lab.parquet' l
    SEMI JOIN t1_pids tp ON l.patientunitstayid = tp.patientunitstayid
    WHERE LOWER(l.labname) LIKE '%potassium%'
      AND l.labresult BETWEEN 1.5 AND 12.0
      AND l.labresultoffset IS NOT NULL
""")

con.execute("""
    CREATE TEMP TABLE t1_tx AS
    SELECT m.patientunitstayid, m.drugstartoffset AS tx_offset
    FROM 'E:/eicu_parquet/medication.parquet' m
    SEMI JOIN t1_pids tp ON m.patientunitstayid = tp.patientunitstayid
    JOIN med_dict d
      ON COALESCE(m.drugname, '') = d.drugname
     AND COALESCE(m.dosage, '') = d.dosage
     AND COALESCE(m.routeadmin, '') = d.routeadmin
    WHERE COALESCE(m.drugordercancelled, FALSE) = FALSE
      AND m.drugstartoffset IS NOT NULL
      AND (
          (d.concept_code IN ('CALCIUM_GLUCONATE', 'CALCIUM_CHLORIDE') AND d.is_iv = TRUE)
          OR (d.concept_code IN ('INSULIN_REGULAR', 'INSULIN_OTHER') AND d.is_iv = TRUE)
          OR d.concept_code = 'ALBUTEROL'
      )
    UNION ALL
    SELECT i.patientunitstayid, i.infusionoffset AS tx_offset
    FROM 'E:/eicu_parquet/infusiondrug.parquet' i
    SEMI JOIN t1_pids tp ON i.patientunitstayid = tp.patientunitstayid
    JOIN inf_dict d ON COALESCE(i.drugname, '') = d.drugname
    WHERE i.infusionoffset IS NOT NULL
      AND (TRY_CAST(i.drugrate AS DOUBLE) IS NULL OR TRY_CAST(i.drugrate AS DOUBLE) > 0)
      AND (
          (d.concept_code IN ('CALCIUM_GLUCONATE', 'CALCIUM_CHLORIDE') AND d.is_iv = TRUE)
          OR (d.concept_code IN ('INSULIN_REGULAR', 'INSULIN_OTHER') AND d.is_iv = TRUE)
      )
""")

# Assemble full working dataframe (in memory only, never print IDs)
df = con.execute("""
    WITH base AS (
        SELECT
            t.*,
            pd.unitdischargeoffset,
            pd.hospitaldischargeoffset,
            pd.unitdischargestatus,
            pd.admit_min,
            rk.labresultrevisedoffset,
            rk.trig_labname,
            rk.labresultrevisedoffset - t.trigger_offset AS tat_min,
            GREATEST(COALESCE(rk.labresultrevisedoffset, t.trigger_offset), t.trigger_offset) AS rev_offset_trunc
        FROM t1 t
        LEFT JOIN pat_disch pd ON t.patientunitstayid = pd.patientunitstayid
        LEFT JOIN raw_k_rev rk
          ON t.patientunitstayid = rk.patientunitstayid
         AND t.trigger_offset = rk.labresultoffset
         AND ABS(t.k_val - rk.labresult) < 1e-6
    ),
    catchup AS (
        SELECT
            b.event_id,
            MAX(CASE WHEN k.labresultoffset > b.trigger_offset AND k.labresultoffset <= b.trigger_offset + 360 THEN 1 ELSE 0 END) AS recheck_k_6h,
            MAX(CASE WHEN k.labresultoffset > b.trigger_offset AND k.labresultoffset <= b.trigger_offset + 480 THEN 1 ELSE 0 END) AS recheck_k_8h,
            MAX(CASE WHEN k.labresultoffset > b.rev_offset_trunc AND k.labresultoffset <= b.rev_offset_trunc + 240 THEN 1 ELSE 0 END) AS recheck_k_4h_rev
        FROM base b
        LEFT JOIN t1_k_labs k
          ON b.patientunitstayid = k.patientunitstayid
         AND k.labresultoffset > b.trigger_offset
         AND k.labresultoffset <= GREATEST(b.trigger_offset + 480, b.rev_offset_trunc + 240)
        GROUP BY b.event_id
    ),
    tx_rev AS (
        SELECT
            b.event_id,
            MAX(CASE WHEN tx.tx_offset BETWEEN b.rev_offset_trunc AND b.rev_offset_trunc + 60 THEN 1 ELSE 0 END) AS tx_within_60m_rev,
            MAX(CASE WHEN tx.tx_offset BETWEEN b.rev_offset_trunc AND b.rev_offset_trunc + 120 THEN 1 ELSE 0 END) AS tx_within_120m_rev
        FROM base b
        LEFT JOIN t1_tx tx
          ON b.patientunitstayid = tx.patientunitstayid
         AND tx.tx_offset BETWEEN b.rev_offset_trunc AND b.rev_offset_trunc + 120
        GROUP BY b.event_id
    )
    SELECT
        b.*,
        CAST((((b.admit_min + b.rev_offset_trunc - b.utc_offset_int * 60) % 1440) + 1440) % 1440 / 60 AS INTEGER) AS local_hr_rev,
        COALESCE(c.recheck_k_6h, 0) AS recheck_k_6h,
        COALESCE(c.recheck_k_8h, 0) AS recheck_k_8h,
        COALESCE(c.recheck_k_4h_rev, 0) AS recheck_k_4h_rev,
        COALESCE(tr.tx_within_60m_rev, 0) AS tx_within_60m_rev,
        COALESCE(tr.tx_within_120m_rev, 0) AS tx_within_120m_rev
    FROM base b
    LEFT JOIN catchup c ON b.event_id = c.event_id
    LEFT JOIN tx_rev tr ON b.event_id = tr.event_id
""").df()

# Standardize covariates (exact match to 4C)
df["t_flag"] = df["teaching"].astype(int)
df["shift_ho"] = (df["shift"] == "Handoff").astype(int)
df["shift_dn"] = (df["shift"] == "Deep_Night").astype(int)
df["t_x_ho"] = df["t_flag"] * df["shift_ho"]
df["t_x_dn"] = df["t_flag"] * df["shift_dn"]

df["shift_en"] = df["local_hr"].isin([23, 0, 1, 2]).astype(int)
df["shift_pr"] = df["local_hr"].isin([3, 4, 5, 6]).astype(int)
df["t_x_en"] = df["t_flag"] * df["shift_en"]
df["t_x_pr"] = df["t_flag"] * df["shift_pr"]

# Revised-offset shift indicators
df["shift_rev"] = np.where(df["local_hr_rev"].between(7, 18), "Day",
                  np.where(df["local_hr_rev"].between(19, 22), "Handoff", "Deep_Night"))
df["shift_ho_rev"] = (df["shift_rev"] == "Handoff").astype(int)
df["shift_dn_rev"] = (df["shift_rev"] == "Deep_Night").astype(int)
df["t_x_ho_rev"] = df["t_flag"] * df["shift_ho_rev"]
df["t_x_dn_rev"] = df["t_flag"] * df["shift_dn_rev"]

df["shift_en_rev"] = df["local_hr_rev"].isin([23, 0, 1, 2]).astype(int)
df["shift_pr_rev"] = df["local_hr_rev"].isin([3, 4, 5, 6]).astype(int)
df["t_x_en_rev"] = df["t_flag"] * df["shift_en_rev"]
df["t_x_pr_rev"] = df["t_flag"] * df["shift_pr_rev"]

df["age_imp"] = df["age_num"].fillna(df["age_num"].median())
df["female_imp"] = df["female"].fillna(0.0)
df["ap_miss"] = df["apache_best"].isna().astype(int)
df["ap_imp"] = df["apache_best"].fillna(df["apache_best"].median())
df["cr_miss"] = df["baseline_cr"].isna().astype(int)
df["cr_imp"] = df["baseline_cr"].fillna(df["baseline_cr"].median())
df["log_icu_day"] = np.log1p(df["icu_day"].clip(lower=0))
for ut in ["MICU", "CCU-CTICU", "SICU-Neuro"]:
    df[f"ut_{ut.replace('-', '_')}"] = (df["unittype_grp"] == ut).astype(int)

COV_T1 = ["age_imp", "female_imp", "ap_imp", "ap_miss", "cr_imp", "cr_miss", "log_icu_day", "ut_MICU", "ut_CCU_CTICU", "ut_SICU_Neuro", "k_val"]


def fit_fe_lpm(sub: pd.DataFrame, outcome: str, main_terms: list, covs: list):
    cols = main_terms + covs
    hosp_dum = pd.get_dummies(sub["hospitalid"], prefix="h", drop_first=True, dtype=float)
    X = pd.concat([sm.add_constant(sub[cols].astype(float)), hosp_dum], axis=1)
    y = sub[outcome].astype(float)
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub["hospitalid"]})


# ==========================================================
# DEFENSE 1: 4-hour Landmark Analysis for Kane Extrapolation
# ==========================================================
print("=== DEFENSE 1: 4-HOUR LANDMARK ANALYSIS (IMMORTAL TIME BIAS ELIMINATION) ===")
n_all = len(df)
in_landmark = df["unitdischargeoffset"] > (df["trigger_offset"] + 240)
excl_df = df[~in_landmark]
n_excl = len(excl_df)
n_excl_died = int((excl_df["unitdischargestatus"] == "Expired").sum())
n_excl_alive = int((excl_df["unitdischargestatus"] == "Alive").sum())
n_excl_other = n_excl - n_excl_died - n_excl_alive
print(f"Total TRACER 1 events={n_all:,} | Excluded (unitdischargeoffset <= trigger+240): {n_excl:,} ({n_excl*100/n_all:.2f}%) [ICU Died={n_excl_died:,}, ICU Alive={n_excl_alive:,}, Missing/Other={n_excl_other}] | Landmark cohort={in_landmark.sum():,}")

lm = df[in_landmark].copy()
lm["no_recheck_4h"] = 1 - lm["recheck_k_4h"]

lm_rows = []
for model_lbl, extra_tx in [("Landmark Model (exact 4C covariates)", []), ("Landmark + Tx_within_120m sensitivity", ["tx_within_120m"])]:
    covs = ["no_recheck_4h", "shift_ho", "shift_dn", "ap_imp", "ap_miss", "k_val", "age_imp", "female_imp", "cr_imp", "cr_miss", "log_icu_day"] + extra_tx
    for out_col, out_lbl in [
        ("severe_k_4_24h", "Persistent/Severe HyperK (K>=6.5 in 4-24h)"),
        ("hosp_mortality", "In-Hospital Mortality"),
    ]:
        sub = lm.dropna(subset=[out_col]).copy()
        sub[out_col] = sub[out_col].astype(int)
        h_var = sub.groupby("hospitalid")[out_col].nunique()
        valid_h = set(h_var[h_var > 1].index)
        sub_fe = sub[sub["hospitalid"].isin(valid_h)].copy()
        hosp_dum = pd.get_dummies(sub_fe["hospitalid"], prefix="h", drop_first=True, dtype=float)
        X_fe = pd.concat([sm.add_constant(sub_fe[covs].astype(float)), hosp_dum], axis=1)
        res = sm.GLM(sub_fe[out_col], X_fe, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": sub_fe["hospitalid"]}
        )
        b = res.params["no_recheck_4h"]
        lo, hi = res.conf_int().loc["no_recheck_4h", 0], res.conf_int().loc["no_recheck_4h", 1]
        p = res.pvalues["no_recheck_4h"]
        r1 = sub[sub["no_recheck_4h"] == 1][out_col].mean() * 100
        r0 = sub[sub["no_recheck_4h"] == 0][out_col].mean() * 100
        lm_rows.append({
            "model": model_lbl, "outcome": out_lbl,
            "n_analyzed": len(sub_fe), "n_hosp": sub_fe["hospitalid"].nunique(),
            "rate_no_recheck_pct": round(r1, 2), "rate_rechecked_pct": round(r0, 2),
            "aOR": round(np.exp(b), 3), "ci95": f"[{np.exp(lo):.3f}, {np.exp(hi):.3f}]", "p_val": round(p, 4),
        })

df_lm = pd.DataFrame(lm_rows)
df_lm.to_csv(OUT_DIR / "4_5_landmark_extrapolation.csv", index=False)
print(df_lm.to_string(index=False))

# ==========================================================
# DEFENSE 2.1: Pre_Rounds Catch-up Trajectory (4h, 6h, 8h)
# ==========================================================
print("\n=== DEFENSE 2.1: PRE_ROUNDS (03-06) CATCH-UP TRAJECTORY (4h / 6h / 8h) ===")
df["shift4"] = np.where(df["local_hr"].between(7, 18), "Day (07-18)",
               np.where(df["local_hr"].between(19, 22), "Handoff (19-22)",
               np.where(df["local_hr"].isin([23, 0, 1, 2]), "Early_Night (23-02)", "Pre_Rounds (03-06)")))

catchup_rows = []
for out_col, win_lbl in [("recheck_k_4h", "4h"), ("recheck_k_6h", "6h"), ("recheck_k_8h", "8h")]:
    m = fit_fe_lpm(df, out_col, ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"], COV_T1)
    # Crude rates for Day & Pre_Rounds
    t_day = df[(df["teaching"] == True) & (df["shift4"] == "Day (07-18)")][out_col].mean() * 100
    nt_day = df[(df["teaching"] == False) & (df["shift4"] == "Day (07-18)")][out_col].mean() * 100
    t_pr = df[(df["teaching"] == True) & (df["shift4"] == "Pre_Rounds (03-06)")][out_col].mean() * 100
    nt_pr = df[(df["teaching"] == False) & (df["shift4"] == "Pre_Rounds (03-06)")][out_col].mean() * 100
    t_en = df[(df["teaching"] == True) & (df["shift4"] == "Early_Night (23-02)")][out_col].mean() * 100
    nt_en = df[(df["teaching"] == False) & (df["shift4"] == "Early_Night (23-02)")][out_col].mean() * 100

    for term, clbl, t_r, nt_r in [
        ("t_x_pr", "Pre_Rounds (03-06) vs Day", t_pr, nt_pr),
        ("t_x_en", "Early_Night (23-02) vs Day", t_en, nt_en),
        ("t_x_ho", "Handoff (19-22) vs Day",
         df[(df["teaching"] == True) & (df["shift4"] == "Handoff (19-22)")][out_col].mean() * 100,
         df[(df["teaching"] == False) & (df["shift4"] == "Handoff (19-22)")][out_col].mean() * 100),
    ]:
        b = m.params[term] * 100
        lo, hi = m.conf_int().loc[term, 0] * 100, m.conf_int().loc[term, 1] * 100
        p = m.pvalues[term]
        catchup_rows.append({
            "window": win_lbl, "contrast": clbl,
            "T_Day_pct": round(t_day, 2), "NT_Day_pct": round(nt_day, 2),
            "T_Shift_pct": round(t_r, 2), "NT_Shift_pct": round(nt_r, 2),
            "adj_did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
        })

df_cu = pd.DataFrame(catchup_rows)
df_cu.to_csv(OUT_DIR / "4_5_prerounds_catchup.csv", index=False)
print(df_cu.to_string(index=False))

# ==========================================================
# DEFENSE 2.2: Severity Stratification (Moderate 6.0-6.4 vs Severe >=6.5) in 4-shift Model
# ==========================================================
print("\n=== DEFENSE 2.2: SEVERITY STRATIFICATION (4-SHIFT HOSPITAL-FE LPM) ===")
sev_rows = []
for slbl, cond in [("Moderate K (6.0-6.4)", df["k_val"] < 6.5), ("Severe K (>=6.5)", df["k_val"] >= 6.5)]:
    sub = df[cond].copy()
    for out_col in ["recheck_k_4h", "recheck_k_8h"]:
        m = fit_fe_lpm(sub, out_col, ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"], COV_T1)
        for term, clbl in [("t_x_ho", "Handoff vs Day"), ("t_x_en", "Early_Night vs Day"), ("t_x_pr", "Pre_Rounds vs Day")]:
            b = m.params[term] * 100
            lo, hi = m.conf_int().loc[term, 0] * 100, m.conf_int().loc[term, 1] * 100
            p = m.pvalues[term]
            sev_rows.append({
                "severity": slbl, "outcome": out_col, "contrast": clbl,
                "n_events": len(sub), "n_hosp": sub["hospitalid"].nunique(),
                "adj_did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
            })

df_sev = pd.DataFrame(sev_rows)
df_sev.to_csv(OUT_DIR / "4_5_severity_fourshift.csv", index=False)
print(df_sev.to_string(index=False))

# ==========================================================
# DEFENSE 2.3: TAT Distribution & Hospital-FE DiD on TAT
# ==========================================================
print("\n=== DEFENSE 2.3: LAB TURNAROUND TIME (TAT) BIAS DIAGNOSTIC ===")
tat_neg = df[df["tat_min"] < 0]
tat_zero = df[df["tat_min"] == 0]
tat_pos = df[df["tat_min"] > 0]
print(f"TAT breakdown (n={len(df):,}): neg={len(tat_neg)} ({len(tat_neg)*100/len(df):.2f}%), zero={len(tat_zero)} ({len(tat_zero)*100/len(df):.2f}%), pos={len(tat_pos)} ({len(tat_pos)*100/len(df):.2f}%)")
print("TAT < 0 median (IQR):", round(tat_neg["tat_min"].median(), 1), f"({tat_neg['tat_min'].quantile(0.25):.1f} to {tat_neg['tat_min'].quantile(0.75):.1f}), n_hospitals={tat_neg['hospitalid'].nunique()}")
print("TAT == 0 n_hospitals:", tat_zero["hospitalid"].nunique(), "| by teaching:", tat_zero.groupby("teaching").size().to_dict())
print("TAT < 0 by teaching:", tat_neg.groupby("teaching").size().to_dict())

# Descriptive TAT by Teaching x 4-shift (winsorized [0, 360] and positive-only)
df["tat_trunc"] = df["tat_min"].clip(lower=0, upper=360)
tat_desc = df.groupby(["teaching", "shift4"]).agg(
    n=("tat_min", "size"),
    med_raw=("tat_min", "median"),
    q25_raw=("tat_min", lambda s: s.quantile(0.25)),
    q75_raw=("tat_min", lambda s: s.quantile(0.75)),
    mean_trunc=("tat_trunc", "mean"),
).reset_index()
print(tat_desc.to_string(index=False))

tat_did_rows = []
for t_lbl, sub_t, ycol in [
    ("TAT truncated [0, 360] min (all events)", df, "tat_trunc"),
    ("TAT positive only (0 < TAT <= 360 min)", df[(df["tat_min"] > 0) & (df["tat_min"] <= 360)], "tat_min"),
]:
    m = fit_fe_lpm(sub_t, ycol, ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"], COV_T1)
    for term, clbl in [("t_x_ho", "Handoff vs Day"), ("t_x_en", "Early_Night vs Day"), ("t_x_pr", "Pre_Rounds vs Day")]:
        b = m.params[term]
        lo, hi = m.conf_int().loc[term, 0], m.conf_int().loc[term, 1]
        p = m.pvalues[term]
        tat_did_rows.append({
            "tat_spec": t_lbl, "contrast": clbl, "n_events": len(sub_t),
            "did_min": round(b, 2), "ci95_min": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
        })
df_tat_did = pd.DataFrame(tat_did_rows)
df_tat_did.to_csv(OUT_DIR / "4_5_tat_did.csv", index=False)
print(df_tat_did.to_string(index=False))

# ==========================================================
# DEFENSE 3: Sensitivity Analysis S6 (labresultrevisedoffset zero-point)
# ==========================================================
print("\n=== DEFENSE 3: SENSITIVITY S6 (labresultrevisedoffset AS TRIGGER ZERO-POINT) ===")
s6_rows = []
for s6_lbl, sub_s6 in [
    ("S6a_TruncNegTAT (n=7,156)", df),
    ("S6b_ExclNegTAT (n=6,817)", df[df["tat_min"] >= 0]),
]:
    for out_col in ["tx_within_60m_rev", "tx_within_120m_rev", "recheck_k_4h_rev"]:
        # 3-shift model
        m3 = fit_fe_lpm(sub_s6, out_col, ["shift_ho_rev", "shift_dn_rev", "t_x_ho_rev", "t_x_dn_rev"], COV_T1)
        for term, clbl in [("t_x_dn_rev", "3-Shift: Deep_Night vs Day"), ("t_x_ho_rev", "3-Shift: Handoff vs Day")]:
            b = m3.params[term] * 100
            lo, hi = m3.conf_int().loc[term, 0] * 100, m3.conf_int().loc[term, 1] * 100
            p = m3.pvalues[term]
            s6_rows.append({
                "spec": s6_lbl, "outcome": out_col, "contrast": clbl, "n_events": len(sub_s6),
                "adj_did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
            })
        # 4-shift model
        m4 = fit_fe_lpm(sub_s6, out_col, ["shift_ho_rev", "shift_en_rev", "shift_pr_rev", "t_x_ho_rev", "t_x_en_rev", "t_x_pr_rev"], COV_T1)
        for term, clbl in [("t_x_en_rev", "4-Shift: Early_Night vs Day"), ("t_x_pr_rev", "4-Shift: Pre_Rounds vs Day")]:
            b = m4.params[term] * 100
            lo, hi = m4.conf_int().loc[term, 0] * 100, m4.conf_int().loc[term, 1] * 100
            p = m4.pvalues[term]
            s6_rows.append({
                "spec": s6_lbl, "outcome": out_col, "contrast": clbl, "n_events": len(sub_s6),
                "adj_did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
            })

df_s6 = pd.DataFrame(s6_rows)
df_s6.to_csv(OUT_DIR / "4_5_s6_revised_offset_did.csv", index=False)
print(df_s6[df_s6["spec"] == "S6a_TruncNegTAT (n=7,156)"].to_string(index=False))
print("\n(S6b ExclNegTAT key rows):")
print(df_s6[(df_s6["spec"] == "S6b_ExclNegTAT (n=6,817)") & (df_s6["contrast"].str.contains("Deep_Night|Pre_Rounds"))].to_string(index=False))

# ==========================================================
# DEFENSE 4: G-Theory Dual Object of Measurement (AMEE Guide No. 68)
# ==========================================================
print("\n=== DEFENSE 4: G-THEORY DUAL OBJECT OF MEASUREMENT (AMEE GUIDE NO. 68) ===")
g4d = pd.read_csv(OUT_DIR / "4d_gstudy_variance_components.csv")
NC_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500]


def solve_nc(u_var, err_const, err_per_nc, thr):
    if u_var <= 1e-12:
        return None
    # u_var / (u_var + err_const + err_per_nc / nc) >= thr
    denom = u_var * (1.0 / thr - 1.0) - err_const
    if denom <= 0:
        return None
    return int(np.ceil(err_per_nc / denom))


dual_summary = []
dual_curve = []

for _, r in g4d.iterrows():
    vh, vs, vhs, ve = float(r["var_h"]), float(r["var_s"]), float(r["var_hs"]), float(r["var_e"])
    objs = [
        # Object A: Hospital-in-Fixed-Shift cell (U = vh + vhs), ns = 1 shift
        ("ObjA_HospShiftCell (U=vh+vhs, ns=1)", vh + vhs, 0.0, vs, ve, 1),
        # Object B: Hospital Overall across ns=3 shifts (U = vh), crossed c:(h x s)
        ("ObjB_HospOverall_3Shifts (U=vh, ns=3)", vh, vhs / 3.0, (vs + vhs) / 3.0, ve / 3.0, 3),
        # Object C: Hospital Overall from ns=1 shift (U = vh)
        ("ObjC_HospOverall_1Shift (U=vh, ns=1)", vh, vhs, vs + vhs, ve, 1),
    ]
    for obj_name, u_var, rel_const, abs_const, e_scale, ns in objs:
        g_asymp = u_var / (u_var + rel_const) if (u_var + rel_const) > 0 else 0.0
        phi_asymp = u_var / (u_var + abs_const) if (u_var + abs_const) > 0 else 0.0
        nc_g70 = solve_nc(u_var, rel_const, e_scale, 0.70)
        nc_g80 = solve_nc(u_var, rel_const, e_scale, 0.80)
        nc_p70 = solve_nc(u_var, abs_const, e_scale, 0.70)
        nc_p80 = solve_nc(u_var, abs_const, e_scale, 0.80)

        g50 = u_var / (u_var + rel_const + e_scale / 50.0) if u_var > 0 else 0.0
        p50 = u_var / (u_var + abs_const + e_scale / 50.0) if u_var > 0 else 0.0
        g100 = u_var / (u_var + rel_const + e_scale / 100.0) if u_var > 0 else 0.0
        p100 = u_var / (u_var + abs_const + e_scale / 100.0) if u_var > 0 else 0.0

        dual_summary.append({
            "tracer": r["tracer"], "subset": r["subset"], "outcome": r["outcome"],
            "object_of_measurement": obj_name, "n_shifts": ns,
            "G_at_nc50": round(g50, 3), "Phi_at_nc50": round(p50, 3),
            "G_at_nc100": round(g100, 3), "Phi_at_nc100": round(p100, 3),
            "G_asymptote": round(g_asymp, 3), "Phi_asymptote": round(phi_asymp, 3),
            "nc_per_shift_G70": nc_g70, "nc_per_shift_G80": nc_g80,
            "nc_per_shift_Phi70": nc_p70, "nc_per_shift_Phi80": nc_p80,
            "total_hosp_events_Phi70": (nc_p70 * ns) if nc_p70 is not None else None,
            "total_hosp_events_Phi80": (nc_p80 * ns) if nc_p80 is not None else None,
        })

        for nc in NC_GRID:
            g_v = u_var / (u_var + rel_const + e_scale / nc) if u_var > 0 else 0.0
            p_v = u_var / (u_var + abs_const + e_scale / nc) if u_var > 0 else 0.0
            dual_curve.append({
                "tracer": r["tracer"], "subset": r["subset"], "outcome": r["outcome"],
                "object_of_measurement": obj_name, "n_shifts": ns,
                "n_c_per_shift": nc, "total_hosp_events": nc * ns,
                "G_coef": round(g_v, 4), "Phi_coef": round(p_v, 4),
            })

df_dual_sum = pd.DataFrame(dual_summary)
df_dual_curve = pd.DataFrame(dual_curve)
df_dual_sum.to_csv(OUT_DIR / "gtheory_dual_object_comparison.csv", index=False)
df_dual_curve.to_csv(OUT_DIR / "gtheory_dual_object_curve.csv", index=False)

print(df_dual_sum[df_dual_sum["subset"] == "All_Cohort"].to_string(index=False))
