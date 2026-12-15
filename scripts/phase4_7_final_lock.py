"""
audit/phase4_7_final_lock.py
Task 4.7: Final Pre-Submission Lock & 3 Verification Checks:
  1. Reconcile 2 cross-table discrepancies (T2 Teaching var_hs typo in MD; 37-event gap in 4a_capture_sensitivity.csv)
     and confirm Cohort 2 event-contributing hospitals & T2 recheck_bg_60m dual thresholds.
  2. 4h Landmark Kane Extrapolation stratified by Moderate (6.0-6.4) vs Severe (>=6.5) hyperkalemia.
  3. ICU Day stratification (ICU Day 0 [<24h] vs ICU Day >= 1) in TRACER 1 4-shift Model 2 + 2,000 Webb WCB.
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

# ---------------------------------------------------------
# 1A. Cohort 2 exact contributing hospital counts
# ---------------------------------------------------------
hcal = pd.read_csv(str(Path(__file__).resolve().parents[1] / "outputs" / "hospital_clock_calibrated.csv"))
df1 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'").df()
df2 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer2_analytic_enriched.parquet'").df()

c2_h = hcal[hcal["in_cohort2"].astype(str).str.lower() == "true"]
c2_ev_hids = set(df2["hospitalid"].unique())
t_tot_c2 = int((c2_h["teaching"].astype(str).str.lower() == "true").sum())
nt_tot_c2 = int((c2_h["teaching"].astype(str).str.lower() != "true").sum())
t_ev_c2 = int(df2[df2["teaching"] == True]["hospitalid"].nunique())
nt_ev_c2 = int(df2[df2["teaching"] == False]["hospitalid"].nunique())
print("=== 1A. COHORT 2 HOSPITAL COUNTS ===")
print(f"Cohort 2 eligible: {len(c2_h)} hospitals ({t_tot_c2} Teaching, {nt_tot_c2} Non-Teaching)")
print(f"Cohort 2 with >=1 TRACER 2 event: {len(c2_ev_hids)} hospitals ({t_ev_c2} Teaching, {nt_ev_c2} Non-Teaching)")
print(f"Cohort 2 with 0 TRACER 2 events: {len(c2_h)-len(c2_ev_hids)} hospitals ({t_tot_c2-t_ev_c2} Teaching, {nt_tot_c2-nt_ev_c2} Non-Teaching)")

# ---------------------------------------------------------
# 1B. Recompute 4a_capture_sensitivity.csv with fixed GREATEST upper bound (0-event discrepancy!)
# ---------------------------------------------------------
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

con.execute("CREATE TEMP TABLE t1 AS SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'")
con.execute("CREATE TEMP TABLE t1_pids AS SELECT DISTINCT patientunitstayid FROM t1")

con.execute("""
    CREATE TEMP TABLE raw_k_rev AS
    SELECT l.patientunitstayid, l.labresultoffset, l.labresult, MIN(l.labresultrevisedoffset) AS labresultrevisedoffset
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/lab.csv.gz', header=true) l
    SEMI JOIN t1_pids tp ON l.patientunitstayid = tp.patientunitstayid
    WHERE LOWER(l.labname) LIKE '%potassium%' AND l.labresult BETWEEN 1.5 AND 12.0 AND l.labresult >= 6.0
    GROUP BY 1, 2, 3
""")

con.execute("""
    CREATE TEMP TABLE t1_rev AS
    SELECT
        t.*,
        r.labresultrevisedoffset,
        GREATEST(COALESCE(r.labresultrevisedoffset, t.trigger_offset), t.trigger_offset) AS rev_offset_trunc
    FROM t1 t
    LEFT JOIN raw_k_rev r
      ON t.patientunitstayid = r.patientunitstayid
     AND t.trigger_offset = r.labresultoffset
     AND ABS(t.k_val - r.labresult) < 1e-6
""")

con.execute("""
    CREATE TEMP TABLE t1_med_inf AS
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

con.execute("""
    CREATE TEMP TABLE t1_treat AS
    SELECT tr.patientunitstayid, tr.treatmentoffset AS tx_offset
    FROM 'E:/eicu_parquet/treatment.parquet' tr
    SEMI JOIN t1_pids tp ON tr.patientunitstayid = tp.patientunitstayid
    WHERE tr.treatmentoffset IS NOT NULL
      AND (
          LOWER(tr.treatmentstring) LIKE '%hyperkalemia%'
          OR LOWER(tr.treatmentstring) LIKE '%calcium%'
          OR LOWER(tr.treatmentstring) LIKE '%insulin%'
          OR LOWER(tr.treatmentstring) LIKE '%kayexalate%'
          OR LOWER(tr.treatmentstring) LIKE '%polystyrene%'
          OR LOWER(tr.treatmentstring) LIKE '%dialysis%'
          OR LOWER(tr.treatmentstring) LIKE '%crrt%'
          OR LOWER(tr.treatmentstring) LIKE '%cvvh%'
      )
""")

cap = con.execute("""
    WITH mi AS (
        SELECT
            e.event_id,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset AND e.trigger_offset + 60 THEN 1 ELSE 0 END) AS base_60,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset AND e.trigger_offset + 120 THEN 1 ELSE 0 END) AS base_120,
            MAX(CASE WHEN m.tx_offset BETWEEN e.rev_offset_trunc AND e.rev_offset_trunc + 60 THEN 1 ELSE 0 END) AS rev_60,
            MAX(CASE WHEN m.tx_offset BETWEEN e.rev_offset_trunc AND e.rev_offset_trunc + 120 THEN 1 ELSE 0 END) AS rev_120,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 60 THEN 1 ELSE 0 END) AS pre30_60,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 120 THEN 1 ELSE 0 END) AS pre30_120
        FROM t1_rev e
        LEFT JOIN t1_med_inf m
          ON e.patientunitstayid = m.patientunitstayid
         AND m.tx_offset BETWEEN e.trigger_offset - 30 AND GREATEST(e.rev_offset_trunc, e.trigger_offset) + 120
        GROUP BY e.event_id
    ),
    tr AS (
        SELECT
            e.event_id,
            MAX(CASE WHEN t.tx_offset BETWEEN e.trigger_offset AND e.trigger_offset + 60 THEN 1 ELSE 0 END) AS tr_0_60,
            MAX(CASE WHEN t.tx_offset BETWEEN e.trigger_offset AND e.trigger_offset + 120 THEN 1 ELSE 0 END) AS tr_0_120,
            MAX(CASE WHEN t.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 60 THEN 1 ELSE 0 END) AS tr_m30_60,
            MAX(CASE WHEN t.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 120 THEN 1 ELSE 0 END) AS tr_m30_120
        FROM t1_rev e
        LEFT JOIN t1_treat t
          ON e.patientunitstayid = t.patientunitstayid
         AND t.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 120
        GROUP BY e.event_id
    )
    SELECT
        COUNT(*) AS n,
        SUM(mi.base_60), ROUND(AVG(mi.base_60)*100, 2),
        SUM(mi.base_120), ROUND(AVG(mi.base_120)*100, 2),
        SUM(mi.rev_60), ROUND(AVG(mi.rev_60)*100, 2),
        SUM(mi.rev_120), ROUND(AVG(mi.rev_120)*100, 2),
        SUM(mi.pre30_60), ROUND(AVG(mi.pre30_60)*100, 2),
        SUM(mi.pre30_120), ROUND(AVG(mi.pre30_120)*100, 2),
        SUM(GREATEST(mi.base_60, tr.tr_0_60)), ROUND(AVG(GREATEST(mi.base_60, tr.tr_0_60))*100, 2),
        SUM(GREATEST(mi.base_120, tr.tr_0_120)), ROUND(AVG(GREATEST(mi.base_120, tr.tr_0_120))*100, 2),
        SUM(GREATEST(mi.pre30_60, tr.tr_m30_60)), ROUND(AVG(GREATEST(mi.pre30_60, tr.tr_m30_60))*100, 2),
        SUM(GREATEST(mi.pre30_120, tr.tr_m30_120)), ROUND(AVG(GREATEST(mi.pre30_120, tr.tr_m30_120))*100, 2)
    FROM mi JOIN tr ON mi.event_id = tr.event_id
""").fetchone()

cap_df = pd.DataFrame([
    {"definition": "Primary: med+infusion [0, +60/+120] from draw time", "n_60m": int(cap[1]), "tx_60m_pct": cap[2], "n_120m": int(cap[3]), "tx_120m_pct": cap[4]},
    {"definition": "Anchored at labresultrevisedoffset (trunc>=draw) [0, +60/+120]", "n_60m": int(cap[5]), "tx_60m_pct": cap[6], "n_120m": int(cap[7]), "tx_120m_pct": cap[8]},
    {"definition": "med+infusion [-30, +60/+120] (incl. pre-draw)", "n_60m": int(cap[9]), "tx_60m_pct": cap[10], "n_120m": int(cap[11]), "tx_120m_pct": cap[12]},
    {"definition": "med+infusion+treatment [0, +60/+120]", "n_60m": int(cap[13]), "tx_60m_pct": cap[14], "n_120m": int(cap[15]), "tx_120m_pct": cap[16]},
    {"definition": "Expanded: med+infusion+treatment [-30, +60/+120]", "n_60m": int(cap[17]), "tx_60m_pct": cap[18], "n_120m": int(cap[19]), "tx_120m_pct": cap[20]},
])
cap_df.to_csv(OUT_DIR / "4a_capture_sensitivity.csv", index=False)
print("\n=== 1B. RECONCILED 4a_capture_sensitivity.csv (0-event discrepancy vs tracer1_hyperk_events) ===")
print(f"Verify exact match: parquet tx_within_120m sum={int(df1['tx_within_120m'].sum())} vs reconciled={int(cap[3])} (diff={int(df1['tx_within_120m'].sum()) - int(cap[3])})")
print(cap_df.to_string(index=False))

# ---------------------------------------------------------
# 2. Landmark Extrapolation stratified by Moderate (6.0-6.4) vs Severe (>=6.5)
# ---------------------------------------------------------
pat_disch = con.execute("""
    SELECT p.patientunitstayid, p.unitdischargeoffset
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/patient.csv.gz', header=true) p
    SEMI JOIN t1_pids tp ON p.patientunitstayid = tp.patientunitstayid
""").df()

d1 = df1.merge(pat_disch, on="patientunitstayid", how="left")
d1["t_flag"] = d1["teaching"].astype(int)
d1["shift_ho"] = (d1["shift"] == "Handoff").astype(int)
d1["shift_dn"] = (d1["shift"] == "Deep_Night").astype(int)
d1["shift_en"] = d1["local_hr"].isin([23, 0, 1, 2]).astype(int)
d1["shift_pr"] = d1["local_hr"].isin([3, 4, 5, 6]).astype(int)
d1["t_x_ho"] = d1["t_flag"] * d1["shift_ho"]
d1["t_x_en"] = d1["t_flag"] * d1["shift_en"]
d1["t_x_pr"] = d1["t_flag"] * d1["shift_pr"]

d1["age_imp"] = d1["age_num"].fillna(d1["age_num"].median())
d1["female_imp"] = d1["female"].fillna(0.0)
d1["ap_miss"] = d1["apache_best"].isna().astype(int)
d1["ap_imp"] = d1["apache_best"].fillna(d1["apache_best"].median())
d1["cr_miss"] = d1["baseline_cr"].isna().astype(int)
d1["cr_imp"] = d1["baseline_cr"].fillna(d1["baseline_cr"].median())
d1["log_icu_day"] = np.log1p(d1["icu_day"].clip(lower=0))
for ut in ["MICU", "CCU-CTICU", "SICU-Neuro"]:
    d1[f"ut_{ut.replace('-', '_')}"] = (d1["unittype_grp"] == ut).astype(int)

lm = d1[d1["unitdischargeoffset"] > (d1["trigger_offset"] + 240)].copy()
lm["no_recheck_4h"] = 1 - lm["recheck_k_4h"]

lm_sev_rows = []
for sev_lbl, cond in [("Moderate K (6.0-6.4)", lm["k_val"] < 6.5), ("Severe K (>=6.5)", lm["k_val"] >= 6.5)]:
    sub_sev = lm[cond].copy()
    for mod_lbl, extra in [("Landmark (4.5 covariates)", []), ("Landmark + tx_within_120m", ["tx_within_120m"])]:
        covs = ["no_recheck_4h", "shift_ho", "shift_dn", "ap_imp", "ap_miss", "k_val", "age_imp", "female_imp", "cr_imp", "cr_miss", "log_icu_day"] + extra
        for out_col, out_lbl in [
            ("severe_k_4_24h", "Persistent/Progressed Severe HyperK (K>=6.5 in 4-24h)"),
            ("hosp_mortality", "In-Hospital Mortality"),
        ]:
            sub = sub_sev.dropna(subset=[out_col]).copy()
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
            lm_sev_rows.append({
                "severity": sev_lbl, "model": mod_lbl, "outcome": out_lbl,
                "n_analyzed": len(sub_fe), "n_hosp": sub_fe["hospitalid"].nunique(),
                "rate_no_recheck_pct": round(r1, 2), "rate_rechecked_pct": round(r0, 2),
                "aOR": round(np.exp(b), 3), "ci95": f"[{np.exp(lo):.3f}, {np.exp(hi):.3f}]",
                "aor_lo": round(np.exp(lo), 4), "aor_hi": round(np.exp(hi), 4),
                "p_val": round(p, 4),
            })

df_lm_sev = pd.DataFrame(lm_sev_rows)
df_lm_sev.to_csv(OUT_DIR / "4_7_landmark_by_severity.csv", index=False)
print("\n=== 2. 4H LANDMARK EXTRAPOLATION STRATIFIED BY SEVERITY ===")
print(df_lm_sev[["severity", "model", "outcome", "n_analyzed", "rate_no_recheck_pct", "rate_rechecked_pct", "aOR", "ci95", "p_val"]].to_string(index=False))

# ---------------------------------------------------------
# 3. ICU Day Stratification (ICU Day 0 [<1] vs ICU Day >= 1) in 4-Shift Model 2 + 2,000 Webb WCB
# ---------------------------------------------------------
COV_T1 = ["age_imp", "female_imp", "ap_imp", "ap_miss", "cr_imp", "cr_miss", "log_icu_day", "ut_MICU", "ut_CCU_CTICU", "ut_SICU_Neuro", "k_val"]


def fit_lpm_wcb(sub: pd.DataFrame, outcome: str, main_terms: list, targets: list, n_boot: int = 2000, seed: int = 42):
    cols = main_terms + COV_T1
    hosp_dum = pd.get_dummies(sub["hospitalid"], prefix="h", drop_first=True, dtype=float)
    X_df = pd.concat([sm.add_constant(sub[cols].astype(float)), hosp_dum], axis=1)
    y = sub[outcome].astype(float).values
    groups = sub["hospitalid"].values
    uniq_g, g_idx = np.unique(groups, return_inverse=True)
    G = len(uniq_g)

    ols_res = sm.OLS(y, X_df).fit(cov_type="cluster", cov_kwds={"groups": groups})
    X_mat = X_df.values
    col_names = list(X_df.columns)
    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    Q_full, _ = np.linalg.qr(X_mat, mode="reduced")
    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    C_mat = np.zeros((G, len(y)), dtype=float)
    C_mat[g_idx, np.arange(len(y))] = 1.0

    out = []
    for term in targets:
        t_pos = col_names.index(term)
        w_row = XtX_inv[t_pos, :] @ X_mat.T
        beta_obs = float(ols_res.params[term])
        lo, hi = float(ols_res.conf_int().loc[term, 0]), float(ols_res.conf_int().loc[term, 1])
        p_cl = float(ols_res.pvalues[term])

        resid_u = y - Q_full @ (Q_full.T @ y)
        scores_obs = C_mat @ (w_row * resid_u)
        se_obs = np.sqrt(max((G / (G - 1.0)) * np.sum(scores_obs ** 2), 1e-18))
        t_obs = abs(beta_obs / se_obs)

        keep_idx = [i for i in range(X_mat.shape[1]) if i != t_pos]
        Q_r, _ = np.linalg.qr(X_mat[:, keep_idx], mode="reduced")
        yhat_r = Q_r @ (Q_r.T @ y)
        resid_r = y - yhat_r

        rng = np.random.default_rng(seed)
        exceed = 0
        for start in range(0, n_boot, 250):
            B = min(250, n_boot - start)
            V_g = rng.choice(webb, size=(G, B))
            E_b = resid_r[:, None] * V_g[g_idx, :]
            Y_b = yhat_r[:, None] + E_b
            beta_b = w_row @ Y_b
            Resid_b = E_b - Q_full @ (Q_full.T @ E_b)
            Scores_b = C_mat @ (w_row[:, None] * Resid_b)
            se_b = np.sqrt(np.maximum((G / (G - 1.0)) * np.sum(Scores_b ** 2, axis=0), 1e-18))
            exceed += int(np.sum(np.abs(beta_b / se_b) >= t_obs))
        out.append((term, beta_obs * 100, lo * 100, hi * 100, p_cl, (exceed + 1.0) / (n_boot + 1.0)))
    return out


icu_rows = []
for stratum_lbl, cond in [("ICU Day 0 (<24h admission)", d1["icu_day"] < 1.0), ("ICU Day >= 1 (established stay)", d1["icu_day"] >= 1.0)]:
    sub = d1[cond].copy()
    res = fit_lpm_wcb(sub, "recheck_k_4h", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"], ["t_x_pr", "t_x_en", "t_x_ho"])
    lbl_map = {"t_x_pr": "Pre_Rounds (03-06) vs Day", "t_x_en": "Early_Night (23-02) vs Day", "t_x_ho": "Handoff (19-22) vs Day"}
    for term, b, lo, hi, pcl, pwcb in res:
        icu_rows.append({
            "icu_stratum": stratum_lbl, "outcome": "recheck_k_4h", "contrast": lbl_map[term],
            "n_events": len(sub), "n_hosp": sub["hospitalid"].nunique(),
            "did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]",
            "cluster_p": round(pcl, 4), "wcb_2000_p": round(pwcb, 4),
        })

df_icu = pd.DataFrame(icu_rows)
df_icu.to_csv(OUT_DIR / "4_7_icu_day_stratified.csv", index=False)
print("\n=== 3. ICU DAY STRATIFICATION (4-SHIFT MODEL 2 + 2,000 WEBB WCB) ===")
print(df_icu.to_string(index=False))
