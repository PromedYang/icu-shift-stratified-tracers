"""
audit/phase4_4c_did.py
Task 4C: Hospital-FE DiD (LPM + Cluster SE), GLMM (aOR), Wild Cluster Bootstrap (TRACER 2),
5 Prespecified Sensitivity Analyses, and Kane Extrapolation.
Strictly aggregate outputs only (zero patientunitstayid printed).
"""
from pathlib import Path
import warnings
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

warnings.filterwarnings("ignore")
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
df1 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'").df()
df2 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer2_analytic_enriched.parquet'").df()
hcal = pd.read_csv(str(Path(__file__).resolve().parents[1] / "outputs" / "hospital_clock_calibrated.csv"))
ruleA_hids = set(hcal.loc[hcal["pass_ruleA"].astype(str).str.lower() == "true", "hospitalid"].astype(int))


def prep_covs(df: pd.DataFrame, is_t1: bool) -> pd.DataFrame:
    d = df.copy()
    d["t_flag"] = d["teaching"].astype(int)
    d["shift_ho"] = (d["shift"] == "Handoff").astype(int)
    d["shift_dn"] = (d["shift"] == "Deep_Night").astype(int)
    d["t_x_ho"] = d["t_flag"] * d["shift_ho"]
    d["t_x_dn"] = d["t_flag"] * d["shift_dn"]

    # 4-shift indicators for TRACER 1
    d["shift_en"] = d["local_hr"].isin([23, 0, 1, 2]).astype(int)
    d["shift_pr"] = d["local_hr"].isin([3, 4, 5, 6]).astype(int)
    d["t_x_en"] = d["t_flag"] * d["shift_en"]
    d["t_x_pr"] = d["t_flag"] * d["shift_pr"]

    d["age_imp"] = d["age_num"].fillna(d["age_num"].median())
    d["female_imp"] = d["female"].fillna(0.0)
    d["ap_miss"] = d["apache_best"].isna().astype(int)
    d["ap_imp"] = d["apache_best"].fillna(d["apache_best"].median())
    d["cr_miss"] = d["baseline_cr"].isna().astype(int)
    d["cr_imp"] = d["baseline_cr"].fillna(d["baseline_cr"].median())
    d["log_icu_day"] = np.log1p(d["icu_day"].clip(lower=0))

    for ut in ["MICU", "CCU-CTICU", "SICU-Neuro"]:
        d[f"ut_{ut.replace('-', '_')}"] = (d["unittype_grp"] == ut).astype(int)

    if is_t1:
        d["sev1"] = d["k_val"]
        d["sev2"] = 0.0
    else:
        d["sev1"] = d["bg_val"]
        d["sev2"] = np.log1p(d["pre_rate"].clip(lower=0))
    return d


d1 = prep_covs(df1, is_t1=True)
d2 = prep_covs(df2, is_t1=False)

COV_COLS_T1 = ["age_imp", "female_imp", "ap_imp", "ap_miss", "cr_imp", "cr_miss", "log_icu_day", "ut_MICU", "ut_CCU_CTICU", "ut_SICU_Neuro", "sev1"]
COV_COLS_T2 = COV_COLS_T1 + ["sev2"]


def fit_fe_lpm(df: pd.DataFrame, outcome: str, cov_cols: list, four_shift: bool = False):
    """Hospital-FE LPM via within-hospital demeaning + OLS with hospital-clustered SE."""
    if four_shift:
        x_main = ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"]
    else:
        x_main = ["shift_ho", "shift_dn", "t_x_ho", "t_x_dn"]
    cols = x_main + cov_cols

    # Demean y and X within hospital (exact Frisch-Waugh-Lovell Hospital FE)
    g = df.groupby("hospitalid")
    y_dm = df[outcome].astype(float) - g[outcome].transform("mean")
    X_dm = pd.DataFrame({c: df[c].astype(float) - g[c].transform("mean") for c in cols}, index=df.index)

    # Drop any zero-variance demeaned columns
    keep = [c for c in cols if X_dm[c].std() > 1e-10]
    X_dm = X_dm[keep]

    # Degrees of freedom adjustment for absorbed hospital FEs: use statsmodels OLS with cluster SE
    # Note: small-sample cluster adjustment in statsmodels uses G/(G-1) * (N-1)/(N-K);
    # to account for absorbed G hospital FEs cleanly, fit with explicit hospital dummies!
    hosp_dum = pd.get_dummies(df["hospitalid"], prefix="h", drop_first=True, dtype=float)
    X_full = pd.concat([sm.add_constant(df[keep].astype(float)), hosp_dum], axis=1)
    y_full = df[outcome].astype(float)
    model = sm.OLS(y_full, X_full).fit(cov_type="cluster", cov_kwds={"groups": df["hospitalid"]})
    return model


def wild_cluster_bootstrap_p(df: pd.DataFrame, outcome: str, cov_cols: list, target_term: str, n_boot: int = 2000, seed: int = 42) -> float:
    """Restricted Wild Cluster Bootstrap-t (Webb 6-point weights) at hospital level."""
    x_main = ["shift_ho", "shift_dn", "t_x_ho", "t_x_dn"]
    cols = x_main + cov_cols
    hosp_dum = pd.get_dummies(df["hospitalid"], prefix="h", drop_first=True, dtype=float)
    X_full = pd.concat([sm.add_constant(df[cols].astype(float)), hosp_dum], axis=1)
    y = df[outcome].astype(float).values
    groups = df["hospitalid"].values
    uniq_g, g_idx = np.unique(groups, return_inverse=True)
    G = len(uniq_g)

    # Unrestricted fit
    X_mat = X_full.values
    col_names = list(X_full.columns)
    t_pos = col_names.index(target_term)

    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta_u = XtX_inv @ (X_mat.T @ y)
    resid_u = y - X_mat @ beta_u

    # Cluster-robust SE for target_term
    def cluster_t(beta_hat, resid, X_m, XtX_i, pos):
        # meat = sum_g (X_g' e_g)(X_g' e_g)' -> only need row pos of XtX_i @ X_g' e_g
        w_vec = XtX_i[pos, :] @ X_m.T  # shape (N,)
        scores_g = np.bincount(g_idx, weights=w_vec * resid, minlength=G)
        var_b = (G / (G - 1.0)) * np.sum(scores_g ** 2)
        se = np.sqrt(max(var_b, 1e-18))
        return beta_hat[pos] / se

    t_obs = abs(cluster_t(beta_u, resid_u, X_mat, XtX_inv, t_pos))

    # Restricted fit (imposing H0: target_term = 0)
    keep_idx = [i for i in range(X_mat.shape[1]) if i != t_pos]
    X_r = X_mat[:, keep_idx]
    beta_r = np.linalg.pinv(X_r.T @ X_r) @ (X_r.T @ y)
    yhat_r = X_r @ beta_r
    resid_r = y - yhat_r

    # Webb 6-point distribution (recommended for G < 15 clusters)
    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    rng = np.random.default_rng(seed)
    w_row = XtX_inv[t_pos, :] @ X_mat.T  # (N,)

    exceed = 0
    for _ in range(n_boot):
        v_g = rng.choice(webb, size=G)
        y_b = yhat_r + resid_r * v_g[g_idx]
        beta_b = XtX_inv @ (X_mat.T @ y_b)
        resid_b = y_b - X_mat @ beta_b
        scores_g = np.bincount(g_idx, weights=w_row * resid_b, minlength=G)
        se_b = np.sqrt(max((G / (G - 1.0)) * np.sum(scores_g ** 2), 1e-18))
        t_b = abs(beta_b[t_pos] / se_b)
        if t_b >= t_obs:
            exceed += 1
    return (exceed + 1.0) / (n_boot + 1.0)


def fit_glmm_or(df: pd.DataFrame, outcome: str, cov_cols: list):
    """Random-intercept Logistic GLMM (Laplace via BinomialBayesMixedGLM) for functional-form robustness."""
    formula = f"{outcome} ~ t_flag + shift_ho + shift_dn + t_x_ho + t_x_dn + " + " + ".join(cov_cols)
    vc = {"hospitalid": "0 + C(hospitalid)"}
    try:
        m = BinomialBayesMixedGLM.from_formula(formula, vc, df)
        res = m.fit_vb()
        names = list(m.exog_names)
        out = {}
        for term in ["t_x_ho", "t_x_dn"]:
            idx = names.index(term)
            b = res.fe_mean[idx]
            sd = res.fe_sd[idx]
            out[term] = (np.exp(b), np.exp(b - 1.96 * sd), np.exp(b + 1.96 * sd))
        return out
    except Exception:
        return {"t_x_ho": (np.nan, np.nan, np.nan), "t_x_dn": (np.nan, np.nan, np.nan)}


# ==========================================================
# 1. Main Models (TRACER 1 & TRACER 2)
# ==========================================================
main_rows = []
specs = [
    ("TRACER 1", d1, "recheck_k_4h", COV_COLS_T1, False),
    ("TRACER 1", d1, "tx_within_60m", COV_COLS_T1, False),
    ("TRACER 1", d1, "tx_within_120m", COV_COLS_T1, False),
    ("TRACER 2", d2, "pump_adj_any_60m", COV_COLS_T2, True),
    ("TRACER 2", d2, "pump_adj_explicit_60m", COV_COLS_T2, True),
    ("TRACER 2", d2, "recheck_bg_60m", COV_COLS_T2, True),
    ("TRACER 2", d2, "recur_hypo_6h", COV_COLS_T2, True),
]

print("=== 4C.1: MAIN HOSPITAL-FE DiD MODELS (Model 1 Unadjusted & Model 2 Adjusted + GLMM aOR) ===")
for tracer, df, outcome, covs, do_wcb in specs:
    m1 = fit_fe_lpm(df, outcome, [])
    m2 = fit_fe_lpm(df, outcome, covs)
    glmm = fit_glmm_or(df, outcome, covs)
    for term, shift_lbl in [("t_x_dn", "Deep_Night vs Day"), ("t_x_ho", "Handoff vs Day")]:
        b1, ci1_lo, ci1_hi, p1 = m1.params[term]*100, m1.conf_int().loc[term, 0]*100, m1.conf_int().loc[term, 1]*100, m1.pvalues[term]
        b2, ci2_lo, ci2_hi, p2 = m2.params[term]*100, m2.conf_int().loc[term, 0]*100, m2.conf_int().loc[term, 1]*100, m2.pvalues[term]
        wcb_p = wild_cluster_bootstrap_p(df, outcome, covs, term, n_boot=2000) if do_wcb else np.nan
        aor, aor_lo, aor_hi = glmm[term]
        main_rows.append({
            "tracer": tracer, "outcome": outcome, "contrast": shift_lbl, "n_events": len(df),
            "n_hosp": df["hospitalid"].nunique(),
            "m1_did_pp": round(b1, 2), "m1_ci95": f"[{ci1_lo:+.2f}, {ci1_hi:+.2f}]", "m1_p": round(p1, 4),
            "m2_did_pp": round(b2, 2), "m2_ci95": f"[{ci2_lo:+.2f}, {ci2_hi:+.2f}]", "m2_p": round(p2, 4),
            "wcb_p": round(wcb_p, 4) if pd.notna(wcb_p) else None,
            "glmm_aor": round(aor, 3) if pd.notna(aor) else None,
            "glmm_ci95": f"[{aor_lo:.2f}, {aor_hi:.2f}]" if pd.notna(aor) else None,
        })

df_main = pd.DataFrame(main_rows)
df_main.to_csv(OUT_DIR / "4c_main_did_models.csv", index=False)
print(df_main.to_string(index=False))

# ==========================================================
# 2. Five Prespecified Sensitivity Analyses (TRACER 1)
# ==========================================================
sens_rows = []
sens_defs = [
    ("S1_DST_Buffer_Excl", d1[~d1["local_hr"].isin([6, 7, 18, 19])], ["recheck_k_4h", "tx_within_120m"], False),
    ("S2_RuleA_Strict_75H", d1[d1["hospitalid"].isin(ruleA_hids)], ["recheck_k_4h", "tx_within_120m"], False),
    ("S3_Excl_PseudoK", d1[d1["suspected_pseudo_k"] == 0], ["recheck_k_4h", "tx_within_120m"], False),
    ("S4_Severe_K_ge65", d1[d1["k_ge_65"] == True], ["recheck_k_4h", "tx_within_120m"], False),
    ("S5a_Treated_ClosedLoop", d1[d1["tx_within_120m"] == 1], ["recheck_k_4h"], False),
    ("S5b_FourShift_Model", d1, ["recheck_k_4h", "tx_within_120m"], True),
]

print("\n=== 4C.2: FIVE PRESPECIFIED SENSITIVITY ANALYSES (Model 2 Hospital-FE LPM) ===")
for sname, sdf, outs, is_4sh in sens_defs:
    for out in outs:
        m = fit_fe_lpm(sdf, out, COV_COLS_T1, four_shift=is_4sh)
        terms = [("t_x_ho", "Handoff vs Day"), ("t_x_en", "Early_Night (23-02) vs Day"), ("t_x_pr", "Pre_Rounds (03-06) vs Day")] if is_4sh else [("t_x_dn", "Deep_Night vs Day"), ("t_x_ho", "Handoff vs Day")]
        for term, clbl in terms:
            b = m.params[term] * 100
            lo, hi = m.conf_int().loc[term, 0] * 100, m.conf_int().loc[term, 1] * 100
            p = m.pvalues[term]
            sens_rows.append({
                "sensitivity": sname, "outcome": out, "contrast": clbl,
                "n_events": len(sdf), "n_hosp": sdf["hospitalid"].nunique(),
                "did_pp": round(b, 2), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_val": round(p, 4),
            })

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(OUT_DIR / "4c_sensitivity_analyses.csv", index=False)
print(df_sens.to_string(index=False))

# ==========================================================
# 3. Kane Extrapolation: No 4h K+ Recheck -> 24h Severe HyperK & Hospital Mortality
# ==========================================================
print("\n=== 4C.3: KANE EXTRAPOLATION (No 4h K+ Recheck -> Clinical Outcomes) ===")
ext_rows = []
d1_ext = d1.copy()
d1_ext["no_recheck_4h"] = 1 - d1_ext["recheck_k_4h"]
ext_covs = ["no_recheck_4h", "shift_ho", "shift_dn", "ap_imp", "ap_miss", "k_val", "age_imp", "female_imp", "cr_imp", "cr_miss", "log_icu_day"]

for out_col, out_lbl in [
    ("severe_k_4_24h", "Persistent/Severe HyperK (K>=6.5 in 4-24h)"),
    ("hosp_mortality", "In-Hospital Mortality"),
]:
    sub = d1_ext.dropna(subset=[out_col]).copy()
    sub[out_col] = sub[out_col].astype(int)
    # Hospital-FE Logistic regression with hospital-clustered SE
    # Drop hospitals with zero outcome variance in Logit? Use GLM Binomial + Hospital FE + Cluster SE
    # Keep hospitals with at least 1 event and 1 non-event for exact FE logit
    h_var = sub.groupby("hospitalid")[out_col].nunique()
    valid_h = set(h_var[h_var > 1].index)
    sub_fe = sub[sub["hospitalid"].isin(valid_h)].copy()
    hosp_dum = pd.get_dummies(sub_fe["hospitalid"], prefix="h", drop_first=True, dtype=float)
    X_fe = pd.concat([sm.add_constant(sub_fe[ext_covs].astype(float)), hosp_dum], axis=1)
    glm_res = sm.GLM(sub_fe[out_col], X_fe, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": sub_fe["hospitalid"]}
    )
    b = glm_res.params["no_recheck_4h"]
    lo, hi = glm_res.conf_int().loc["no_recheck_4h", 0], glm_res.conf_int().loc["no_recheck_4h", 1]
    p = glm_res.pvalues["no_recheck_4h"]
    # Also compute crude rates for no_recheck=1 vs 0
    r1 = sub[sub["no_recheck_4h"] == 1][out_col].mean() * 100
    r0 = sub[sub["no_recheck_4h"] == 0][out_col].mean() * 100
    ext_rows.append({
        "outcome": out_lbl, "n_analyzed": len(sub_fe), "n_hosp": sub_fe["hospitalid"].nunique(),
        "rate_no_recheck_pct": round(r1, 2), "rate_rechecked_pct": round(r0, 2),
        "aOR": round(np.exp(b), 3), "ci95": f"[{np.exp(lo):.3f}, {np.exp(hi):.3f}]", "p_val": round(p, 4),
    })

df_ext = pd.DataFrame(ext_rows)
df_ext.to_csv(OUT_DIR / "4c_kane_extrapolation.csv", index=False)
print(df_ext.to_string(index=False))
