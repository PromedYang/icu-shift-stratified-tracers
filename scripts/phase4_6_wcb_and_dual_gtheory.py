"""
audit/phase4_6_wcb_and_dual_gtheory.py
1. 2,000-iteration Webb 6-point Wild Cluster Bootstrap p-values for TRACER 1 Model 2
   (3-shift, 4-shift, Moderate K+ Pre_Rounds, and S1 DST-buffer 4-shift Pre_Rounds 03-05 vs Day 08-17).
2. Export AMEE Guide No. 68 dual-object G-Theory comparison to audit/tables/4d_gtheory_dual_object.csv.
Strictly aggregate outputs only (PhysioNet DUA compliant; zero patientunitstayid printed).
"""
import shutil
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
df = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'").df()

# Prep covariates (identical to 4C / 4.5)
df["t_flag"] = df["teaching"].astype(int)
df["shift_ho"] = (df["shift"] == "Handoff").astype(int)
df["shift_dn"] = (df["shift"] == "Deep_Night").astype(int)
df["t_x_ho"] = df["t_flag"] * df["shift_ho"]
df["t_x_dn"] = df["t_flag"] * df["shift_dn"]

df["shift_en"] = df["local_hr"].isin([23, 0, 1, 2]).astype(int)
df["shift_pr"] = df["local_hr"].isin([3, 4, 5, 6]).astype(int)
df["t_x_en"] = df["t_flag"] * df["shift_en"]
df["t_x_pr"] = df["t_flag"] * df["shift_pr"]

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


def fit_lpm_with_wcb(sub: pd.DataFrame, outcome: str, main_terms: list, target_terms: list, n_boot: int = 2000, seed: int = 42):
    """Fit Hospital-FE LPM with cluster SE + vectorized restricted Webb 6-point Wild Cluster Bootstrap-t."""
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
    # Projection helper: M_full = I - X (X'X)^-1 X' -> compute residuals via Q_X from thin QR
    Q_full, _ = np.linalg.qr(X_mat, mode="reduced")

    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    # Cluster incidence matrix C (G x N) for fast vectorized score sums
    # Actually use np.add.at or sparse indicator matrix
    C_mat = np.zeros((G, len(y)), dtype=float)
    C_mat[g_idx, np.arange(len(y))] = 1.0

    results = []
    for term in target_terms:
        t_pos = col_names.index(term)
        w_row = XtX_inv[t_pos, :] @ X_mat.T  # (N,)

        beta_obs = float(ols_res.params[term])
        ci_lo, ci_hi = float(ols_res.conf_int().loc[term, 0]), float(ols_res.conf_int().loc[term, 1])
        p_cluster = float(ols_res.pvalues[term])

        # Observed cluster t-stat matching bootstrap formula exactly
        resid_u = y - Q_full @ (Q_full.T @ y)
        scores_obs = C_mat @ (w_row * resid_u)
        se_obs = np.sqrt(max((G / (G - 1.0)) * np.sum(scores_obs ** 2), 1e-18))
        t_obs = abs(beta_obs / se_obs)

        # Restricted fit imposing H0: beta[term] = 0
        keep_idx = [i for i in range(X_mat.shape[1]) if i != t_pos]
        X_r = X_mat[:, keep_idx]
        Q_r, _ = np.linalg.qr(X_r, mode="reduced")
        yhat_r = Q_r @ (Q_r.T @ y)
        resid_r = y - yhat_r

        # Vectorized Webb WCB in chunks of 250
        rng = np.random.default_rng(seed)
        exceed = 0
        chunk = 250
        for start in range(0, n_boot, chunk):
            B = min(chunk, n_boot - start)
            V_g = rng.choice(webb, size=(G, B))
            # Y_b = yhat_r[:, None] + resid_r[:, None] * V_g[g_idx, :]
            # Notice beta_b[term] = w_row @ Y_b, and since w_row @ yhat_r = 0 (yhat_r in col space of X_r, w_row orthogonal to X_r!),
            # let's still use full Y_b to be 100% exact!
            E_b = resid_r[:, None] * V_g[g_idx, :]
            Y_b = yhat_r[:, None] + E_b
            beta_b = w_row @ Y_b  # (B,)
            # Resid_b = Y_b - Q_full @ (Q_full.T @ Y_b) = E_b - Q_full @ (Q_full.T @ E_b)
            Resid_b = E_b - Q_full @ (Q_full.T @ E_b)
            Scores_b = C_mat @ (w_row[:, None] * Resid_b)  # (G, B)
            se_b = np.sqrt(np.maximum((G / (G - 1.0)) * np.sum(Scores_b ** 2, axis=0), 1e-18))
            t_b = np.abs(beta_b / se_b)
            exceed += int(np.sum(t_b >= t_obs))

        wcb_p = (exceed + 1.0) / (n_boot + 1.0)
        results.append({
            "term": term,
            "did_pp": round(beta_obs * 100, 2),
            "ci95": f"[{ci_lo*100:+.2f}, {ci_hi*100:+.2f}]",
            "cluster_p": round(p_cluster, 4),
            "wcb_p": round(wcb_p, 4),
        })
    return results


out_rows = []
specs = [
    ("Main_3Shift", df, "recheck_k_4h", ["shift_ho", "shift_dn", "t_x_ho", "t_x_dn"],
     [("t_x_dn", "Deep_Night vs Day"), ("t_x_ho", "Handoff vs Day")]),
    ("Main_4Shift", df, "recheck_k_4h", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"],
     [("t_x_pr", "Pre_Rounds (03-06) vs Day"), ("t_x_en", "Early_Night (23-02) vs Day"), ("t_x_ho", "Handoff (19-22) vs Day")]),
    ("Main_3Shift", df, "tx_within_120m", ["shift_ho", "shift_dn", "t_x_ho", "t_x_dn"],
     [("t_x_dn", "Deep_Night vs Day"), ("t_x_ho", "Handoff vs Day")]),
    ("Main_4Shift", df, "tx_within_120m", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"],
     [("t_x_pr", "Pre_Rounds (03-06) vs Day"), ("t_x_en", "Early_Night (23-02) vs Day"), ("t_x_ho", "Handoff (19-22) vs Day")]),
    ("Subgroup_ModK_4Shift", df[df["k_val"] < 6.5], "recheck_k_4h", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"],
     [("t_x_pr", "Pre_Rounds (03-06) vs Day (K 6.0-6.4)")]),
    ("S1_DST_Buffer_4Shift", df[~df["local_hr"].isin([6, 7, 18, 19])], "recheck_k_4h", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"],
     [("t_x_pr", "Pre_Rounds (03-05) vs Day (08-17)"), ("t_x_en", "Early_Night (23-02) vs Day (08-17)"), ("t_x_ho", "Handoff (20-22) vs Day (08-17)")]),
    ("S1_DST_Buffer_4Shift", df[~df["local_hr"].isin([6, 7, 18, 19])], "tx_within_120m", ["shift_ho", "shift_en", "shift_pr", "t_x_ho", "t_x_en", "t_x_pr"],
     [("t_x_pr", "Pre_Rounds (03-05) vs Day (08-17)"), ("t_x_en", "Early_Night (23-02) vs Day (08-17)")]),
]

for mname, sub, out_col, mterms, tlist in specs:
    res_list = fit_lpm_with_wcb(sub, out_col, mterms, [t[0] for t in tlist], n_boot=2000, seed=42)
    lbl_map = dict(tlist)
    for r in res_list:
        out_rows.append({
            "model": mname, "outcome": out_col, "contrast": lbl_map[r["term"]],
            "n_events": len(sub), "n_hosp": sub["hospitalid"].nunique(),
            "did_pp": r["did_pp"], "ci95": r["ci95"],
            "cluster_p": r["cluster_p"], "wcb_2000_p": r["wcb_p"],
        })

df_wcb = pd.DataFrame(out_rows)
df_wcb.to_csv(OUT_DIR / "4_6_tracer1_wcb_and_s1_fourshift.csv", index=False)
print("=== TRACER 1 WCB (2,000 Webb) & S1 DST 4-SHIFT DIAGNOSTIC ===")
print(df_wcb.to_string(index=False))

# Hourly breakdown around 03h-07h to explicitly verify 06h contribution to S1 attenuation
hr_tbl = df[df["local_hr"].isin([3, 4, 5, 6, 7])].groupby(["local_hr", "teaching"]).agg(
    n=("recheck_k_4h", "size"),
    recheck4h_pct=("recheck_k_4h", lambda s: round(s.mean() * 100, 1)),
    tx120_pct=("tx_within_120m", lambda s: round(s.mean() * 100, 1)),
).reset_index()
print("\n=== HOURLY CHECK (03h-07h) FOR S1 06h/07h EXCLUSION ===")
print(hr_tbl.to_string(index=False))

# Copy dual-object G-theory comparison to requested exact filename audit/tables/4d_gtheory_dual_object.csv
src_dual = OUT_DIR / "gtheory_dual_object_comparison.csv"
dst_dual = OUT_DIR / "4d_gtheory_dual_object.csv"
shutil.copyfile(src_dual, dst_dual)
print(f"\nExported exact dual-object G-Theory table to {dst_dual} ({len(pd.read_csv(dst_dual))} rows)")
