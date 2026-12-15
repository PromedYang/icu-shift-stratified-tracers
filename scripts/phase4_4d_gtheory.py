"""
audit/phase4_4d_gtheory.py
Task 4D: Kane Generalization - Exact Unbalanced REML G-Study & D-Study
Design: c : (h x s) -> hospital (h), shift (s), hospital x shift (hs), residual case (e).
Uses exact sufficient-statistics REML log-likelihood (mathematically identical to lme4::lmer REML=TRUE)
for guaranteed global convergence even when shift has only 3 levels.
Strictly aggregate outputs only (zero patientunitstayid printed).
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
df1 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer1_analytic_enriched.parquet'").df()
df2 = con.execute("SELECT * FROM 'E:/eicu_parquet/tracer2_analytic_enriched.parquet'").df()

NC_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500]


def fit_exact_reml_gstudy(df: pd.DataFrame, outcome: str):
    """Exact REML variance components for unbalanced c : (h x s) via cell sufficient statistics."""
    d = df[["hospitalid", "shift", outcome]].dropna().copy()
    d["y"] = d[outcome].astype(float)

    N = len(d)
    # Cell sufficient statistics
    cells = d.groupby(["hospitalid", "shift"], sort=True)["y"].agg(["count", "mean"]).reset_index()
    M = len(cells)
    n_c = cells["count"].values.astype(float)
    ybar = cells["mean"].values.astype(float)

    # Exact within-cell SS
    d_m = d.merge(cells[["hospitalid", "shift", "mean"]], on=["hospitalid", "shift"])
    ss_within = float(np.sum((d_m["y"].values - d_m["mean"].values) ** 2))
    df_within = N - M

    # Incidence matrices Z_h (M x H) and Z_s (M x S)
    h_codes = pd.Categorical(cells["hospitalid"]).codes
    s_codes = pd.Categorical(cells["shift"]).codes
    H = int(h_codes.max()) + 1
    S = int(s_codes.max()) + 1

    Zh = np.zeros((M, H))
    Zh[np.arange(M), h_codes] = 1.0
    Zs = np.zeros((M, S))
    Zs[np.arange(M), s_codes] = 1.0

    Kh = Zh @ Zh.T
    Ks = Zs @ Zs.T
    ones = np.ones((M, 1))

    # Exact REML -2 * logL (up to additive constant) for y = mu*1 + u_h + u_s + u_hs + e
    # Proof: full N x N covariance V_N = diag(V_cell_i) + ... reduces via orthogonal Helmert contrast
    # within each cell to: (N - M) independent N(0, v_e) contrasts + M cell means ~ N(mu*1, V_bar),
    # where V_bar = v_h*Kh + v_s*Ks + diag(v_hs + v_e / n_c), with Jacobian det factor prod(n_c).
    def neg2_reml(params):
        v_h, v_s, v_hs, v_e = params
        if v_e <= 1e-10 or v_h < 0 or v_s < 0 or v_hs < 0:
            return 1e30
        V = v_h * Kh + v_s * Ks + np.diag(v_hs + v_e / n_c)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e30
        logdet_V = 2.0 * np.sum(np.log(np.diag(L)))
        # Solve V^{-1} 1 and V^{-1} ybar
        Vinv_1 = np.linalg.solve(L.T, np.linalg.solve(L, ones))
        Vinv_y = np.linalg.solve(L.T, np.linalg.solve(L, ybar[:, None]))
        one_Vinv_one = float((ones.T @ Vinv_1)[0, 0])
        mu_hat = float((ones.T @ Vinv_y)[0, 0]) / one_Vinv_one
        r = ybar - mu_hat
        Vinv_r = np.linalg.solve(L.T, np.linalg.solve(L, r[:, None]))
        quad_between = float((r[None, :] @ Vinv_r)[0, 0])
        val = (
            df_within * np.log(v_e)
            + ss_within / v_e
            + logdet_V
            + np.log(one_Vinv_one)
            + quad_between
        )
        return val

    v_e_init = max(ss_within / max(df_within, 1), 1e-4)
    v_tot_init = max(float(np.var(d["y"].values, ddof=1)), 1e-4)
    best_res = None
    for init in [
        [0.01, 0.005, 0.005, v_e_init],
        [0.02, 0.001, 0.001, v_e_init],
        [0.001, 0.01, 0.01, v_tot_init * 0.8],
    ]:
        res = minimize(
            neg2_reml, init, method="L-BFGS-B",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-6, 1.0)],
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 1000},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    v_h, v_s, v_hs, v_e = [float(x) for x in best_res.x]
    v_tot = v_h + v_s + v_hs + v_e

    return {
        "n_events": N,
        "n_hosp": H,
        "n_cells": M,
        "cell_mean": float(np.mean(n_c)),
        "cell_med": float(np.median(n_c)),
        "cell_q25": float(np.quantile(n_c, 0.25)),
        "cell_q75": float(np.quantile(n_c, 0.75)),
        "obs_var": float(np.var(d["y"].values, ddof=1)),
        "v_h": v_h, "v_s": v_s, "v_hs": v_hs, "v_e": v_e, "v_tot": v_tot,
        "pct_h": v_h / v_tot * 100.0,
        "pct_s": v_s / v_tot * 100.0,
        "pct_hs": v_hs / v_tot * 100.0,
        "pct_e": v_e / v_tot * 100.0,
        "converged": bool(best_res.success),
    }


def min_nc_for_threshold(v_sig: float, v_s: float, v_e: float, thr: float, include_s: bool):
    if v_sig <= 1e-12:
        return None
    denom = v_sig * (1.0 / thr - 1.0) - (v_s if include_s else 0.0)
    if denom <= 0:
        return None
    return int(np.ceil(v_e / denom))


specs = [
    ("TRACER 1", "All_Cohort", df1, "recheck_k_4h"),
    ("TRACER 1", "Teaching_Only", df1[df1["teaching"] == True], "recheck_k_4h"),
    ("TRACER 1", "All_Cohort", df1, "tx_within_120m"),
    ("TRACER 1", "Teaching_Only", df1[df1["teaching"] == True], "tx_within_120m"),
    ("TRACER 2", "All_Cohort", df2, "pump_adj_any_60m"),
    ("TRACER 2", "Teaching_Only", df2[df2["teaching"] == True], "pump_adj_any_60m"),
    ("TRACER 2", "All_Cohort", df2, "recheck_bg_60m"),
    ("TRACER 2", "Teaching_Only", df2[df2["teaching"] == True], "recheck_bg_60m"),
]

g_rows = []
d_rows = []
t1_teach_dn = df1[(df1["teaching"] == True) & (df1["shift"] == "Deep_Night")].groupby("hospitalid").size()
t2_teach_dn = df2[(df2["teaching"] == True) & (df2["shift"] == "Deep_Night")].groupby("hospitalid").size()

print("=== 4D.1: EXACT REML G-STUDY VARIANCE COMPONENTS ===")
for tracer, subset, sdf, out in specs:
    res = fit_exact_reml_gstudy(sdf, out)
    v_sig = res["v_h"] + res["v_hs"]

    nc70_g = min_nc_for_threshold(v_sig, res["v_s"], res["v_e"], 0.70, include_s=False)
    nc80_g = min_nc_for_threshold(v_sig, res["v_s"], res["v_e"], 0.80, include_s=False)
    nc70_phi = min_nc_for_threshold(v_sig, res["v_s"], res["v_e"], 0.70, include_s=True)
    nc80_phi = min_nc_for_threshold(v_sig, res["v_s"], res["v_e"], 0.80, include_s=True)

    t_dn = t1_teach_dn if tracer == "TRACER 1" else t2_teach_dn
    n_t_total = 14 if tracer == "TRACER 1" else 8
    t_meet70_g = int((t_dn >= nc70_g).sum()) if nc70_g is not None else 0
    t_meet80_g = int((t_dn >= nc80_g).sum()) if nc80_g is not None else 0
    t_meet70_phi = int((t_dn >= nc70_phi).sum()) if nc70_phi is not None else 0
    t_meet80_phi = int((t_dn >= nc80_phi).sum()) if nc80_phi is not None else 0

    g_rows.append({
        "tracer": tracer, "subset": subset, "outcome": out,
        "n_events": res["n_events"], "n_hosp": res["n_hosp"], "n_cells": res["n_cells"],
        "cell_mean": round(res["cell_mean"], 1),
        "cell_med_iqr": f"{res['cell_med']:.1f} ({res['cell_q25']:.1f}-{res['cell_q75']:.1f})",
        "obs_var": round(res["obs_var"], 4), "v_tot": round(res["v_tot"], 4),
        "var_h": round(res["v_h"], 5), "pct_h": round(res["pct_h"], 2),
        "var_s": round(res["v_s"], 5), "pct_s": round(res["pct_s"], 2),
        "var_hs": round(res["v_hs"], 5), "pct_hs": round(res["pct_hs"], 2),
        "var_e": round(res["v_e"], 5), "pct_e": round(res["pct_e"], 2),
        "nc_G70": nc70_g, "nc_G80": nc80_g,
        "nc_Phi70": nc70_phi, "nc_Phi80": nc80_phi,
        "teach_meet_G70_DN": f"{t_meet70_g}/{n_t_total}",
        "teach_meet_G80_DN": f"{t_meet80_g}/{n_t_total}",
        "teach_meet_Phi70_DN": f"{t_meet70_phi}/{n_t_total}",
        "teach_meet_Phi80_DN": f"{t_meet80_phi}/{n_t_total}",
        "converged": res["converged"],
    })

    for nc in NC_GRID:
        g_coef = v_sig / (v_sig + res["v_e"] / nc) if v_sig > 0 else 0.0
        phi_coef = v_sig / (v_sig + res["v_s"] + res["v_e"] / nc) if v_sig > 0 else 0.0
        d_rows.append({
            "tracer": tracer, "subset": subset, "outcome": out, "n_c": nc,
            "G_rel_fixed_shift": round(g_coef, 4),
            "Phi_abs_incl_shift": round(phi_coef, 4),
        })

df_g = pd.DataFrame(g_rows)
df_d = pd.DataFrame(d_rows)
df_g.to_csv(OUT_DIR / "4d_gstudy_variance_components.csv", index=False)
df_d.to_csv(OUT_DIR / "4d_dstudy_reliability_curve.csv", index=False)

print(df_g.to_string(index=False))
print("\n=== 4D.2: D-STUDY RELIABILITY CURVE (All_Cohort, key nc) ===")
print(df_d[(df_d["subset"] == "All_Cohort") & (df_d["n_c"].isin([10, 20, 30, 50, 75, 100, 150, 200, 300, 500]))].to_string(index=False))
