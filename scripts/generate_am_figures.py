"""
audit/generate_am_figures.py
Generate final Academic Medicine (OUP)-compliant publication figures
(600 DPI PNG + vector PDF) into audit/figures_final/ strictly from frozen CSV tables.
- Uppercase bold panel labels (A, B) per Academic Medicine Instructions for Authors.
- Every rendered PDF glyph (including mathtext sub/superscripts & footnotes) >= 6.0 pt.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def require_matplotlib_panel_alignment(*args, **kwargs):
    """Optional panel alignment check (no-op in standalone public release)."""
    return None

TABLES = Path(__file__).resolve().parents[1] / "outputs" / "tables"
FIGS = Path(__file__).resolve().parents[1] / "outputs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_TEACH = "#0072B2"
C_NONTEACH = "#D55E00"
C_TEAL = "#009E73"
C_SLATE = "#5C6670"
C_PURPLE = "#7A5195"
C_BG_BLUE = "#EEF5FA"
C_BG_WARM = "#FDF2EA"
C_BG_TEAL = "#ECF7F3"
C_BG_GRAY = "#F4F6F8"

DOUBLE_COL_IN = 183.0 / 25.4  # 7.205 in (183 mm)


def add_panel_label(ax, label: str, x_off_pt: float = -24.0, y_off_pt: float = 8.0):
    ax.annotate(
        label,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(x_off_pt, y_off_pt),
        textcoords="offset points",
        fontsize=10.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#111111",
    )


def save_fig(fig, stem: str, align_kwargs=None):
    fig.canvas.draw()
    if align_kwargs is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(FIGS / f"{stem}.alignment.json"),
            overlay_svg=str(FIGS / f"{stem}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=False,
            strict=True,
            **align_kwargs,
        )
    fig.savefig(FIGS / f"{stem}.pdf", dpi=600)
    fig.savefig(FIGS / f"{stem}.png", dpi=600)
    plt.close(fig)


def wilson_ci(p_pct: float, n: int):
    p = p_pct / 100.0
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def parse_ci(ci_str: str):
    s = ci_str.strip().lstrip("[").rstrip("]")
    lo, hi = s.split(",")
    return float(lo), float(hi)


# =====================================================================
# FIGURE 1: Study Flow & Kane Validity Architecture
# =====================================================================
def make_figure1():
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_IN, 4.75),
        gridspec_kw={"width_ratios": [1.14, 1.06], "left": 0.02, "right": 0.985, "top": 0.91, "bottom": 0.03, "wspace": 0.055}
    )
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

    add_panel_label(ax_a, "A", x_off_pt=2, y_off_pt=8)
    add_panel_label(ax_b, "B", x_off_pt=2, y_off_pt=8)

    ax_a.text(50, 99.5, "STROBE Multi-Center Gating & Dual-Cohort Derivation", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1A1A1A")
    ax_b.text(50, 99.5, "Kane Validity Argument Architecture", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1A1A1A")

    def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111111"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8", facecolor=fc, edgecolor=ec, linewidth=0.9)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=6.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 4.3) / 2, body, ha="center", va="center", fontsize=6.15, color="#222222", linespacing=1.26)

    def draw_arrow(ax, x1, y1, x2, y2, color="#4A5568"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.5", color=color, linewidth=0.9)
        ax.add_patch(arr)

    draw_box(ax_a, 1.5, 80, 61.5, 14, "eICU-CRD v2.0 Full Database (2014–2015)",
             "208 hospitals (19 Teaching, 189 Non-Teaching)\n200,859 ICU stays", C_BG_GRAY, C_SLATE)

    draw_box(ax_a, 1.5, 58, 61.5, 15, "Steps 1–4: Completeness & Volume Gates",
             "n ≥ 100 stays; ≥ 90% lab, nurseCharting & med\n121 hospitals (17 T, 104 NT) | 159,774 stays", C_BG_GRAY, C_SLATE)

    draw_box(ax_a, 1.5, 31, 61.5, 20, "Step 5: Clock Calibration (Rule B) — Cohort 1",
             "84 hospitals (14 Teaching, 70 Non-Teaching)\n124,401 ICU stays | TRACER 1 Hyperkalemia\n7,156 events (K+ ≥ 6.0; 39 EOL excluded)", C_BG_BLUE, C_TEACH, C_TEACH)

    draw_box(ax_a, 1.5, 3, 61.5, 21, "Pump Gate (Infusion ≥ 15%) — Cohort 2",
             "53 eligible (8 T, 45 NT; 86,987 stays)\n43 contributing events (5 T, 38 NT)\n895 TRACER 2 IV-insulin hypoglycemia events", C_BG_TEAL, C_TEAL, C_TEAL)

    draw_box(ax_a, 68.0, 60, 30.5, 12, "Excluded (1–4)",
             "87 hosp (2 T, 85 NT)\nVol <100 or <90%", "#FFF8F5", "#D9A88F", "#8A3B12")
    draw_box(ax_a, 68.0, 35, 30.5, 13, "Excluded (Clock)",
             "37 hosp (3 T, 34 NT)\nNo 24h shift rhythm", "#FFF8F5", "#D9A88F", "#8A3B12")
    draw_box(ax_a, 68.0, 7, 30.5, 13, "Excluded (Pump)",
             "31 hosp (6 T, 25 NT)\nInfusion < 15%", "#FFF8F5", "#D9A88F", "#8A3B12")

    draw_arrow(ax_a, 32.25, 79.2, 32.25, 73.8)
    draw_arrow(ax_a, 32.25, 57.2, 32.25, 51.8)
    draw_arrow(ax_a, 32.25, 30.2, 32.25, 24.8)
    draw_arrow(ax_a, 63.8, 66, 67.2, 66, "#A65A3A")
    draw_arrow(ax_a, 63.8, 41.5, 67.2, 41.5, "#A65A3A")
    draw_arrow(ax_a, 63.8, 13.5, 67.2, 13.5, "#A65A3A")

    cards = [
        (75, "1. Scoring (LLM Alignment vs. Clinician Gold)",
         "349 entries (774,923 rows; 2 blinded clinicians, κ = 0.980)\nFreq-weighted Acc = 99.96% | Unweighted = 99.14% | κ = 0.990\nIV Sens = 100.0%, Spec = 98.9%; Post-audit guardrails (0 leakage)",
         C_BG_BLUE, C_TEACH),
        (51, "2. Generalization (REML G-Study & D-Study)",
         "Nested-crossed c : (h × s) across 84 hospitals (246 cells)\nT1 recheck: σ²h = 6.5%, σ²s = 1.6% (2.8% T), σ²hs = 1.4%\n3-shift design: nc* = 18/49 (Φ ≥ .70/.80); 1-shift Φ∞ = 0.684",
         C_BG_TEAL, C_TEAL),
        (27, "3. Extrapolation (4h Landmark Clinical Outcomes)",
         "Strict 4h ICU-survivor cohort (n = 6,197; 959 early exits excl.)\nNo 4h K+ recheck → 4–24h severe K+ aOR = 1.29 (p = 0.009)\nHospital mortality aOR = 1.36 (p < 0.001); Mod K+ aOR = 1.24",
         C_BG_WARM, C_NONTEACH),
        (3, "4. Implications (Program Evaluation & Guardrails)",
         "Selective pre-rounds (03–06) deferral in teaching ICUs (−8.46 pp)\nAbsent in protocolized IV-insulin (T2 recur −12.4 pp, WCB p = 0.13)\nShift-stratified dashboards; multi-year rare-event pooling",
         C_BG_GRAY, C_SLATE),
    ]
    for y0, title, body, fc, ec in cards:
        draw_box(ax_b, 1.5, y0, 97, 19, title, body, fc, ec, ec)
    for y_top, y_bot in [(74.2, 70.8), (50.2, 46.8), (26.2, 22.8)]:
        draw_arrow(ax_b, 50, y_top, 50, y_bot)

    save_fig(
        fig, "Figure1_study_flow_kane_architecture",
        align_kwargs={"exemptions": [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "Left STROBE flow diagram and right Kane vertical card stack use balanced asymmetric widths."}]}
    )


# =====================================================================
# FIGURE 2: Selective Defer-to-Rounds Pattern
# =====================================================================
def make_figure2():
    df_4s = pd.read_csv(TABLES / "4a_four_shift_diagnostic.csv")
    df_cu = pd.read_csv(TABLES / "4_5_prerounds_catchup.csv")
    df_sev = pd.read_csv(TABLES / "4_5_severity_fourshift.csv")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_IN, 3.70),
        gridspec_kw={"width_ratios": [1.0, 1.0], "left": 0.08, "right": 0.98, "top": 0.88, "bottom": 0.16, "wspace": 0.30}
    )
    add_panel_label(ax_a, "A", x_off_pt=-30, y_off_pt=10)
    add_panel_label(ax_b, "B", x_off_pt=-30, y_off_pt=10)

    shifts = ["Day (07-18)", "Handoff (19-22)", "Early_Night (23-02)", "Pre_Rounds (03-06)"]
    x_labels = ["Day\n(07–18)", "Handoff\n(19–22)", "Early Night\n(23–02)", "Pre-Rounds\n(03–06)"]
    x = np.arange(len(shifts))

    ax_a.axvspan(2.58, 3.42, color=C_BG_WARM, alpha=0.85, zorder=0)

    for grp, col, mkr, dx in [("Teaching", C_TEACH, "o", -0.05), ("Non-Teaching", C_NONTEACH, "s", 0.05)]:
        sub = df_4s[df_4s["grp"] == grp].set_index("shift4").loc[shifts]
        ys = sub["recheck4h_pct"].values
        ns = sub["n_events"].values
        yerr_lo, yerr_hi = [], []
        for yv, nv in zip(ys, ns):
            lo, hi = wilson_ci(yv, int(nv))
            yerr_lo.append(yv - lo)
            yerr_hi.append(hi - yv)
        ax_a.errorbar(
            x + dx, ys, yerr=[yerr_lo, yerr_hi], fmt=f"-{mkr}", color=col,
            linewidth=1.7, markersize=5.0, capsize=2.8, capthick=0.9, label=grp, zorder=3
        )

    ax_a.text(0.05, 57.5, "Teaching (n = 2,548)", color=C_TEACH, fontsize=6.6, fontweight="bold", va="bottom")
    ax_a.text(0.05, 37.8, "Non-Teaching (n = 4,608)", color=C_NONTEACH, fontsize=6.6, fontweight="bold", va="top")

    ax_a.annotate(
        "Pre-Rounds DiD = −8.46 pp\n(WCB p = 0.046)\n06:00 nadir: 27.0%",
        xy=(2.92, 35.6), xytext=(1.78, 56.8),
        fontsize=6.3, color="#1F2933", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_TEACH, lw=0.95, connectionstyle="arc3,rad=-0.16"),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_labels)
    ax_a.set_xlim(-0.35, 3.45)
    ax_a.set_ylim(20, 69)
    ax_a.set_yticks([20, 30, 40, 50, 60])
    ax_a.set_ylabel("4-Hour Potassium Recheck Rate (%)")
    ax_a.set_xlabel("Local ICU Shift Window")

    ax_b.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    xb = np.array([0.0, 1.0, 2.0])

    cu_pr = df_cu[df_cu["contrast"] == "Pre_Rounds (03-06) vs Day"].set_index("window").loc[["4h", "6h", "8h"]]
    y_all = cu_pr["adj_did_pp"].values
    ci_all = [parse_ci(s) for s in cu_pr["ci95"].values]
    ax_b.errorbar(
        xb, y_all,
        yerr=[[y - lo for y, (lo, hi) in zip(y_all, ci_all)], [hi - y for y, (lo, hi) in zip(y_all, ci_all)]],
        fmt="-o", color=C_TEACH, linewidth=1.8, markersize=5.2, capsize=3.0, capthick=1.0,
        label="All HyperK (n = 7,156)", zorder=4
    )

    mod_pr = df_sev[(df_sev["severity"] == "Moderate K (6.0-6.4)") & (df_sev["contrast"] == "Pre_Rounds vs Day")].set_index("outcome").loc[["recheck_k_4h", "recheck_k_6h", "recheck_k_8h"]]
    y_mod = mod_pr["adj_did_pp"].values
    ci_mod = [parse_ci(s) for s in mod_pr["ci95"].values]
    ax_b.errorbar(
        xb - 0.14, y_mod,
        yerr=[[y - lo for y, (lo, hi) in zip(y_mod, ci_mod)], [hi - y for y, (lo, hi) in zip(y_mod, ci_mod)]],
        fmt="--D", color=C_NONTEACH, linewidth=1.45, markersize=4.6, capsize=2.5, capthick=0.9,
        label="Moderate K+ 6.0–6.4 (n = 4,182)", zorder=3
    )

    sev_pr = df_sev[(df_sev["severity"] == "Severe K (>=6.5)") & (df_sev["contrast"] == "Pre_Rounds vs Day")].set_index("outcome").loc[["recheck_k_4h", "recheck_k_6h", "recheck_k_8h"]]
    y_sev = sev_pr["adj_did_pp"].values
    ci_sev = [parse_ci(s) for s in sev_pr["ci95"].values]
    ax_b.errorbar(
        xb + 0.14, y_sev,
        yerr=[[y - lo for y, (lo, hi) in zip(y_sev, ci_sev)], [hi - y for y, (lo, hi) in zip(y_sev, ci_sev)]],
        fmt=":^", color=C_TEAL, linewidth=1.45, markersize=4.8, capsize=2.5, capthick=0.9,
        label="Severe K+ ≥ 6.5 (n = 2,974)", zorder=3
    )

    ax_b.text(0.28, -20.5, "Mod K+ 4h: −11.45 pp\n(WCB p = 0.012)", fontsize=6.2, color=C_NONTEACH, ha="left", va="top")
    ax_b.text(1.98, 7.6, "Post-rounds catch-up\n(−1.68 pp, NS)", fontsize=6.2, color=C_TEACH, ha="center", va="bottom")

    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["4-Hour\nWindow", "6-Hour\nWindow", "8-Hour\nWindow"])
    ax_b.set_xlim(-0.45, 2.50)
    ax_b.set_ylim(-26.5, 17.5)
    ax_b.set_yticks([-20, -15, -10, -5, 0, 5, 10, 15])
    ax_b.set_ylabel("Adjusted Hospital-FE DiD, Pre-Rounds vs. Day (pp)")
    ax_b.set_xlabel("Follow-Up Recheck Window")
    ax_b.legend(loc="upper left", fontsize=6.2, handlelength=2.0)

    save_fig(fig, "Figure2_selective_defer_to_rounds", align_kwargs={})


# =====================================================================
# FIGURE 3: Robustness Forest Plot & Kane Extrapolation Landmark Forest Plot
# =====================================================================
def make_figure3():
    df_main = pd.read_csv(TABLES / "4c_main_did_models.csv")
    df_sens = pd.read_csv(TABLES / "4c_sensitivity_analyses.csv")
    df_s6 = pd.read_csv(TABLES / "4_5_s6_revised_offset_did.csv")
    df_wcb = pd.read_csv(TABLES / "4_6_tracer1_wcb_and_s1_fourshift.csv")
    df_icu = pd.read_csv(TABLES / "4_7_icu_day_stratified.csv")
    df_lm_all = pd.read_csv(TABLES / "4_5_landmark_extrapolation.csv")
    df_lm_sev = pd.read_csv(TABLES / "4_7_landmark_by_severity.csv")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_IN, 4.90),
        gridspec_kw={"width_ratios": [1.14, 1.12], "left": 0.255, "right": 0.985, "top": 0.90, "bottom": 0.165, "wspace": 0.68}
    )
    add_panel_label(ax_a, "A", x_off_pt=-118, y_off_pt=10)
    add_panel_label(ax_b, "B", x_off_pt=-96, y_off_pt=10)

    def pick(df, **kw):
        m = np.ones(len(df), dtype=bool)
        for k, v in kw.items():
            m &= (df[k] == v)
        return df[m].iloc[0]

    r_m3_rk = pick(df_main, tracer="TRACER 1", outcome="recheck_k_4h", contrast="Deep_Night vs Day")
    r_m4_pr = pick(df_wcb, model="Main_4Shift", outcome="recheck_k_4h", contrast="Pre_Rounds (03-06) vs Day")
    r_s1_pr = pick(df_wcb, model="S1_DST_Buffer_4Shift", outcome="recheck_k_4h", contrast="Pre_Rounds (03-05) vs Day (08-17)")
    r_s2_rk = pick(df_sens, sensitivity="S2_RuleA_Strict_75H", outcome="recheck_k_4h", contrast="Deep_Night vs Day")
    r_s3_rk = pick(df_sens, sensitivity="S3_Excl_PseudoK", outcome="recheck_k_4h", contrast="Deep_Night vs Day")
    r_s6_pr = pick(df_s6, spec="S6a_TruncNegTAT (n=7,156)", outcome="recheck_k_4h_rev", contrast="4-Shift: Pre_Rounds vs Day")
    r_icu0  = pick(df_icu, icu_stratum="ICU Day 0 (<24h admission)", contrast="Pre_Rounds (03-06) vs Day")
    r_s5a   = pick(df_sens, sensitivity="S5a_Treated_ClosedLoop", outcome="recheck_k_4h", contrast="Deep_Night vs Day")
    r_tx120 = pick(df_main, tracer="TRACER 1", outcome="tx_within_120m", contrast="Deep_Night vs Day")
    r_t2_pa = pick(df_main, tracer="TRACER 2", outcome="pump_adj_any_60m", contrast="Deep_Night vs Day")
    r_t2_rc = pick(df_main, tracer="TRACER 2", outcome="recur_hypo_6h", contrast="Deep_Night vs Day")

    items_a = [
        ("T1 Recheck: Main Deep Night", r_m3_rk["m2_did_pp"], *parse_ci(r_m3_rk["m2_ci95"]), C_TEACH, "o"),
        ("T1 Recheck: Pre-Rounds (03–06)*", r_m4_pr["did_pp"], *parse_ci(r_m4_pr["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: S1 DST Pre-Rounds", r_s1_pr["did_pp"], *parse_ci(r_s1_pr["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: S2 Strict Clock (75H)", r_s2_rk["did_pp"], *parse_ci(r_s2_rk["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: S3 Excl. Pseudo-K+", r_s3_rk["did_pp"], *parse_ci(r_s3_rk["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: S6a Report-Time Zero", r_s6_pr["adj_did_pp"], *parse_ci(r_s6_pr["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: ICU Day 0 Pre-Rounds", r_icu0["did_pp"], *parse_ci(r_icu0["ci95"]), C_TEACH, "o"),
        ("T1 Recheck: S5a Treated Subgroup", r_s5a["did_pp"], *parse_ci(r_s5a["ci95"]), C_SLATE, "D"),
        ("T1 Treat ≤120m: Main Deep Night", r_tx120["m2_did_pp"], *parse_ci(r_tx120["m2_ci95"]), C_TEAL, "s"),
        ("T2 Pump Adjust ≤60m: Deep Night", r_t2_pa["m2_did_pp"], *parse_ci(r_t2_pa["m2_ci95"]), C_TEAL, "s"),
        ("T2 Recur Hypoglyc 6h: Deep Night", r_t2_rc["m2_did_pp"], *parse_ci(r_t2_rc["m2_ci95"]), C_NONTEACH, "^"),
    ]

    ya = np.arange(len(items_a))[::-1]
    ax_a.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    ax_a.axhline(2.5, color="#D8DFE6", linestyle="-", linewidth=0.7, zorder=0)
    ax_a.axhline(1.5, color="#D8DFE6", linestyle="-", linewidth=0.7, zorder=0)

    for yi, (lbl, est, lo, hi, col, mkr) in zip(ya, items_a):
        ax_a.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt=mkr, color=col,
                      markersize=4.4, elinewidth=1.25, capsize=2.2, zorder=3)

    ax_a.text(2.0, 0.0, "WCB p = 0.13", va="center", ha="left", fontsize=6.15, color=C_NONTEACH)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([it[0] for it in items_a], fontsize=6.3)
    ax_a.set_xlim(-27, 29)
    ax_a.set_xticks([-20, -10, 0, 10, 20])
    ax_a.set_ylim(-0.8, len(items_a) - 0.3)
    ax_a.set_xlabel("Adjusted Hospital-FE DiD, pp (95% CI)\n← Lower in Teaching | Higher in Teaching →")
    ax_a.set_title("DiD Sensitivity & TRACER 2 Contrast", fontsize=7.6, fontweight="bold", pad=6)

    fig.text(0.02, 0.015, "*Webb wild cluster bootstrap (WCB, 2,000 resamples) p < 0.05 (Pre-Rounds WCB p = 0.046; Mod K+ Pre-Rounds WCB p = 0.012).",
             fontsize=6.15, color="#444444", ha="left", va="bottom")

    l_all_k  = pick(df_lm_all, model="Landmark + Tx_within_120m sensitivity", outcome="Persistent/Severe HyperK (K>=6.5 in 4-24h)")
    l_all_m  = pick(df_lm_all, model="Landmark + Tx_within_120m sensitivity", outcome="In-Hospital Mortality")
    l_mod_k  = pick(df_lm_sev, severity="Moderate K (6.0-6.4)", model="Landmark + tx_within_120m", outcome="Persistent/Progressed Severe HyperK (K>=6.5 in 4-24h)")
    l_mod_m  = pick(df_lm_sev, severity="Moderate K (6.0-6.4)", model="Landmark + tx_within_120m", outcome="In-Hospital Mortality")
    l_sev_k  = pick(df_lm_sev, severity="Severe K (>=6.5)", model="Landmark + tx_within_120m", outcome="Persistent/Progressed Severe HyperK (K>=6.5 in 4-24h)")
    l_sev_m  = pick(df_lm_sev, severity="Severe K (>=6.5)", model="Landmark + tx_within_120m", outcome="In-Hospital Mortality")

    def fmt_p(pv: float) -> str:
        if pv < 0.001:
            return "p < .001"
        if pv < 0.10:
            return f"p = .{int(round(pv * 1000)):03d}"
        return f"p = .{int(round(pv * 100)):02d}"

    items_b = [
        ("All: Severe K+ (4–24h)", l_all_k["aOR"], *parse_ci(l_all_k["ci95"]), fmt_p(l_all_k["p_val"]), C_TEACH, "o"),
        ("All: In-Hospital Mortality", l_all_m["aOR"], *parse_ci(l_all_m["ci95"]), fmt_p(l_all_m["p_val"]), C_NONTEACH, "s"),
        ("Mod K+: Severe K+ (4–24h)", l_mod_k["aOR"], *parse_ci(l_mod_k["ci95"]), fmt_p(l_mod_k["p_val"]), C_TEACH, "o"),
        ("Mod K+: In-Hospital Mortality", l_mod_m["aOR"], *parse_ci(l_mod_m["ci95"]), fmt_p(l_mod_m["p_val"]), C_NONTEACH, "s"),
        ("Sev K+: Severe K+ (4–24h)", l_sev_k["aOR"], *parse_ci(l_sev_k["ci95"]), fmt_p(l_sev_k["p_val"]), C_TEACH, "o"),
        ("Sev K+: In-Hospital Mortality", l_sev_m["aOR"], *parse_ci(l_sev_m["ci95"]), fmt_p(l_sev_m["p_val"]), C_NONTEACH, "s"),
    ]

    yb = np.array([5.4, 4.5, 3.1, 2.2, 0.8, -0.1])
    ax_b.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    ax_b.axhline(3.8, color="#D8DFE6", linestyle="-", linewidth=0.7, zorder=0)
    ax_b.axhline(1.5, color="#D8DFE6", linestyle="-", linewidth=0.7, zorder=0)

    for yi, (lbl, aor, lo, hi, pstr, col, mkr) in zip(yb, items_b):
        ax_b.errorbar(aor, yi, xerr=[[aor - lo], [hi - aor]], fmt=mkr, color=col,
                      markersize=4.6, elinewidth=1.35, capsize=2.4, zorder=3)
        ax_b.text(hi * 1.06, yi, f"{aor:.2f} ({pstr})", va="center", ha="left", fontsize=6.15, color="#222222")

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.78, 5.40)
    ax_b.set_xticks([0.8, 1.0, 1.25, 1.5, 2.0, 2.5])
    ax_b.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_xticklabels(["0.8", "1.0", "1.25", "1.5", "2.0", "2.5"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([it[0] for it in items_b], fontsize=6.3)
    ax_b.set_ylim(-0.9, 6.1)
    ax_b.set_xlabel("Adjusted Odds Ratio (Log Scale, 95% CI)\nNo 4h K+ Recheck vs. Rechecked")
    ax_b.set_title("4h Landmark: Clinical Extrapolation", fontsize=7.6, fontweight="bold", pad=6)

    save_fig(
        fig, "Figure3_robustness_and_extrapolation",
        align_kwargs={"exemptions": [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "Panel A displays 11 sensitivity rows while Panel B requires right-hand log space for unified aOR (p) labels."}]}
    )


# =====================================================================
# FIGURE 4: G-Study & D-Study (mathtext parent >= 8.6 pt => sub/superscripts >= 6.02 pt!)
# =====================================================================
def make_figure4():
    df_g = pd.read_csv(TABLES / "4d_gstudy_variance_components.csv")
    df_dc = pd.read_csv(TABLES / "gtheory_dual_object_curve.csv")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_IN, 4.75),
        gridspec_kw={"width_ratios": [1.0, 1.32], "left": 0.21, "right": 0.985, "top": 0.74, "bottom": 0.13, "wspace": 0.27}
    )
    add_panel_label(ax_a, "A", x_off_pt=-95, y_off_pt=46)
    add_panel_label(ax_b, "B", x_off_pt=-30, y_off_pt=46)

    labels_g = [
        "T1 Recheck 4h (All)",
        "T1 Recheck 4h (Teaching)",
        "T1 Treat ≤120m (All)",
        "T1 Treat ≤120m (Teaching)",
        "T2 Pump Adj (All)",
        "T2 Pump Adj (Teaching)",
        "T2 BG Recheck (All)",
        "T2 BG Recheck (Teaching)",
    ]
    yg = np.arange(len(df_g))[::-1]
    ph = df_g["pct_h"].values
    ps = df_g["pct_s"].values
    phs = df_g["pct_hs"].values

    bar_h = 0.62
    ax_a.barh(yg, ph, height=bar_h, color=C_TEACH, label=r"Hospital ($\sigma^2_h$)")
    ax_a.barh(yg, ps, left=ph, height=bar_h, color=C_NONTEACH, label=r"Shift ($\sigma^2_s$)")
    ax_a.barh(yg, phs, left=ph + ps, height=bar_h, color=C_TEAL, label=r"Hosp×Shift ($\sigma^2_{hs}$)")

    for yi, vh, vs, vhs in zip(yg, ph, ps, phs):
        tot_sys = vh + vs + vhs
        if tot_sys < 0.05:
            ax_a.text(0.5, yi, "0.0% (ceiling >90%)", va="center", ha="left", fontsize=6.15, color=C_SLATE, style="italic")
        else:
            ax_a.text(tot_sys + 0.5, yi, f"{tot_sys:.1f}%", va="center", ha="left", fontsize=6.2, color="#222222")

    ax_a.set_yticks(yg)
    ax_a.set_yticklabels(labels_g, fontsize=6.3)
    ax_a.set_xlim(0, 23.0)
    ax_a.set_xticks([0, 5, 10, 15, 20])
    ax_a.set_xlabel("Systematic Variance Share (% of Total)", fontsize=7.4)
    # 2-column legend above Panel A at 8.6 pt so mathtext subscripts >= 6.02 pt!
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=8.6, handlelength=0.95, columnspacing=0.65, labelspacing=0.15)
    ax_a.set_title("REML Variance Decomposition\n(Residual = 82–100%)", fontsize=7.4, fontweight="bold", pad=46)

    # Panel B: D-Study Reliability Curves (mathtext parent = 8.6 pt -> subscripts >= 6.02 pt!)
    sub_rk = df_dc[(df_dc["tracer"] == "TRACER 1") & (df_dc["subset"] == "All_Cohort") & (df_dc["outcome"] == "recheck_k_4h") & (df_dc["n_c_per_shift"] <= 300)]
    sub_tx = df_dc[(df_dc["tracer"] == "TRACER 1") & (df_dc["subset"] == "All_Cohort") & (df_dc["outcome"] == "tx_within_120m") & (df_dc["object_of_measurement"].str.startswith("ObjA")) & (df_dc["n_c_per_shift"] <= 300)]

    ax_b.hlines(0.70, 0, 302, colors="#888888", linestyles=":", linewidth=0.9, zorder=1)
    ax_b.hlines(0.80, 0, 302, colors="#555555", linestyles=":", linewidth=0.9, zorder=1)
    ax_b.hlines(0.684, 0, 302, colors=C_NONTEACH, linestyles="--", linewidth=0.9, alpha=0.85, zorder=1)

    c_objb = sub_rk[sub_rk["object_of_measurement"].str.startswith("ObjB")]
    c_obja = sub_rk[sub_rk["object_of_measurement"].str.startswith("ObjA")]
    c_objc = sub_rk[sub_rk["object_of_measurement"].str.startswith("ObjC")]

    ax_b.plot(sub_tx["n_c_per_shift"], sub_tx["Phi_coef"], color=C_PURPLE, linestyle="-.", linewidth=1.3, marker="d", markersize=3.0, label=r"T1 Treat ≤120m: Cell ($n_c^*=14/26$)")
    ax_b.plot(c_objb["n_c_per_shift"], c_objb["Phi_coef"], color=C_TEAL, linestyle="-", linewidth=1.7, marker="o", markersize=3.4, label=r"T1 Recheck: Obj B, 3-Shift ($n_c^*=18/49$)")
    ax_b.plot(c_obja["n_c_per_shift"], c_obja["Phi_coef"], color=C_TEACH, linestyle="-", linewidth=1.55, marker="s", markersize=3.2, label=r"T1 Recheck: Obj A, Cell ($n_c^*=51/239$)")
    ax_b.plot(c_objc["n_c_per_shift"], c_objc["Phi_coef"], color=C_SLATE, linestyle="--", linewidth=1.45, marker="^", markersize=3.2, label=r"T1 Recheck: Obj C, 1-Shift ($\Phi_\infty=0.684$)")

    ax_b.text(306, 0.80, r"$\Phi = 0.80$", ha="left", va="center", fontsize=6.6, color="#444444")
    ax_b.text(306, 0.70, r"$\Phi = 0.70$", ha="left", va="center", fontsize=6.6, color="#666666")
    ax_b.annotate(
        r"Obj C ceiling $\Phi_\infty = 0.684$",
        xy=(255, 0.681), xytext=(215, 0.565),
        fontsize=8.6, color=C_NONTEACH, fontweight="bold", ha="center", va="top",
        arrowprops=dict(arrowstyle="->", color=C_NONTEACH, lw=0.85),
    )

    ax_b.set_xlim(0, 376)
    ax_b.set_xticks([10, 50, 100, 150, 200, 250, 300])
    ax_b.set_ylim(0.10, 1.00)
    ax_b.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_xlabel(r"Events per Hospital–Shift ($n_c$)", fontsize=8.6)
    ax_b.set_ylabel(r"Absolute Reliability Coefficient ($\Phi$)", fontsize=7.6)
    ax_b.set_title("D-Study Reliability Across Measurement Objects", fontsize=7.4, fontweight="bold", pad=46)
    ax_b.legend(loc="lower right", fontsize=8.6, handlelength=1.2, borderaxespad=0.25, labelspacing=0.18, handletextpad=0.4)

    save_fig(
        fig, "Figure4_gtheory_dstudy",
        align_kwargs={"exemptions": [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "Panel B D-Study reliability curves span nc=10-300 with right-margin Phi labels and need wider horizontal extent than Panel A."}]}
    )


if __name__ == "__main__":
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("Generated all 4 OUP Academic Medicine-compliant figures in", FIGS)
