"""
audit/eval_kane_scoring.py
Evaluate LLM medication/infusion vocabulary alignment against clinician gold standard
(Kane Scoring validity framework). Zero patient-level data; vocabulary-level aggregates only.
"""
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

GOLD_PATH = Path(str(Path(__file__).resolve().parents[1] / "outputs" / "clinician_gold_standard_final.csv"))
KEY_PATH = Path(str(Path(__file__).resolve().parents[1] / "outputs" / "clinician_audit_key.csv"))
OUT_MD = Path(str(Path(__file__).resolve().parents[1] / "outputs" / "kane_scoring_metrics.md"))

N_BOOT = 5000
SEED = 42


def to_iv_bin(val: str) -> int:
    s = (val or "").strip().lower()
    return 1 if s in ("1", "true", "yes") else 0


def cohens_kappa(y_true, y_pred) -> float:
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct_true = Counter(y_true)
    ct_pred = Counter(y_pred)
    labels = set(ct_true) | set(ct_pred)
    pe = sum((ct_true[k] / n) * (ct_pred[k] / n) for k in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def prf_for_class(y_true, y_pred, target_set):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a in target_set and b in target_set)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a not in target_set and b in target_set)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a in target_set and b not in target_set)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1, tp + fn, tp, fp, fn


def macro_weighted_f1(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    supports = []
    for lbl in labels:
        _, _, f1, sup, _, _, _ = prf_for_class(y_true, y_pred, {lbl})
        f1s.append(f1)
        supports.append(sup)
    macro_f1 = sum(f1s) / len(labels) if labels else 0.0
    tot_sup = sum(supports)
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / tot_sup if tot_sup > 0 else 0.0
    return macro_f1, weighted_f1


def bootstrap_ci(items, stat_fn, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    n = len(items)
    vals = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(sample)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return lo, hi


def binary_metrics(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    kap = cohens_kappa(y_true, y_pred)
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acc": acc, "sens": sens, "spec": spec, "ppv": ppv, "npv": npv, "kappa": kap
    }


def main():
    with open(GOLD_PATH, encoding="utf-8-sig", newline="") as fg:
        gold_map = {r["audit_id"]: r for r in csv.DictReader(fg)}
    with open(KEY_PATH, encoding="utf-8-sig", newline="") as fk:
        key_map = {r["audit_id"]: r for r in csv.DictReader(fk)}

    assert set(gold_map) == set(key_map), "audit_id mismatch between gold and key!"

    rows = []
    for aid in sorted(gold_map):
        g = gold_map[aid]
        k = key_map[aid]
        rows.append({
            "audit_id": aid,
            "stratum": k["stratum"],
            "freq_rows": int(k["freq_rows"]),
            "source_table": k["source_table"],
            "row_id": int(k["row_id"]),
            "drugname_raw": k["drugname_raw"],
            "dosage_raw": k["dosage_raw"],
            "route_raw": k["route_raw"],
            "llm_code": k["llm_concept_code"].strip(),
            "gold_code": g["gold_concept_code"].strip(),
            "llm_is_iv_raw": k["llm_is_iv"].strip() if k["llm_is_iv"].strip() != "" else "null",
            "llm_is_iv": to_iv_bin(k["llm_is_iv"]),
            "gold_is_iv": to_iv_bin(g["gold_is_iv"]),
            "gold_is_iv_3level": g["gold_is_iv_3level"].strip(),
            "r1_code": g["r1_concept_code"].strip(),
            "r2_code": g["r2_concept_code"].strip(),
            "adjudication_status": g["adjudication_status"].strip(),
            "adjudication_rationale": g["adjudication_rationale"].strip(),
            "llm_note": k["llm_normalization_note"].strip(),
        })

    n = len(rows)
    y_true = [r["gold_code"] for r in rows]
    y_pred = [r["llm_code"] for r in rows]
    weights = [r["freq_rows"] for r in rows]

    # Inter-rater agreement (R1 vs R2)
    r1_r2_acc = sum(1 for r in rows if r["r1_code"] == r["r2_code"]) / n
    r1_r2_kap = cohens_kappa([r["r1_code"] for r in rows], [r["r2_code"] for r in rows])

    # 1. Concept code overall metrics + 5000 Bootstrap 95% CI
    unw_acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    macro_f1, weighted_f1 = macro_weighted_f1(y_true, y_pred)
    kappa = cohens_kappa(y_true, y_pred)
    tot_w = sum(weights)
    corr_w = sum(w for a, b, w in zip(y_true, y_pred, weights) if a == b)
    fw_acc = corr_w / tot_w if tot_w else 0.0

    ci_unw_acc = bootstrap_ci(rows, lambda s: sum(1 for r in s if r["gold_code"] == r["llm_code"]) / len(s))
    ci_macro_f1 = bootstrap_ci(rows, lambda s: macro_weighted_f1([r["gold_code"] for r in s], [r["llm_code"] for r in s])[0])
    ci_weighted_f1 = bootstrap_ci(rows, lambda s: macro_weighted_f1([r["gold_code"] for r in s], [r["llm_code"] for r in s])[1])
    ci_kappa = bootstrap_ci(rows, lambda s: cohens_kappa([r["gold_code"] for r in s], [r["llm_code"] for r in s]))
    ci_fw_acc = bootstrap_ci(rows, lambda s: sum(r["freq_rows"] for r in s if r["gold_code"] == r["llm_code"]) / sum(r["freq_rows"] for r in s))

    # Stratified by stratum & source_table
    strata_order = ["S1_high_freq_90pct", "S2_long_tail_100", "S2_ambiguous_50"]
    stratum_stats = []
    for st in strata_order:
        sub = [r for r in rows if r["stratum"] == st]
        c_unw = sum(1 for r in sub if r["gold_code"] == r["llm_code"])
        sw = sum(r["freq_rows"] for r in sub)
        cw = sum(r["freq_rows"] for r in sub if r["gold_code"] == r["llm_code"])
        stratum_stats.append((st, len(sub), c_unw, c_unw / len(sub), cw, sw, cw / sw if sw else 0.0))

    table_stats = []
    for tb in ["medication", "infusiondrug"]:
        sub = [r for r in rows if r["source_table"] == tb]
        c_unw = sum(1 for r in sub if r["gold_code"] == r["llm_code"])
        sw = sum(r["freq_rows"] for r in sub)
        cw = sum(r["freq_rows"] for r in sub if r["gold_code"] == r["llm_code"])
        table_stats.append((tb, len(sub), c_unw, c_unw / len(sub), cw, sw, cw / sw if sw else 0.0))

    # Core clinical classes
    core_classes = [
        ("CALCIUM_GLUCONATE/CHLORIDE (combined)", {"CALCIUM_GLUCONATE", "CALCIUM_CHLORIDE"}),
        ("  - CALCIUM_GLUCONATE", {"CALCIUM_GLUCONATE"}),
        ("  - CALCIUM_CHLORIDE", {"CALCIUM_CHLORIDE"}),
        ("INSULIN_REGULAR", {"INSULIN_REGULAR"}),
        ("INSULIN_OTHER", {"INSULIN_OTHER"}),
        ("ALBUTEROL", {"ALBUTEROL"}),
        ("DEXTROSE_D50", {"DEXTROSE_D50"}),
        ("NOT_TARGET", {"NOT_TARGET"}),
    ]
    other_classes = sorted((set(y_true) | set(y_pred)) - {
        "CALCIUM_GLUCONATE", "CALCIUM_CHLORIDE", "INSULIN_REGULAR",
        "INSULIN_OTHER", "ALBUTEROL", "DEXTROSE_D50", "NOT_TARGET"
    })
    all_class_rows = core_classes + [(c, {c}) for c in other_classes]

    # 2. IV route metrics (full sample & target-only excluding gold NOT_TARGET)
    iv_full = binary_metrics([r["gold_is_iv"] for r in rows], [r["llm_is_iv"] for r in rows])
    iv_full_kap_ci = bootstrap_ci(rows, lambda s: cohens_kappa([r["gold_is_iv"] for r in s], [r["llm_is_iv"] for r in s]))
    iv_full_fw = sum(r["freq_rows"] for r in rows if r["gold_is_iv"] == r["llm_is_iv"]) / tot_w

    target_rows = [r for r in rows if r["gold_code"] != "NOT_TARGET"]
    iv_tgt = binary_metrics([r["gold_is_iv"] for r in target_rows], [r["llm_is_iv"] for r in target_rows])
    iv_tgt_kap_ci = bootstrap_ci(target_rows, lambda s: cohens_kappa([r["gold_is_iv"] for r in s], [r["llm_is_iv"] for r in s]))
    iv_tgt_fw = sum(r["freq_rows"] for r in target_rows if r["gold_is_iv"] == r["llm_is_iv"]) / sum(r["freq_rows"] for r in target_rows)

    # 3. Full discrepancy list
    discrepancies = [r for r in rows if (r["llm_code"] != r["gold_code"]) or (r["llm_is_iv"] != r["gold_is_iv"])]
    code_errs = [r for r in rows if r["llm_code"] != r["gold_code"]]
    iv_errs = [r for r in rows if r["llm_is_iv"] != r["gold_is_iv"]]

    # Build markdown report
    md = []
    md.append("# 大模型药物词表语义对齐 Kane Scoring 效度验证报告\n")
    md.append(f"- **金标准文件**：`audit/clinician_gold_standard_final.csv`（双临床医生独立盲审 + 仲裁定稿，n = {n} 词条；R1 vs. R2 初审一致率 = {r1_r2_acc*100:.2f}%，Cohen's κ = {r1_r2_kap:.4f}）")
    md.append(f"- **待测对齐结果**：`audit/clinician_audit_key.csv`（覆盖全库 `$EICU_PARQUET_DIR` 实际给药行数 **{tot_w:,}** 行）")
    md.append(f"- **置信区间方法**：{N_BOOT:,} 次非参数 Bootstrap（随机种子 {SEED}）\n")

    md.append("## 1. 概念码（`concept_code`）总体与分层效度指标\n")
    md.append("### 1.1 总体指标\n")
    md.append("| 指标 | 点估计 | 95% Bootstrap CI | 分子 / 分母 |")
    md.append("|---|---:|---|---|")
    md.append(f"| Unweighted Accuracy（349 词条） | **{unw_acc*100:.2f}%** | [{ci_unw_acc[0]*100:.2f}%, {ci_unw_acc[1]*100:.2f}%] | {sum(1 for a,b in zip(y_true,y_pred) if a==b)} / {n} |")
    md.append(f"| **Frequency-Weighted Accuracy（全库行数加权）** | **{fw_acc*100:.4f}%** | [{ci_fw_acc[0]*100:.4f}%, {ci_fw_acc[1]*100:.4f}%] | {corr_w:,} / {tot_w:,} |")
    md.append(f"| Macro-F1 | **{macro_f1:.4f}** | [{ci_macro_f1[0]:.4f}, {ci_macro_f1[1]:.4f}] | — |")
    md.append(f"| Weighted-F1 | **{weighted_f1:.4f}** | [{ci_weighted_f1[0]:.4f}, {ci_weighted_f1[1]:.4f}] | — |")
    md.append(f"| Cohen's Kappa (κ) | **{kappa:.4f}** | [{ci_kappa[0]:.4f}, {ci_kappa[1]:.4f}] | — |\n")

    md.append("### 1.2 分层准确率（按抽样层 & 源表）\n")
    md.append("| 维度 | 分层 | 词条数 (n) | 正确词条数 | Unweighted Acc | 正确行数 / 总行数 | Freq-Weighted Acc |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for st, cnt, c_unw, acc_u, cw, sw, acc_w in stratum_stats:
        md.append(f"| 抽样层 | `{st}` | {cnt} | {c_unw} | {acc_u*100:.2f}% | {cw:,} / {sw:,} | {acc_w*100:.4f}% |")
    for tb, cnt, c_unw, acc_u, cw, sw, acc_w in table_stats:
        md.append(f"| 源表 | `{tb}` | {cnt} | {c_unw} | {acc_u*100:.2f}% | {cw:,} / {sw:,} | {acc_w*100:.4f}% |")
    md.append("")

    md.append("### 1.3 核心临床类别（及全部类别）Precision / Recall / F1\n")
    md.append("| 类别 | Support (Gold) | TP | FP | FN | Precision | Recall | F1 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lbl, tset in all_class_rows:
        prec, rec, f1, sup, tp, fp, fn = prf_for_class(y_true, y_pred, tset)
        md.append(f"| `{lbl}` | {sup} | {tp} | {fp} | {fn} | {prec:.4f} | {rec:.4f} | {f1:.4f} |")
    md.append("")

    md.append("## 2. 静脉途径（`is_iv`）效度指标\n")
    md.append("*(统一二值口径：明确确认 IV = `1`；非 IV 或 `null/unconfirmed` = `0`)*\n")
    md.append("| 评估集 | n | TP / FP / FN / TN | Sensitivity | Specificity | PPV | NPV | Accuracy | Freq-Weighted Acc | Cohen's κ (95% CI) |")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    md.append(
        f"| 全样本 | {iv_full['n']} | {iv_full['tp']} / {iv_full['fp']} / {iv_full['fn']} / {iv_full['tn']} | "
        f"{iv_full['sens']*100:.2f}% | {iv_full['spec']*100:.2f}% | {iv_full['ppv']*100:.2f}% | {iv_full['npv']*100:.2f}% | "
        f"{iv_full['acc']*100:.2f}% | {iv_full_fw*100:.4f}% | {iv_full['kappa']:.4f} [{iv_full_kap_ci[0]:.4f}, {iv_full_kap_ci[1]:.4f}] |"
    )
    md.append(
        f"| 目标药子集（排除 Gold `NOT_TARGET`） | {iv_tgt['n']} | {iv_tgt['tp']} / {iv_tgt['fp']} / {iv_tgt['fn']} / {iv_tgt['tn']} | "
        f"{iv_tgt['sens']*100:.2f}% | {iv_tgt['spec']*100:.2f}% | {iv_tgt['ppv']*100:.2f}% | {iv_tgt['npv']*100:.2f}% | "
        f"{iv_tgt['acc']*100:.2f}% | {iv_tgt_fw*100:.4f}% | {iv_tgt['kappa']:.4f} [{iv_tgt_kap_ci[0]:.4f}, {iv_tgt_kap_ci[1]:.4f}] |"
    )
    md.append("")

    md.append("## 3. 错判全量清单与下游补丁评估\n")
    md.append(f"- 概念码不一致：**{len(code_errs)}** 条（合计全库频次 **{sum(r['freq_rows'] for r in code_errs):,}** 行，占抽样总行数 {sum(r['freq_rows'] for r in code_errs)*100/tot_w:.4f}%）")
    md.append(f"- `is_iv` 不一致：**{len(iv_errs)}** 条（合计全库频次 **{sum(r['freq_rows'] for r in iv_errs):,}** 行，占抽样总行数 {sum(r['freq_rows'] for r in iv_errs)*100/tot_w:.4f}%）")
    md.append(f"- 任一字段不一致（并集）：**{len(discrepancies)}** 条\n")

    md.append("| audit_id | 分层 | 源表 | row_id | 全库行数 | drugname_raw | route_raw | LLM 概念码 | Gold 概念码 | LLM is_iv | Gold is_iv | 差异/仲裁理由 |")
    md.append("|---|---|---|---:|---:|---|---|---|---|---|---|---|")
    for r in discrepancies:
        flag = []
        if r["llm_code"] != r["gold_code"]:
            flag.append("CODE")
        if r["llm_is_iv"] != r["gold_is_iv"]:
            flag.append("IV")
        reason = r["adjudication_rationale"] or r["adjudication_status"]
        md.append(
            f"| {r['audit_id']} | `{r['stratum']}` | `{r['source_table']}` | {r['row_id']} | {r['freq_rows']:,} | "
            f"`{r['drugname_raw']}` | `{r['route_raw']}` | `{r['llm_code']}` | `{r['gold_code']}` | "
            f"`{r['llm_is_iv_raw']}` ({r['llm_is_iv']}) | `{r['gold_is_iv_3level']}` ({r['gold_is_iv']}) | [{'+'.join(flag)}] {reason} |"
        )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
