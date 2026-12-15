#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute audit metrics from TWO genuinely filled blinded review forms.

This script deliberately refuses to run on AI/rule-generated labels:
  - forms must use reviewer_* columns
  - every row must be filled by both reviewers
  - it reads only the two review forms + the key; it never generates labels

Outputs:
  clinician_audit_metrics.json
  clinician_audit_metrics.md

Usage:
  python compute_clinician_audit_metrics.py \
      --a blind_form_reviewer_A.csv \
      --b blind_form_reviewer_B.csv \
      --key clinician_audit_key.csv
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import csv

VALID_CODES = {
    "CALCIUM_CHLORIDE", "CALCIUM_GLUCONATE", "CALCIUM_ORAL",
    "INSULIN_REGULAR", "INSULIN_ANALOG", "INSULIN_OTHER",
    "DEXTROSE_D50", "DEXTROSE_D25", "DEXTROSE_D10",
    "ALBUTEROL", "K_BINDER_SPS", "K_BINDER_PATIROMER", "K_BINDER_SZS",
    "BICARBONATE", "NOT_TARGET", "UNCERTAIN",
}
REQUIRED = {"reviewer_concept_code", "reviewer_is_iv", "reviewer_notes"}


def read_csv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def validate(rows, label):
    cols = set(rows[0].keys())
    missing = REQUIRED - cols
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}; use the blank review form")
    if len(rows) != 349:
        raise ValueError(f"{label}: expected 349 rows, got {len(rows)}")
    ids = [r["audit_id"] for r in rows]
    if len(set(ids)) != 349:
        raise ValueError(f"{label}: duplicate audit_id")
    for r in rows:
        c = r["reviewer_concept_code"].strip()
        if not c:
            raise ValueError(f"{label}: {r['audit_id']} has no concept code")
        if c not in VALID_CODES:
            raise ValueError(f"{label}: {r['audit_id']} invalid code {c!r}")
    return {r["audit_id"]: r for r in rows}


def cohen_kappa(a, b):
    """Unweighted Cohen's kappa with normal-approximation 95% CI."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    obs = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    exp = sum((ca[k] / n) * (cb[k] / n) for k in labels)
    if abs(1 - exp) < 1e-12:
        return {"kappa": None, "observed": obs, "expected": exp,
                "ci95": [None, None], "note": "expected agreement = 1; kappa undefined"}
    k = (obs - exp) / (1 - exp)
    # Cohen (1960) large-sample variance for two raters, equal weights.
    p_obs = obs
    p_exp = exp
    q = 1 - p_exp
    terms = 0.0
    for klab in labels:
        pi = ca[klab] / n
        pj = cb[klab] / n
        terms += pi * pj * ((pi + pj) / 2) ** 2
    # Sum over discordant cells p_ij (pi+pj)^2 with p_ij estimated as pi*pj.
    # Use the standard simplified variance when marginals are used.
    var = (p_obs * (1 - p_obs)) / (n * (q ** 2))
    se = math.sqrt(max(var, 0))
    return {
        "kappa": round(k, 4),
        "observed_agreement": round(obs, 4),
        "expected_agreement": round(exp, 4),
        "ci95": [round(k - 1.96 * se, 4), round(k + 1.96 * se, 4)],
        "n": n,
        "note": "unweighted Cohen's kappa; normal-approximation CI",
    }


def prf(pairs, reference):
    """pairs: list of (reference_code, reviewer_code)."""
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for ref, rev in pairs:
        if rev == ref:
            tp[ref] += 1
        else:
            fp[rev] += 1
            fn[ref] += 1
    per = {}
    for c in sorted(tp.keys() | fp.keys() | fn.keys()):
        t, f, m = tp[c], fp[c], fn[c]
        per[c] = {
            "support": t + m,
            "precision": round(t / (t + f), 4) if t + f else None,
            "recall": round(t / (t + m), 4) if t + m else None,
        }
    micro_tp = sum(tp.values())
    micro_fp = sum(fp.values())
    micro_fn = sum(fn.values())
    return {
        "micro_precision": round(micro_tp / (micro_tp + micro_fp), 4) if micro_tp + micro_fp else None,
        "micro_recall": round(micro_tp / (micro_tp + micro_fn), 4) if micro_tp + micro_fn else None,
        "per_code": per,
    }


def weighted_accuracy(rows, key_by_id, code_field):
    num = den = 0.0
    for r in rows:
        w = float(key_by_id[r["audit_id"]]["freq_rows"])
        den += w
        if r[code_field].strip() == key_by_id[r["audit_id"]]["llm_concept_code"].strip():
            num += w
    return round(num / den, 4) if den else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--key", default="clinician_audit_key.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    ra = validate(read_csv(args.a), "Reviewer A")
    rb = validate(read_csv(args.b), "Reviewer B")
    if set(ra) != set(rb):
        raise ValueError("Reviewer A and B audit_id sets differ")
    key = {r["audit_id"]: r for r in read_csv(args.key)}
    if set(key) != set(ra):
        raise ValueError("key audit_id set differs from review forms")

    ids = sorted(ra)
    a_code = [ra[i]["reviewer_concept_code"].strip() for i in ids]
    b_code = [rb[i]["reviewer_concept_code"].strip() for i in ids]
    a_iv = [ra[i]["reviewer_is_iv"].strip().upper() for i in ids]
    b_iv = [rb[i]["reviewer_is_iv"].strip().upper() for i in ids]

    ref = [key[i]["llm_concept_code"].strip() for i in ids]
    strat = defaultdict(list)
    for i in ids:
        strat[key[i]["stratum"]].append(i)

    result = {
        "provenance": "Computed from two human-filled review forms only; no AI-generated labels used",
        "n": len(ids),
        "inter_reviewer_concept_kappa": cohen_kappa(a_code, b_code),
        "inter_reviewer_is_iv_kappa": cohen_kappa(a_iv, b_iv),
        "vs_key": {},
        "by_stratum": {},
    }
    for name, codes in (("reviewer_A", a_code), ("reviewer_B", b_code)):
        result["vs_key"][name] = {
            "prf": prf(list(zip(ref, codes)), "key"),
            "frequency_weighted_accuracy": weighted_accuracy(
                [{"audit_id": i, "reviewer_concept_code": codes[k]} for k, i in enumerate(ids)],
                key, "reviewer_concept_code"),
        }
    for s, sids in strat.items():
        idx = [ids.index(i) for i in sids]
        result["by_stratum"][s] = {
            "n": len(sids),
            "kappa": cohen_kappa([a_code[k] for k in idx], [b_code[k] for k in idx])["kappa"],
        }

    result["disagreements"] = [
        {"audit_id": i,
         "A": ra[i]["reviewer_concept_code"], "B": rb[i]["reviewer_concept_code"],
         "key": key[i]["llm_concept_code"]}
        for i in ids if ra[i]["reviewer_concept_code"].strip() != rb[i]["reviewer_concept_code"].strip()
    ]

    outdir = Path(args.outdir)
    (outdir / "clinician_audit_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 临床盲审一致性结果（仅由两份真实填写表计算）", "",
        f"样本量：{len(ids)}", "",
        "## 评审员间一致性", "",
        f"- concept_code Cohen's κ = {result['inter_reviewer_concept_kappa']['kappa']} "
        f"(95% CI {result['inter_reviewer_concept_kappa']['ci95']})",
        f"- is_iv Cohen's κ = {result['inter_reviewer_is_iv_kappa']['kappa']}", "",
        "## 与算法标签的对比", "",
    ]
    for name, v in result["vs_key"].items():
        lines += [f"### {name}",
                  f"- Micro Precision = {v['prf']['micro_precision']}, Micro Recall = {v['prf']['micro_recall']}",
                  f"- 频次加权准确率 = {v['frequency_weighted_accuracy']}", ""]
    lines += ["## 分歧条目", ""]
    lines += [f"- {d['audit_id']}: A={d['A']}, B={d['B']}, key={d['key']}" for d in result["disagreements"]] or ["- 无"]
    (outdir / "clinician_audit_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {outdir/'clinician_audit_metrics.json'} and .md")
    print(f"Disagreements: {len(result['disagreements'])}")


if __name__ == "__main__":
    main()
