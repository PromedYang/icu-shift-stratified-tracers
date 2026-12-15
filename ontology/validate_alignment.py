"""
validate_alignment.py
校验语义对齐产物是否符合 output_schema.json 与 TASK.md 的硬性约束。

用法:
    python validate_alignment.py --input handoff/vocab_medication.csv --output handoff/alignment_medication.jsonl

退出码: 0=PASS, 1=FAIL
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CODES = {
    "CALCIUM_CHLORIDE", "CALCIUM_GLUCONATE", "CALCIUM_ORAL",
    "INSULIN_REGULAR", "INSULIN_ANALOG", "INSULIN_OTHER",
    "DEXTROSE_D50", "DEXTROSE_D25", "DEXTROSE_D10", "DEXTROSE_OTHER",
    "ALBUTEROL", "K_BINDER_SPS", "K_BINDER_PATIROMER", "K_BINDER_SZS",
    "BICARBONATE", "NOT_TARGET", "UNCERTAIN",
}
REQUIRED = ["row_id", "source_table", "drugname_raw", "concept_code", "confidence", "is_iv", "ambiguous"]
ALLOWED = set(REQUIRED) | {"dosage_raw", "route_raw", "alternative_codes", "normalization_note"}


def load_input(path):
    import csv
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["row_id"])] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    src = load_input(a.input)
    out_path = Path(a.output)
    if not out_path.exists():
        print(f"FAIL: 输出文件不存在 {out_path}")
        return 1

    errors = []
    seen = Counter()
    recs = []
    for ln, line in enumerate(out_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"第{ln}行 JSON 解析失败: {e}")
            continue
        recs.append(o)

        rid = o.get("row_id")
        if not isinstance(rid, int):
            errors.append(f"第{ln}行 row_id 非整数: {rid!r}")
            continue
        seen[rid] += 1

        missing = [k for k in REQUIRED if k not in o]
        if missing:
            errors.append(f"row_id={rid} 缺字段 {missing}")
        extra = set(o) - ALLOWED
        if extra:
            errors.append(f"row_id={rid} 含未定义字段 {sorted(extra)}")

        if o.get("concept_code") not in CODES:
            errors.append(f"row_id={rid} concept_code 非法: {o.get('concept_code')!r}")

        c = o.get("confidence")
        if not isinstance(c, (int, float)) or not (0 <= c <= 1):
            errors.append(f"row_id={rid} confidence 非法: {c!r}")
        elif c < 0.6 and o.get("ambiguous") is not True:
            errors.append(f"row_id={rid} confidence={c}<0.6 但 ambiguous 未置 true")

        if not isinstance(o.get("ambiguous"), bool):
            errors.append(f"row_id={rid} ambiguous 非布尔")
        if o.get("is_iv") not in (True, False, None):
            errors.append(f"row_id={rid} is_iv 非法: {o.get('is_iv')!r}")
        if o.get("source_table") not in ("medication", "infusiondrug"):
            errors.append(f"row_id={rid} source_table 非法")

        # 原始字符串必须逐字一致
        if rid in src:
            raw_in = src[rid]["drugname"]
            if o.get("drugname_raw") != raw_in:
                errors.append(f"row_id={rid} drugname_raw 被改写: {o.get('drugname_raw')!r} != {raw_in!r}")

    missing_ids = sorted(set(src) - set(seen))
    dup_ids = sorted(k for k, v in seen.items() if v > 1)
    extra_ids = sorted(set(seen) - set(src))

    if missing_ids:
        errors.append(f"缺失 {len(missing_ids)} 条 row_id，前10: {missing_ids[:10]}")
    if dup_ids:
        errors.append(f"重复 {len(dup_ids)} 条 row_id，前10: {dup_ids[:10]}")
    if extra_ids:
        errors.append(f"多出 {len(extra_ids)} 条未知 row_id，前10: {extra_ids[:10]}")

    print(f"输入条目: {len(src):,} | 输出条目: {len(recs):,} | 已覆盖: {len(set(seen) & set(src)):,}")
    if recs:
        dist = Counter(o.get("concept_code") for o in recs)
        amb = sum(1 for o in recs if o.get("ambiguous") is True)
        print(f"ambiguous 比例: {amb}/{len(recs)} = {amb/len(recs)*100:.1f}%")
        print("概念码分布:")
        for k, v in dist.most_common():
            print(f"  {k:<20} {v:>6}")
        low = [o["row_id"] for o in recs if o.get("concept_code") == "UNCERTAIN"]
        if low:
            print(f"UNCERTAIN 行号(前20): {low[:20]}")

    if errors:
        print(f"\nFAIL: 发现 {len(errors)} 个问题")
        for e in errors[:30]:
            print("  -", e)
        if len(errors) > 30:
            print(f"  ... 另有 {len(errors)-30} 条")
        return 1

    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
