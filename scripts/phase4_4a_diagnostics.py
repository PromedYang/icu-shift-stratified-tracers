"""
audit/phase4_4a_diagnostics.py
Task 4A: TRACER 1 (Hyperkalemia) 3 mechanism & measurement diagnostics.
Strictly aggregate outputs only (zero patientunitstayid printed).
"""
import json
from pathlib import Path
import duckdb
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute("SET preserve_insertion_order=false")

# Load v2 medication & infusion dictionaries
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

con.execute("CREATE TEMP TABLE t1 AS SELECT * FROM 'E:/eicu_parquet/tracer1_hyperk_events.parquet'")
con.execute("CREATE TEMP TABLE t1_pids AS SELECT DISTINCT patientunitstayid FROM t1")

# ---------------------------------------------------------
# 4A.1a: labresultrevisedoffset from raw lab.csv.gz
# ---------------------------------------------------------
con.execute("""
    CREATE TEMP TABLE raw_k_rev AS
    SELECT
        l.patientunitstayid,
        l.labresultoffset,
        l.labresult,
        MIN(l.labresultrevisedoffset) AS labresultrevisedoffset
    FROM read_csv_auto('E:/Medical_project/Sepsis_01/data/eicu/lab.csv.gz', header=true) l
    SEMI JOIN t1_pids tp ON l.patientunitstayid = tp.patientunitstayid
    WHERE LOWER(l.labname) LIKE '%potassium%'
      AND l.labresult BETWEEN 1.5 AND 12.0
      AND l.labresult >= 6.0
    GROUP BY 1, 2, 3
""")

con.execute("""
    CREATE TEMP TABLE t1_rev AS
    SELECT
        t.*,
        r.labresultrevisedoffset,
        CASE WHEN r.labresultrevisedoffset IS NOT NULL THEN r.labresultrevisedoffset - t.trigger_offset ELSE NULL END AS tat_min
    FROM t1 t
    LEFT JOIN raw_k_rev r
      ON t.patientunitstayid = r.patientunitstayid
     AND t.trigger_offset = r.labresultoffset
     AND ABS(t.k_val - r.labresult) < 1e-6
""")

tat_stats = con.execute("""
    SELECT
        COUNT(*) AS n_total,
        SUM(CASE WHEN labresultrevisedoffset IS NULL THEN 1 ELSE 0 END) AS n_null,
        SUM(CASE WHEN tat_min = 0 THEN 1 ELSE 0 END) AS n_zero,
        SUM(CASE WHEN tat_min > 0 THEN 1 ELSE 0 END) AS n_pos,
        SUM(CASE WHEN tat_min < 0 THEN 1 ELSE 0 END) AS n_neg,
        ROUND(MEDIAN(tat_min), 1) AS med_tat,
        ROUND(QUANTILE_CONT(tat_min, 0.25), 1) AS q25_tat,
        ROUND(QUANTILE_CONT(tat_min, 0.75), 1) AS q75_tat,
        ROUND(MEDIAN(CASE WHEN tat_min > 0 THEN tat_min END), 1) AS med_pos_tat,
        ROUND(QUANTILE_CONT(CASE WHEN tat_min > 0 THEN tat_min END, 0.25), 1) AS q25_pos_tat,
        ROUND(QUANTILE_CONT(CASE WHEN tat_min > 0 THEN tat_min END, 0.75), 1) AS q75_pos_tat
    FROM t1_rev
""").fetchone()

print("=== 4A.1a: LAB TURNAROUND TIME (labresultrevisedoffset - labresultoffset) ===")
print(f"n_total={tat_stats[0]:,} | null={tat_stats[1]} ({tat_stats[1]*100/tat_stats[0]:.1f}%) | zero={tat_stats[2]} ({tat_stats[2]*100/tat_stats[0]:.1f}%) | pos={tat_stats[3]} ({tat_stats[3]*100/tat_stats[0]:.1f}%) | neg={tat_stats[4]}")
print(f"All non-null TAT median (IQR): {tat_stats[5]} ({tat_stats[6]}-{tat_stats[7]}) min")
print(f"Positive TAT (>0) median (IQR): {tat_stats[8]} ({tat_stats[9]}-{tat_stats[10]}) min")

# ---------------------------------------------------------
# 4A.1b: Multi-table & window capture comparison
# ---------------------------------------------------------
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
            MAX(CASE WHEN e.labresultrevisedoffset IS NOT NULL AND m.tx_offset BETWEEN e.labresultrevisedoffset AND e.labresultrevisedoffset + 60 THEN 1 ELSE 0 END) AS rev_60,
            MAX(CASE WHEN e.labresultrevisedoffset IS NOT NULL AND m.tx_offset BETWEEN e.labresultrevisedoffset AND e.labresultrevisedoffset + 120 THEN 1 ELSE 0 END) AS rev_120,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 60 THEN 1 ELSE 0 END) AS pre30_60,
            MAX(CASE WHEN m.tx_offset BETWEEN e.trigger_offset - 30 AND e.trigger_offset + 120 THEN 1 ELSE 0 END) AS pre30_120
        FROM t1_rev e
        LEFT JOIN t1_med_inf m
          ON e.patientunitstayid = m.patientunitstayid
         AND m.tx_offset BETWEEN e.trigger_offset - 30 AND COALESCE(e.labresultrevisedoffset, e.trigger_offset) + 120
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
        ROUND(AVG(mi.base_60)*100, 2) AS base_60_pct,
        ROUND(AVG(mi.base_120)*100, 2) AS base_120_pct,
        ROUND(AVG(mi.rev_60)*100, 2) AS rev_60_pct,
        ROUND(AVG(mi.rev_120)*100, 2) AS rev_120_pct,
        ROUND(AVG(mi.pre30_60)*100, 2) AS pre30_60_pct,
        ROUND(AVG(mi.pre30_120)*100, 2) AS pre30_120_pct,
        ROUND(AVG(GREATEST(mi.base_60, tr.tr_0_60))*100, 2) AS plus_tr_60_pct,
        ROUND(AVG(GREATEST(mi.base_120, tr.tr_0_120))*100, 2) AS plus_tr_120_pct,
        ROUND(AVG(GREATEST(mi.pre30_60, tr.tr_m30_60))*100, 2) AS full_60_pct,
        ROUND(AVG(GREATEST(mi.pre30_120, tr.tr_m30_120))*100, 2) AS full_120_pct
    FROM mi JOIN tr ON mi.event_id = tr.event_id
""").fetchone()

cap_df = pd.DataFrame([
    {"definition": "Primary: med+infusion [0, +60/+120] from draw time", "tx_60m_pct": cap[1], "tx_120m_pct": cap[2]},
    {"definition": "Anchored at labresultrevisedoffset [0, +60/+120]", "tx_60m_pct": cap[3], "tx_120m_pct": cap[4]},
    {"definition": "med+infusion [-30, +60/+120] (incl. pre-draw)", "tx_60m_pct": cap[5], "tx_120m_pct": cap[6]},
    {"definition": "med+infusion+treatment [0, +60/+120]", "tx_60m_pct": cap[7], "tx_120m_pct": cap[8]},
    {"definition": "Expanded: med+infusion+treatment [-30, +60/+120]", "tx_60m_pct": cap[9], "tx_120m_pct": cap[10]},
])
cap_df.to_csv(OUT_DIR / "4a_capture_sensitivity.csv", index=False)
print("\n=== 4A.1b: TREATMENT CAPTURE COMPARISON ===")
print(cap_df.to_string(index=False))

# ---------------------------------------------------------
# 4A.2: 4-shift split (Day / Handoff / Early_Night 23-02 / Pre_Rounds 03-06)
# ---------------------------------------------------------
df_4shift = con.execute("""
    SELECT
        CASE WHEN teaching THEN 'Teaching' ELSE 'Non-Teaching' END AS grp,
        CASE
            WHEN local_hr BETWEEN 7 AND 18 THEN 'Day (07-18)'
            WHEN local_hr BETWEEN 19 AND 22 THEN 'Handoff (19-22)'
            WHEN local_hr IN (23, 0, 1, 2) THEN 'Early_Night (23-02)'
            ELSE 'Pre_Rounds (03-06)'
        END AS shift4,
        COUNT(*) AS n_events,
        ROUND(AVG(tx_within_60m)*100, 2) AS tx60_pct,
        ROUND(AVG(tx_within_120m)*100, 2) AS tx120_pct,
        ROUND(AVG(recheck_k_4h)*100, 2) AS recheck4h_pct
    FROM t1
    GROUP BY 1, 2
    ORDER BY 1 DESC, CASE shift4
        WHEN 'Day (07-18)' THEN 1 WHEN 'Handoff (19-22)' THEN 2
        WHEN 'Early_Night (23-02)' THEN 3 ELSE 4 END
""").df()
df_4shift.to_csv(OUT_DIR / "4a_four_shift_diagnostic.csv", index=False)
print("\n=== 4A.2: FOUR-SHIFT DIAGNOSTIC ===")
print(df_4shift.to_string(index=False))

# Crude DiD for 4 shifts
piv = df_4shift.set_index(["grp", "shift4"])
for sh in ["Handoff (19-22)", "Early_Night (23-02)", "Pre_Rounds (03-06)"]:
    d60 = (piv.loc[("Teaching", sh), "tx60_pct"] - piv.loc[("Teaching", "Day (07-18)"), "tx60_pct"]) - (piv.loc[("Non-Teaching", sh), "tx60_pct"] - piv.loc[("Non-Teaching", "Day (07-18)"), "tx60_pct"])
    d120 = (piv.loc[("Teaching", sh), "tx120_pct"] - piv.loc[("Teaching", "Day (07-18)"), "tx120_pct"]) - (piv.loc[("Non-Teaching", sh), "tx120_pct"] - piv.loc[("Non-Teaching", "Day (07-18)"), "tx120_pct"])
    drk = (piv.loc[("Teaching", sh), "recheck4h_pct"] - piv.loc[("Teaching", "Day (07-18)"), "recheck4h_pct"]) - (piv.loc[("Non-Teaching", sh), "recheck4h_pct"] - piv.loc[("Non-Teaching", "Day (07-18)"), "recheck4h_pct"])
    print(f"  Crude DiD [{sh} vs Day]: tx60={d60:+.2f} pp | tx120={d120:+.2f} pp | recheck_k_4h={drk:+.2f} pp")

# ---------------------------------------------------------
# 4A.3: High-purity clinical subgroups (K>=6.5 and tx_within_120m==1)
# ---------------------------------------------------------
sub_rows = []
for sub_name, where_sql in [("Severe K>=6.5", "k_ge_65 = TRUE"), ("Treated (tx_within_120m==1)", "tx_within_120m = 1")]:
    d = con.execute(f"""
        SELECT
            '{sub_name}' AS subgroup,
            CASE WHEN teaching THEN 'Teaching' ELSE 'Non-Teaching' END AS grp,
            shift,
            COUNT(*) AS n_events,
            ROUND(AVG(recheck_k_4h)*100, 2) AS recheck4h_pct,
            ROUND(AVG(tx_within_120m)*100, 2) AS tx120_pct
        FROM t1
        WHERE {where_sql}
        GROUP BY 2, 3
        ORDER BY 2 DESC, CASE shift WHEN 'Day' THEN 1 WHEN 'Handoff' THEN 2 ELSE 3 END
    """).df()
    sub_rows.append(d)
    p = d.set_index(["grp", "shift"])
    did_dn = (p.loc[("Teaching", "Deep_Night"), "recheck4h_pct"] - p.loc[("Teaching", "Day"), "recheck4h_pct"]) - (p.loc[("Non-Teaching", "Deep_Night"), "recheck4h_pct"] - p.loc[("Non-Teaching", "Day"), "recheck4h_pct"])
    did_ho = (p.loc[("Teaching", "Handoff"), "recheck4h_pct"] - p.loc[("Teaching", "Day"), "recheck4h_pct"]) - (p.loc[("Non-Teaching", "Handoff"), "recheck4h_pct"] - p.loc[("Non-Teaching", "Day"), "recheck4h_pct"])
    print(f"\n=== 4A.3: SUBGROUP [{sub_name}] ===")
    print(d.to_string(index=False))
    print(f"  Crude DiD [recheck_k_4h]: Deep_Night vs Day = {did_dn:+.2f} pp | Handoff vs Day = {did_ho:+.2f} pp")

pd.concat(sub_rows, ignore_index=True).to_csv(OUT_DIR / "4a_subgroups.csv", index=False)
