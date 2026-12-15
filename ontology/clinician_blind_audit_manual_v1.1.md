# eICU 多中心 ICU 药物语义对齐：临床医师盲审操作手册（V1.1）

> **V1.1 修订说明**：在 V1.0 基础上补齐 3 处真实脏数据边界（口服沙丁胺醇 `PO`、`infusiondrug` 错录 `Calcium Carbonate`、`D50% + IRR` 冲洗途径），并统一 `clinician_is_iv` 三值规范（`True` / `False` / `Unknown`，禁止留空），避免双人盲审中出现格式不一致或缩写漏填。

---

## 一、盲审任务与盲法原则

1. **研究目的**：验证自动化药物语义标准化词典的评分效度（Kane Scoring Validity），服务于 *Academic Medicine* 投稿。
2. **工作量**：打开空白盲审模板 `clinician_blind_audit_template_v1.1.xlsx`（共 349 条，已完全随机打乱并隐去算法标签）。
3. **独立盲审**：两位**真实临床医师**必须完全独立完成，中途不讨论个案；在指定列从下拉菜单中选择唯一对应的 `clinician_concept_code` 与 `clinician_is_iv`。完成全部 349 条后，由双人核对分歧条目并形成最终仲裁金标准（Gold Standard）。

---

## 二、受控概念码总表（仅从下表 14 个现用编码中选择）

| `concept_code` | 中文含义 | 核心纳入定义（严格按文本证据判定，不臆测） |
|---|---|---|
| `CALCIUM_CHLORIDE` | 氯化钙（静脉） | 明确标示氯化钙的注射/静脉制剂（不限浓度），用于高钾心肌保护。 |
| `CALCIUM_GLUCONATE` | 葡萄糖酸钙（静脉） | 明确标示葡萄糖酸钙的注射/静脉制剂（不限浓度；含溶于 D5W 或 0.9% NaCl 溶媒袋者）。 |
| `CALCIUM_ORAL` | 口服钙剂 | 口服/肠内补钙（碳酸钙、枸橼酸钙、醋酸钙等），非高钾急救药。 |
| `INSULIN_REGULAR` | 常规/短效人胰岛素 | 明确写明 Regular / Humulin R / Novolin R / Hum-Reg（含明确写 regular 的 sliding scale）。 |
| `INSULIN_ANALOG` | 胰岛素类似物 | 明确写明速效或长效类似物（Aspart/NovoLog、Lispro/Humalog、Glulisine/Apidra、Glargine/Lantus、Detemir/Levemir、Degludec 等）。 |
| `INSULIN_OTHER` | 未指明分型胰岛素 | 仅写 `insulin`（如 `INSULIN INFUSION`、`Insulin Scale A/B`）且文本无分型信息，**禁止猜测为 Regular**。 |
| `DEXTROSE_D50` | 50% 高渗葡萄糖 | 明确为 D50 / 50% 静脉推注高渗糖。 |
| `DEXTROSE_D25` | 25% 高渗葡萄糖 | 明确为 D25 / 25% 静脉高渗糖。 |
| `DEXTROSE_D10` | 10% 葡萄糖 | 明确为 D10 / 10% 静脉糖液或持续输注。 |
| `ALBUTEROL` | 单方沙丁胺醇吸入 | **仅限单方**沙丁胺醇（Albuterol/Salbutamol）雾化或吸入剂（**不含口服 PO**）。 |
| `K_BINDER_SPS` | 聚苯乙烯磺酸钠 | SPS / Kayexalate / Resonium（口服、鼻饲或灌肠）。 |
| `BICARBONATE` | 碳酸氢钠 | 系统性静脉或口服碳酸氢钠（不含 CRRT 透析液/冲洗液）。 |
| `NOT_TARGET` | 非目标药（排除） | 命中检索关键词但临床非目标急救/研究用药（详见下方边界规则）。 |
| `UNCERTAIN` | 信息不足无法判定 | 缺少关键浓度或盐型，导致无法区分目标类与排除类（如裸写 `dextrose` 静脉液、裸写 `Calcium (ml/hr)`）。 |

> **停用/罕见码说明**：
> 1. `DEXTROSE_OTHER` **已停用**：所有 5% 葡萄糖维持液一律标为 **`NOT_TARGET`**。
> 2. `K_BINDER_PATIROMER` / `K_BINDER_SZS`：本库数据为 2014–2015 年，临床极少出现；若真遇到 Patiromer 或环硅酸锆钠，再按对应码填写。

---

## 三、`clinician_is_iv` 统一编码规范（V1.1 新增，禁止留空）

请严格使用以下 3 个标准值（已在 Excel 模板中设为下拉菜单）：

| 取值 | 判定标准 | 常见示例 |
|---|---|---|
| `True` | 明确为静脉给药途径，或 `infusiondrug` 表中的静脉输注药物（除明确非静脉制剂） | `IV`, `Intravenous`, `INTRAVENOU`, `INTRAVEN`, `IV Push`, `IVP`, `IVPB`, `COSIG IV`, `PERIPH IV`, `CENTRAL IV`；`infusiondrug` 表中各类输注泵药液 |
| `False` | 明确为非静脉途径，或药理上绝不可能静脉给药的制剂 | `SC`, `SubQ`, `SUB-Q`, `SUBCUT`, `SUBCUTAN`, `Subcutaneous`, `PO`, `Oral`, `GTUBE`, `G-Tube`, `Per NG tube`, `TF`, `FT`, `PR`, `RECT`, `NEB`, `NEBULIZATION`, `INH`, `IN`, `SVN`, `Inhale`, `CRRT`, `IRR`, `IP`, `Intra-arterial`, `VAG`；以及 `CALCIUM_ORAL`、`K_BINDER_SPS`、吸入支扩剂 |
| `Unknown` | 仅限 `medication` 表中途径缺失或为管理/设备占位符，且该药物既可静脉也可非静脉给药 | `route_raw` 为空、`.ROUTE`, `ZPYXVEND`, `MISC`, `DEVICE`, `NOTE`, `INJ`, `zz`（如 `INSULIN`、`SODIUM BICARBONATE`、`CALCIUM GLUCONATE`、`DEXTROSE 50%`） |

---

## 四、6 条必守边界判定铁律（V1.1）

1. **5% 葡萄糖维持液与溶媒袋 → 一律 `NOT_TARGET`（注意区分主药与溶媒）**
   - 凡 D5W、D5NS、D5 1/2NS、含 KCl 的维持液、乳酸林格加糖（如 `LR w/ 50cc dextrose`），以及以 D5W/Dextrose 作为溶媒的其他主药（去甲肾上腺素/万古霉素/头孢曲松/异丙肾上腺素/左乙拉西坦等），均归 **`NOT_TARGET`**。
   - **反例提醒**：`Calcium Gluconate 1,000 mg in Sodium Chloride 0.9%` 或 `CALCIUM GLUCONATE 2 GRAM/D5W 50ML` 的主药均为葡萄糖酸钙，归 **`CALCIUM_GLUCONATE`**（切勿因溶媒含 `Sodium Chloride` 误判为 `CALCIUM_CHLORIDE`）。
2. **复方支扩雾化剂与口服沙丁胺醇 → 一律 `NOT_TARGET`**
   - 复方异丙托溴铵-沙丁胺醇（`ALBUTEROL/IPRATROPIUM` / DuoNeb）一律归 **`NOT_TARGET`**。
   - **V1.1 补充**：口服沙丁胺醇（如 `albuterol, 0.2 mg, PO`）不属于雾化/吸入制剂，一律归 **`NOT_TARGET`**，`clinician_is_iv = False`。
3. **非目标含钙/含糖/含胰岛素制剂 → 一律 `NOT_TARGET`；错录表名以药名为准**
   - 他汀类钙盐（`Atorvastatin Calcium`）、枸橼酸抗凝液（`ACD-A`）、口服葡萄糖凝胶/片剂、TPN 含胰岛素、含钾极化液（`D30W/KCL/insulin`）均归 **`NOT_TARGET`**。
   - **V1.1 补充**：若 `infusiondrug` 表中出现错录的肠内钙剂（如 `Calcium Carbonate`），仍按药名归 **`CALCIUM_ORAL`**，`clinician_is_iv = False`。
4. **CRRT / 冲洗途径（`CRRT` / `IRR`）→ 一律 `NOT_TARGET` 且 `clinician_is_iv = False`**
   - 凡 `route_raw` 明确标为 `CRRT` 或 `IRR`（冲洗/机器回路预充），均不属于系统性静脉高钾急救给药，`clinician_is_iv` 统一标 `False`；概念码层面，钙剂、碳酸氢钠及标注 `IRR` 的 D50% 冲洗液均归 **`NOT_TARGET`**（如临床医师怀疑 D50% 12.5 g 属录入误标，可在 `clinician_notes` 注明留待双人仲裁）。
5. **“剂型 vs. 给药途径”冲突时：概念码看药名，是否静脉看途径**
   - 例：`INSULIN ASPART SC SOLN` 但 `route_raw = IV` → 归 `INSULIN_ANALOG`，`clinician_is_iv = True`。
   - 非常规录入途径（如胰岛素标 `PO`/`SVN`/`VAG`/`IP`、碳酸氢钠标 `Intra-arterial`、碳酸钙咀嚼片标 `PR`）同样按药名定概念码、`clinician_is_iv = False`，并在 `clinician_notes` 简要备注。
6. **严禁脑补缺省信息 → 归 `INSULIN_OTHER` 或 `UNCERTAIN`**
   - 裸写 `insulin`（含 `Scale A/B`、`Bolus insulin`、`insulin drip`）不猜 Regular → **`INSULIN_OTHER`**。
   - 裸写静脉 `dextrose` 且无浓度（无法判断是 5% 还是 10%/50%）→ **`UNCERTAIN`**。
   - 裸写 `Calcium (ml/hr)` 未标氯化钙还是葡萄糖酸钙 → **`UNCERTAIN`**。
