# Dataset compatibility and draft feature dictionary

This is the Phase 1 review matrix, not a validated harmonization specification. Phase 2 decisions and the v1 allowlist are recorded in [the experiment protocol](EXPERIMENT_PROTOCOL.md); unresolved units remain source-scale research inputs. `results/audit/column_profiles.csv` inventories all 694 source columns across both files. Its automatic role screen is not an approved predictor list.

| Concept | Tanzania source | Bangladesh source | Interpretation and decision |
| --- | --- | --- | --- |
| Target | `Risk`: high/low | `Status`: high/mid/low risk | Different label spaces and uncertain equivalence. Separate tasks; no pooling or invented middle class. |
| Age | `age` | `Age` | Years according to source metadata/header context. Audit invalid values before use. |
| Temperature | `body_temperature_v1` | `Body Temperature(F) ` | Tanzania metadata permits C/F, observed numeric range 35-38 suggests C but is not confirmation. Bangladesh header specifies F. No automatic harmonization yet. |
| Heart/pulse rate | `pulse_rate_v1` | `Heart rate(bpm)` | Candidate conceptual match; Tanzania metadata gives beats/minute. Resolve nonnumeric tokens and invalid values. |
| Systolic and diastolic pressure | `blood_pressure_v1` as combined strings | Separate systolic and diastolic columns headed mm Hg | Tanzania metadata gives mmHg. Parser matches 8,657 pairs; parsing alone does not establish validity. |
| BMI | Derivable candidate from `weight_kg` and `height_cm` | `BMI(kg/m 2)` | Tanzania baseline weight is mixed-format and has extreme values. Confirm timing and clean before derivation. |
| HbA1c | No explicit matching HbA1c column identified | `Blood Glucose(HbA1c)` | Values 30-50; unit unresolved. Tanzania hemoglobin is not HbA1c. Do not map these together. |
| Glucose concentration | `blood_sugar_result_v1` | `Blood Glucose(Fasting hour-mg/dl)` | Tanzania metadata allows mmol/L or mg/dL without fixing one; fasting status unclear. Bangladesh header and numerical scale need clarification. Not ready to harmonize. |
| Hemoglobin | `hemoglobin_check_result_v1` | No matching feature | Tanzania metadata gives g/dL. Maximum 137 requires review. Not a shared predictor. |
| Participant/record identifier | `SN` | `Patient ID`; also `Name` | Exclude from predictors. Unique IDs are observed, participant independence is unproven. Never use names as linkage keys. |
| Visit/time | v1-v8 antenatal suffixes, post-delivery suffixes; reproductive dates | No explicit visit or timestamp columns | Freeze Tanzania prediction time. Do not claim temporal external validation. |
| Facility/region | No explicit location column identified | No explicit location column | Site/region holdout and subgroup analyses cannot be implemented from these files alone. |

## Interpretation boundaries

- For Tanzania's binary target, high-to-low errors equal all high-class false negatives. This differs from Bangladesh, where high-to-mid and high-to-low can be separated.
- Macro-F1 and recall can be reported for both datasets, but their values do not make populations or labels interchangeable.
- Group candidate duplicate records before splitting, or justify deduplication. Do not globally group all records that happen to share only a reduced feature vector.
- Preserve a local audit trail for future transformations. Do not alter source files.

## Sources

- Tanzania version 1 and its `metadata.pdf`: https://doi.org/10.5281/zenodo.15309733
- Bangladesh version 1: https://doi.org/10.17632/ckhgtgdg4f.1
- Bangladesh paper: https://doi.org/10.1186/s12911-026-03343-1
