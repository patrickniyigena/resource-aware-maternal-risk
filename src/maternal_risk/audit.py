"""Aggregate EDA shared by the notebook, CLI, and a future dashboard.

No patient names, row IDs, row-level predictions, or free-text samples are exported.
Zero and 'no' are not globally converted to missing values.
"""
import json
import re
from pathlib import Path
import pandas as pd
from .data import ROOT, SPECS, load_dataset, bangladesh_paper_flags

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "not_checked", "not checked", "not done", "unknown"}

def normalized_missing(series):
    text = series.astype("string").str.strip().str.lower()
    return series.isna() | text.isin(MISSING_TOKENS)

def field_role(dataset, column):
    spec = SPECS[dataset]
    if column == spec["target"]: return "target"
    if column in spec["identifiers"]: return "identifier_exclude"
    if dataset == "bangladesh": return "candidate_measurement"
    if column.endswith("_p"): return "post_delivery_exclude"
    match = re.search(r"_v([1-8])$", column)
    if match:
        if int(match.group(1)) > 1: return "later_visit_exclude_for_first_visit"
        if "action" in column or column.startswith("bp_is_greater"): return "first_visit_action_or_derived_review"
        return "first_visit_review"
    # CSV order reflects baseline, visits, then delivery and postpartum sections.
    return "baseline_or_delivery_review"

def profile_columns(df, dataset):
    rows = []
    for column in df:
        series = df[column]
        missing = normalized_missing(series)
        numeric = pd.to_numeric(series.astype("string").str.strip().mask(missing), errors="coerce")
        identifier = column in SPECS[dataset]["identifiers"]
        rows.append({
            "dataset": dataset, "column": column, "dtype": str(series.dtype),
            "role_screen": field_role(dataset, column),
            "missing_raw": int(series.isna().sum()),
            "missing_normalized": int(missing.sum()),
            "missing_pct": round(float(missing.mean()*100), 4),
            "unique_nonmissing": int(series.nunique(dropna=True)),
            "numeric_count": int(numeric.notna().sum()),
            "other_nonmissing_count": int((~missing & numeric.isna()).sum()),
            "numeric_min": None if identifier or not numeric.notna().any() else float(numeric.min()),
            "numeric_max": None if identifier or not numeric.notna().any() else float(numeric.max()),
            "unit_status": "See docs/DATA_COMPATIBILITY.md; not inferred automatically",
        })
    return pd.DataFrame(rows)

def duplicate_summary(df, dataset):
    spec = SPECS[dataset]
    non_id = df.drop(columns=spec["identifiers"])
    features = non_id.drop(columns=spec["target"])
    repeated = features.duplicated(keep=False)
    # Restrict grouping to repeated feature vectors to avoid a very wide all-row groupby.
    conflicts = 0
    if repeated.any():
        conflicts = int(non_id.loc[repeated].groupby(list(features.columns), dropna=False)[spec["target"]].nunique().gt(1).sum())
    return {"exact_duplicate_rows_excess": int(df.duplicated().sum()),
            "duplicate_nonidentifier_rows_excess": int(non_id.duplicated().sum()),
            "duplicate_feature_rows_excess": int(features.duplicated().sum()),
            "conflicting_label_feature_groups": conflicts}

def summarize(df, dataset):
    spec = SPECS[dataset]
    out = {"rows": len(df), "columns": len(df.columns),
           "target": spec["target"], "class_counts": {str(k):int(v) for k,v in df[spec["target"]].value_counts(dropna=False).items()},
           "missing_cells_raw": int(df.isna().sum().sum()),
           "all_missing_columns": df.columns[df.isna().all()].tolist(),
           "identifier_unique_counts": {c:int(df[c].nunique()) for c in spec["identifiers"]},
           **duplicate_summary(df,dataset)}
    if dataset == "bangladesh":
        flags = bangladesh_paper_flags(df)
        keep = ~flags.any(axis=1)
        out["paper_filter_check"] = {"rules": {k:int(v) for k,v in flags.sum().items()},
            "excluded_union":int((~keep).sum()), "retained":int(keep.sum()),
            "retained_class_counts":{str(k):int(v) for k,v in df.loc[keep,spec["target"]].value_counts().items()}}
    else:
        bp = df["blood_pressure_v1"].astype("string").str.strip().str.extract(r"^(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)$")
        out["first_visit_bp_pair_parseable"] = int(bp.notna().all(axis=1).sum())
        out["screening_flags_not_cleaning_rules"] = {
            "age_above_60": int(pd.to_numeric(df.age,errors="coerce").gt(60).sum()),
            "height_nonpositive": int(pd.to_numeric(df.height_cm,errors="coerce").le(0).sum()),
            "weight_above_300": int(pd.to_numeric(df.weight_kg,errors="coerce").gt(300).sum())}
    return out

def missing_by_class(df, dataset, columns):
    records=[]
    target=SPECS[dataset]["target"]
    for label, group in df.groupby(target, dropna=False):
        for column in columns:
            numeric=pd.to_numeric(group[column],errors="coerce")
            records.append({"dataset":dataset,"class":str(label),"column":column,"class_n":len(group),
                "missing_raw":int(group[column].isna().sum()),"missing_normalized":int(normalized_missing(group[column]).sum()),
                "numeric_available":int(numeric.notna().sum())})
    return pd.DataFrame(records)

def run_audit(root=ROOT):
    root=Path(root); output=root/"results/audit";output.mkdir(parents=True,exist_ok=True)
    summaries={};profiles=[];class_profiles=[]
    for name in SPECS:
        df=load_dataset(name,root)
        summaries[name]=summarize(df,name)
        profiles.append(profile_columns(df,name))
        columns=(["age","height_cm","weight_kg","blood_pressure_v1","body_temperature_v1","pulse_rate_v1","hemoglobin_check_result_v1","blood_sugar_result_v1"] if name=="tanzania" else list(df.drop(columns=[*SPECS[name]["identifiers"],SPECS[name]["target"]]).columns))
        class_profiles.append(missing_by_class(df,name,columns))
    (output/"summary.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pd.concat(profiles,ignore_index=True).to_csv(output/"column_profiles.csv",index=False)
    pd.concat(class_profiles,ignore_index=True).to_csv(output/"missingness_by_class.csv",index=False)
    return summaries
