"""Stage 2 (Part B): Domain-agnostic data cleaning shared across both domains."""

import numpy as np
import pandas as pd


def clean_cicflow_dataset(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, dict]:
    """
    Domain-agnostic statistical cleaning for CICFlowMeter-generated datasets.
    Returns the cleaned DataFrame and an audit dictionary for reporting.
    """
    report = {
        "initial_rows": len(df),
        "initial_cols": df.shape[1],
    }

    df = df.copy()
    df.columns = df.columns.str.strip()

    # 1. Remove exact duplicate rows
    dups = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = dups

    # 2. Replace infinite values (common in Flow Bytes/s and Flow Packets/s when Duration == 0)
    num_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = int(np.isinf(df[num_cols]).sum().sum())
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    report["inf_replaced"] = inf_count

    # 3. Drop rows without valid labels and impute median for missing numerical values
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    nan_count = int(df[num_cols].isnull().sum().sum())
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    report["nan_imputed"] = nan_count

    # 4. Identify and drop constant (zero-variance) columns
    zero_var_cols = [
        c for c in num_cols if c != target_col and df[c].nunique(dropna=False) <= 1
    ]
    df = df.drop(columns=zero_var_cols)
    report["zero_variance_cols_removed"] = zero_var_cols
    report["final_rows"] = len(df)
    report["final_cols"] = df.shape[1]

    return df, report
