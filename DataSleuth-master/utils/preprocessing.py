import pandas as pd

def safe_preview(df, rows=20):
    return df.head(rows).copy()

def clean_column_names(df):
    out = df.copy()
    out.columns = [str(c).strip().replace(" ", "_") for c in out.columns]
    return out
