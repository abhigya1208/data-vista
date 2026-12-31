import io
import pandas as pd

SUPPORTED_EXTENSIONS = ["csv", "xlsx", "xls", "parquet"]

def load_dataset(uploaded_file):
    """Load a supported tabular file and return a DataFrame."""
    if uploaded_file is None:
        return None
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".csv"):
        # Try common encodings; pandas will raise a useful error if none work.
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not decode CSV. Please save it as UTF-8 and retry.")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    raise ValueError("Unsupported file type. Upload CSV, XLSX, XLS or Parquet.")
