import hashlib

def dataframe_fingerprint(df):
    raw = df.head(1000).to_csv(index=False).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:16]
