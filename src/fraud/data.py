"""Download the dataset once and cache it locally as Parquet (fast to reload)."""
import pandas as pd
from sklearn.datasets import fetch_openml

from fraud.config import DATA_DIR, FEATURES, RAW_DATA, TARGET

OPENML_ID = 1597  # "creditcard" - ULB Machine Learning Group dataset


def download() -> pd.DataFrame:
    """Fetch the dataset from OpenML and save it to data/creditcard.parquet."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading credit-card fraud dataset from OpenML (~150 MB)...")
    bunch = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto")
    df = bunch.frame
    df[TARGET] = df[TARGET].astype(int)
    df[FEATURES] = df[FEATURES].astype("float32")
    df.to_parquet(RAW_DATA, index=False)
    print(f"Saved {len(df):,} rows to {RAW_DATA}")
    return df


def load() -> pd.DataFrame:
    """Load the cached dataset, downloading it the first time."""
    if not RAW_DATA.exists():
        return download()
    return pd.read_parquet(RAW_DATA)


if __name__ == "__main__":
    data = load()
    print(data[TARGET].value_counts())
