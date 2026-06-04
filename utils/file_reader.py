import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent)) 

from pathlib import Path
import pandas as pd

DATA_DIR    = Path(__file__).parent.parent / "data"
OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"

def get_dataframe(filename: str) -> pd.DataFrame:
    """
    Central loader — handles CSV and Parquet.
    Every tool calls this instead of reading files directly.
    """
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{filename} not found in data/ folder.")
    if filename.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)

def save_dataframe(df: pd.DataFrame, filename: str) -> str:
    """
    Save a processed DataFrame back to the data/ folder.
    Returns the saved filepath as a string.
    """
    out_path = DATA_DIR / filename
    if filename.endswith(".parquet"):
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    return str(out_path)








