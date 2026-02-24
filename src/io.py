from pathlib import Path
import pandas as pd
from .utils import ensure_dir

def read_world_indicators(path : Path, sep : str = "|") -> pd.DataFrame:
    """Read a csv file"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path, sep=sep)


def save_processed(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)