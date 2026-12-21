"""Download, verify and parse the NASA C-MAPSS turbofan degradation dataset."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from rulstream.config import RAW_COLS, RUL_CAP, SUBSETS

# The NASA portal and NASA progpy's Zenodo source provide the direct CMAPSSData.zip.
CMAPSS_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
CMAPSS_MIRRORS = ("https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",)
INNER_ZIP = "6. Turbofan Engine Degradation Simulation Data Set/CMAPSSData.zip"
INNER_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"


def data_dir() -> Path:
    return Path(os.environ.get("RULSTREAM_DATA", "data")) / "cmapss"


@dataclass(frozen=True)
class Subset:
    """One C-MAPSS subset: run-to-failure training fleet, truncated test fleet and its truth."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series  # true RUL after the last observed cycle, indexed by unit

    @property
    def test_last(self) -> pd.DataFrame:
        """Last observed cycle of every test engine, which is what the benchmark scores."""
        return self.test.groupby("unit").tail(1).set_index("unit")


def download(dest: Path | None = None, *, url: str = CMAPSS_URL) -> Path:
    """Fetch from a trusted source, verify the pinned zip hash and extract it."""
    dest = dest or data_dir()
    if all((dest / f"train_{s}.txt").exists() for s in SUBSETS):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    urls = (url, *CMAPSS_MIRRORS) if url == CMAPSS_URL else (url,)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for index, candidate in enumerate(urls):
            try:
                resp = client.get(candidate)
                resp.raise_for_status()
                extract_archive(resp.content, dest)
            except (httpx.HTTPError, zipfile.BadZipFile, ValueError):
                if index == len(urls) - 1:
                    raise
                continue
            return dest
    raise RuntimeError("No C-MAPSS download sources configured")


def extract_archive(outer_bytes: bytes, dest: Path, *, expected_sha256: str = INNER_SHA256) -> None:
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        inner_bytes = outer.read(INNER_ZIP) if INNER_ZIP in outer.namelist() else outer_bytes
    digest = hashlib.sha256(inner_bytes).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"CMAPSSData.zip hash mismatch: {digest} != {expected_sha256}")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        for member in inner.namelist():
            if member.endswith(".txt"):
                (dest / Path(member).name).write_bytes(inner.read(member))


def read_table(path: Path) -> pd.DataFrame:
    """Parse a whitespace separated C-MAPSS file (rows end in trailing blanks)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(RAW_COLS)]
    df.columns = RAW_COLS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df.sort_values(["unit", "cycle"], kind="stable").reset_index(drop=True)


def add_train_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Label run-to-failure trajectories: the last cycle of each engine has RUL 0."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul_true"] = (last - out["cycle"]).astype(int)
    out["rul"] = out["rul_true"].clip(upper=cap) if cap is not None else out["rul_true"]
    return out


def add_test_rul(df: pd.DataFrame, final_rul: pd.Series, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Label truncated test trajectories with the known RUL at their last cycle."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul_true"] = (last - out["cycle"] + out["unit"].map(final_rul)).astype(int)
    out["rul"] = out["rul_true"].clip(upper=cap) if cap is not None else out["rul_true"]
    return out


def load_subset(name: str, root: Path | None = None) -> Subset:
    if name not in SUBSETS:
        raise ValueError(f"unknown subset {name!r}; expected one of {SUBSETS}")
    root = root or data_dir()
    train = add_train_rul(read_table(root / f"train_{name}.txt"))
    test_raw = read_table(root / f"test_{name}.txt")
    rul = np.loadtxt(root / f"RUL_{name}.txt", dtype=int, ndmin=1)
    test_rul = pd.Series(rul, index=pd.Index(np.arange(1, len(rul) + 1), name="unit"), name="rul")
    test = add_test_rul(test_raw, test_rul)
    return Subset(name=name, train=train, test=test, test_rul=test_rul)


def split_units(
    df: pd.DataFrame, val_fraction: float = 0.2, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by engine, never by row, so no engine leaks between fit and validation."""
    units = np.sort(df["unit"].unique())
    rng = np.random.default_rng(seed)
    n_val = max(1, round(len(units) * val_fraction))
    val_units = set(rng.choice(units, size=n_val, replace=False).tolist())
    mask = df["unit"].isin(val_units)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)
