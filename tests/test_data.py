import hashlib
import io
import zipfile

import httpx
import numpy as np
import pytest

from rulstream import data
from rulstream.config import RUL_CAP
from tests.conftest import make_fleet, write_cmapss


def test_read_table_handles_trailing_blanks(tmp_path):
    root = write_cmapss(tmp_path)
    df = data.read_table(root / "train_FD001.txt")
    assert list(df.columns[:2]) == ["unit", "cycle"]
    assert df.shape[1] == 26
    assert df["unit"].dtype.kind == "i"


def test_train_rul_ends_at_zero_and_is_capped():
    df = data.add_train_rul(make_fleet(3, life=(200, 210)))
    last = df.groupby("unit").tail(1)
    assert (last["rul_true"] == 0).all()
    assert df["rul"].max() == RUL_CAP
    assert (df["rul_true"] >= df["rul"]).all()


def test_test_rul_adds_final_offset():
    df = make_fleet(2, life=(50, 51))
    final = data.pd.Series({1: 7, 2: 30})
    out = data.add_test_rul(df, final)
    assert out.groupby("unit")["rul_true"].min().tolist() == [7, 30]


def test_load_subset_roundtrip(tmp_path):
    root = write_cmapss(tmp_path)
    s = data.load_subset("FD002", root)
    assert s.test_last.index.tolist() == s.test_rul.index.tolist()
    np.testing.assert_array_equal(s.test_last["rul_true"].to_numpy(), s.test_rul.to_numpy())
    with pytest.raises(ValueError):
        data.load_subset("FD009", root)


def test_split_units_is_disjoint_and_deterministic():
    df = make_fleet(20)
    a, b = data.split_units(df, 0.25, seed=3)
    assert not set(a["unit"]) & set(b["unit"])
    assert b["unit"].nunique() == 5
    _, b2 = data.split_units(df, 0.25, seed=3)
    assert set(b2["unit"]) == set(b["unit"])


def _nested_zip(payload: dict[str, bytes]) -> tuple[bytes, str]:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for k, v in payload.items():
            z.writestr(f"CMAPSSData/{k}", v)
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr(data.INNER_ZIP, inner.getvalue())
    return outer.getvalue(), hashlib.sha256(inner.getvalue()).hexdigest()


def test_extract_archive_verifies_hash(tmp_path):
    blob, digest = _nested_zip({"train_FD001.txt": b"1 1\n", "readme.pdf": b"x"})
    data.extract_archive(blob, tmp_path, expected_sha256=digest)
    assert (tmp_path / "train_FD001.txt").read_bytes() == b"1 1\n"
    assert not (tmp_path / "readme.pdf").exists()
    with pytest.raises(ValueError, match="hash mismatch"):
        data.extract_archive(blob, tmp_path / "x", expected_sha256="0" * 64)


def test_download_is_a_noop_when_files_exist(tmp_path, monkeypatch):
    root = write_cmapss(tmp_path)

    def boom(*a, **k):
        raise AssertionError("should not hit the network")

    monkeypatch.setattr(data.httpx, "Client", boom)
    assert data.download(root) == root


def test_data_dir_respects_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RULSTREAM_DATA", str(tmp_path))
    assert data.data_dir() == tmp_path / "cmapss"


def test_extract_direct_archive_verifies_hash(tmp_path):
    blob, digest = _nested_zip({"train_FD001.txt": b"1 1\n"})
    with zipfile.ZipFile(io.BytesIO(blob)) as outer:
        direct = outer.read(data.INNER_ZIP)
    data.extract_archive(direct, tmp_path, expected_sha256=digest)
    assert (tmp_path / "train_FD001.txt").read_bytes() == b"1 1\n"
    with pytest.raises(ValueError, match="hash mismatch"):
        data.extract_archive(direct, tmp_path, expected_sha256="0" * 64)


@pytest.mark.parametrize("failure", ["403", "connection", "invalid_zip"])
def test_download_falls_back_to_verified_mirror(tmp_path, monkeypatch, failure):
    blob, digest = _nested_zip({"train_FD001.txt": b"1 1\n"})
    requests = []
    extract = data.extract_archive

    def handler(request):
        requests.append(str(request.url))
        if str(request.url) == data.CMAPSS_URL:
            if failure == "connection":
                raise httpx.ConnectError("offline", request=request)
            if failure == "invalid_zip":
                return httpx.Response(200, content=b"not a zip")
            return httpx.Response(403)
        return httpx.Response(200, content=blob)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(data.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(
        data,
        "extract_archive",
        lambda content, dest: extract(content, dest, expected_sha256=digest),
    )
    assert data.download(tmp_path) == tmp_path
    assert requests == [data.CMAPSS_URL, data.CMAPSS_MIRRORS[0]]
    assert (tmp_path / "train_FD001.txt").read_bytes() == b"1 1\n"


def test_download_explicit_source_does_not_fallback(tmp_path, monkeypatch):
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return httpx.Response(403)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(data.httpx, "Client", lambda **kwargs: client)
    url = "https://example.test/CMAPSSData.zip"
    with pytest.raises(httpx.HTTPStatusError):
        data.download(tmp_path, url=url)
    assert requests == [url]


def test_download_rejects_unverified_archive(tmp_path, monkeypatch):
    blob, _ = _nested_zip({"train_FD001.txt": b"1 1\n"})
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=blob))
    )
    monkeypatch.setattr(data.httpx, "Client", lambda **kwargs: client)

    with pytest.raises(ValueError, match="hash mismatch"):
        data.download(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.network
def test_real_archive_downloads(tmp_path):  # pragma: no cover
    root = data.download(tmp_path)
    s = data.load_subset("FD001", root)
    assert s.train["unit"].nunique() == 100
