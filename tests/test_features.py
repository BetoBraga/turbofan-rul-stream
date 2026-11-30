import numpy as np
import pandas as pd

from rulstream.features import build_windows, feature_names, fill_padding, window_features


def _frame():
    return pd.DataFrame(
        {
            "unit": [1] * 5 + [2] * 3,
            "cycle": [1, 2, 3, 4, 5, 1, 2, 3],
            "a": [0.0, 2, 4, 6, 8, 100, 100, 100],
        }
    )


def test_windows_never_cross_engines():
    X, c = build_windows(_frame(), ["a"], window=4)
    assert X.shape == (8, 4, 1)
    # first row of engine 2 sees only itself, never engine 1's tail
    np.testing.assert_array_equal(np.isnan(c[5]), [True, True, True, False])
    assert X[5, -1, 0] == 100


def test_slope_mean_std_are_exact_on_linear_signal():
    X, c = build_windows(_frame(), ["a"], window=4)
    F = window_features(X, c)
    names = feature_names(["a"])
    row = dict(zip(names, F[4], strict=True))  # engine 1, cycle 5, window cycles 2..5
    assert row["a_slope"] == 2.0
    assert row["a_mean"] == 5.0
    assert row["a_last"] == 8.0
    assert np.isclose(row["a_std"], np.std([2, 4, 6, 8]))
    assert row["age"] == 5
    # a single observation has zero slope, not NaN
    assert F[0, names.index("a_slope")] == 0.0


def test_features_from_a_buffer_equal_batch_features():
    X, c = build_windows(_frame(), ["a"], window=4)
    F = window_features(X, c)
    buf = np.full((1, 4, 1), np.nan)
    cyc = np.full((1, 4), np.nan)
    buf[0, 1:, 0] = [4, 6, 8]
    cyc[0, 1:] = [3, 4, 5]
    # truncated history ending at cycle 5 differs from the batch window (which has cycle 2)...
    assert not np.allclose(window_features(buf, cyc), F[4])
    # ...but the full window is identical
    buf[0, 0, 0], cyc[0, 0] = 2, 2
    np.testing.assert_allclose(window_features(buf, cyc), F[4:5])


def test_fill_padding_repeats_first_real_row():
    X, _ = build_windows(_frame(), ["a"], window=4)
    filled = fill_padding(X)
    assert not np.isnan(filled).any()
    np.testing.assert_array_equal(filled[1, :, 0], [0, 0, 0, 2])
