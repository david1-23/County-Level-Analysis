import numpy as np
import pandas as pd

import analyse_county as ac


def test_cleaning_drops_duplicates_and_bad_numbers(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({
        "county": [" nairobi", "Nairobi", "Kilifi", "Turkana"],
        "y": ["10", "10", "x", "5"],
        "x": [1, 1, 2, 3],
    }).to_csv(p, index=False)
    df, rep = ac.load_and_clean(p, "y", ["x"])
    assert rep["duplicates_dropped"] == 1
    assert rep["incomplete_dropped"] == 1
    assert sorted(df["county"]) == ["Nairobi", "Turkana"]


def test_regression_recovers_known_slope():
    x = np.arange(1, 41, dtype=float)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": x, "y": 2 + 3 * x + rng.normal(0, 0.01, 40)})
    model = ac.run_regression(df, "y", ["x"])
    assert abs(model.params["x"] - 3) < 0.01


def test_limits_note_warns_on_demo_data():
    x = np.arange(1, 21, dtype=float)
    df = pd.DataFrame({"x": x, "y": x * 2 + np.random.default_rng(1).normal(0, 1, 20)})
    model = ac.run_regression(df, "y", ["x"])
    note = ac.limits_note(model, {"rows_used": 20, "rows_read": 20, "duplicates_dropped": 0, "incomplete_dropped": 0}, "y", ["x"], demo=True)
    assert "DEMO" in note and "Correlation is not cause" in note
