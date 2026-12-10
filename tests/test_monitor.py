import numpy as np

from fraud.features import RAW_INPUT_COLUMNS, build_features
from fraud.monitor import drift_summary, evidently_report, psi_categorical, psi_numeric
from fraud.synthetic import generate


def test_psi_is_zero_for_identical_data():
    values = np.random.default_rng(0).normal(size=5000)
    assert psi_numeric(values, values) < 0.01
    assert psi_categorical(["a", "b", "a"], ["a", "b", "a"]) < 0.01


def test_psi_detects_a_shift():
    rng = np.random.default_rng(0)
    assert psi_numeric(rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)) > 0.2


def test_drift_summary_flags_drifted_sample(tmp_path):
    # Same seed = same card holders; only the drift flag changes the transactions.
    baseline = generate(rows=8000, seed=1)[RAW_INPUT_COLUMNS].sample(frac=1.0, random_state=0)
    reference = build_features(baseline.iloc[:4000])
    same = build_features(baseline.iloc[4000:])
    drifted = build_features(generate(rows=4000, seed=1, drift=True)[RAW_INPUT_COLUMNS])

    assert drift_summary(reference, same)["drifted_features"] == []
    summary = drift_summary(reference, drifted)
    assert {"log_amt", "category"} & set(summary["drifted_features"]), summary

    html = evidently_report(reference.head(1000), drifted.head(1000), tmp_path / "report.html")
    assert html.stat().st_size > 10_000
