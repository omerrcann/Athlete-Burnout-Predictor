"""Özelliklerin gelecekten bilgi sızdırmadığını ve etiketin doğru kurulduğunu test eder.

Veritabanı gerektirmez: sentetik bir koşu antrenmanı üretilir.
"""

import numpy as np
import pandas as pd

from src.features import FEATURES, HORIZON_SEC, add_features_and_label, build_dataset


def synthetic_run(n=400, seed=0, workout_id="w1", user_id="u1"):
    rng = np.random.default_rng(seed)
    ts = 1_000_000 + np.cumsum(rng.integers(4, 9, size=n))  # düzensiz ~6 sn aralık
    hr = 140 + np.linspace(0, 30, n) + rng.normal(0, 2, n)
    speed = 12 + rng.normal(0, 0.4, n)
    speed[300:330] = 8.0  # ortalarda bir yavaşlama
    return pd.DataFrame({
        "workout_id": workout_id, "user_id": user_id, "timestamp_sec": ts,
        "heart_rate": hr, "speed": speed, "altitude": rng.normal(10, 1, n),
    })


def test_features_do_not_use_future():
    """t anından sonraki veriyi tamamen değiştirmek, t'deki özellikleri değiştirmemeli."""
    w = synthetic_run()
    cut = 250
    w2 = w.copy()
    w2.loc[cut + 1:, ["heart_rate", "speed", "altitude"]] = [60, 1.0, 500]

    a = add_features_and_label(w).iloc[: cut + 1][FEATURES]
    b = add_features_and_label(w2).iloc[: cut + 1][FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_label_looks_only_ahead_within_horizon():
    w = add_features_and_label(synthetic_run())
    ts, state, label = w["timestamp_sec"].to_numpy(), w["fatigue_state"].to_numpy(), w["label"].to_numpy()
    for i in range(len(w)):
        future = (ts > ts[i]) & (ts <= ts[i] + HORIZON_SEC)
        assert label[i] == int(state[future].any())


def test_usable_rows_are_not_already_fatigued():
    data = build_dataset(synthetic_run())
    assert (data["fatigue_state"] == 0).all()
    assert data[FEATURES].notna().all().all()


def test_sensor_errors_are_cleaned():
    w = synthetic_run()
    w.loc[50, "heart_rate"] = 250
    w.loc[60, "speed"] = 170
    out = add_features_and_label(w)
    assert out["heart_rate"].max() <= 220
    assert out["speed"].max() <= 30
