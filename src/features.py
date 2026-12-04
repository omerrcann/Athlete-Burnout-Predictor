"""Sızıntısız (leakage-free) özellik ve etiket üretimi.

Temel kural: t anındaki ÖZELLİKLER yalnızca t ve öncesindeki ölçümlerden hesaplanır,
ETİKET ise t'den SONRAKİ ölçümlerden gelir. Böylece model gerçekte de sahip olacağı
bilgiyle, yani geçmişe bakarak geleceği tahmin etmeye çalışır.

Endomondo verisinde ölçümler düzensiz aralıklıdır (~6 sn), bu yüzden pencereler ölçüm
sayısıyla değil gerçek zamanla (saniye) tanımlanır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Sensör hatası sayılacak değerler (koşu için)
HR_RANGE = (40, 220)       # bpm
SPEED_MAX_RUN = 30.0       # km/h, bunun üstü GPS sıçraması

# Yorgunluk durumu tanımı
WARMUP_SEC = 10 * 60       # ilk 10 dk ısınma: referanslar henüz oturmadı
SMOOTH_SEC = 60            # anlık durum için 60 sn'lik geriye dönük ortalama
HR_HIGH = 0.85             # nabız, o ana kadarki en yüksek nabzın %85'i ve üstü
SPEED_LOW = 0.80           # hız, o ana kadarki medyan hızın %80'inin altı
HORIZON_SEC = 120          # "önümüzdeki 2 dakika içinde yorgunluk başlayacak mı?"

FEATURES = [
    "hr_60", "speed_60", "hr_180", "speed_180",
    "hr_slope_120", "speed_slope_120", "alt_change_120",
    "hr_std_120", "speed_std_120",
    "hr_rel_max", "speed_rel_median", "cardiac_drift", "elapsed_min",
]


def clean_workout(w: pd.DataFrame) -> pd.DataFrame:
    """Sensör hatalarını NaN yapıp önceki geçerli değerle doldurur."""
    w = w.sort_values("timestamp_sec").drop_duplicates("timestamp_sec").copy()
    w.loc[~w["heart_rate"].between(*HR_RANGE), "heart_rate"] = np.nan
    w.loc[(w["speed"] < 0) | (w["speed"] > SPEED_MAX_RUN), "speed"] = np.nan
    w[["heart_rate", "speed", "altitude"]] = w[["heart_rate", "speed", "altitude"]].ffill().bfill()
    return w


def _trailing(s: pd.Series, t: pd.DatetimeIndex, sec: int, how: str) -> pd.Series:
    """Zaman tabanlı GERİYE DÖNÜK pencere: [t - sec, t]. Gelecek asla dahil değil."""
    r = pd.Series(s.to_numpy(), index=t).rolling(f"{sec}s", min_periods=1)
    return pd.Series(getattr(r, how)().to_numpy(), index=s.index)


def _value_ago(s: pd.Series, ts: np.ndarray, sec: int) -> pd.Series:
    """Her t için t - sec anındaki (veya hemen öncesindeki) değer."""
    idx = np.searchsorted(ts, ts - sec, side="right") - 1
    idx = np.clip(idx, 0, None)
    return pd.Series(s.to_numpy()[idx], index=s.index)


def add_features_and_label(w: pd.DataFrame) -> pd.DataFrame:
    """Tek bir antrenmana özellikleri, yorgunluk durumunu ve tahmin etiketini ekler."""
    w = clean_workout(w)
    ts = w["timestamp_sec"].to_numpy()
    t = pd.to_datetime(ts, unit="s")
    elapsed = ts - ts[0]

    hr60 = _trailing(w["heart_rate"], t, SMOOTH_SEC, "mean")
    sp60 = _trailing(w["speed"], t, SMOOTH_SEC, "mean")

    # Referanslar da nedensel: "o ana kadarki" maksimum / medyan
    hr_max_sofar = hr60.cummax()
    speed_median_sofar = w["speed"].expanding().median()

    w["hr_60"], w["speed_60"] = hr60, sp60
    w["hr_180"] = _trailing(w["heart_rate"], t, 180, "mean")
    w["speed_180"] = _trailing(w["speed"], t, 180, "mean")
    w["hr_slope_120"] = hr60 - _value_ago(hr60, ts, 120)
    w["speed_slope_120"] = sp60 - _value_ago(sp60, ts, 120)
    w["alt_change_120"] = w["altitude"] - _value_ago(w["altitude"], ts, 120)
    w["hr_std_120"] = _trailing(w["heart_rate"], t, 120, "std").fillna(0)
    w["speed_std_120"] = _trailing(w["speed"], t, 120, "std").fillna(0)
    w["hr_rel_max"] = hr60 / hr_max_sofar
    w["speed_rel_median"] = sp60 / speed_median_sofar.replace(0, np.nan)

    # Kardiyak kayma: aynı hız için nabız zamanla artıyor mu? (nabız/hız oranının
    # ısınma dönemi medyanına göre değişimi; ısınma bitene kadar o ana kadarki medyan)
    eff = hr60 / sp60.replace(0, np.nan)
    warm = elapsed <= WARMUP_SEC
    baseline = eff.where(warm).expanding().median().ffill()
    w["cardiac_drift"] = eff / baseline
    w["elapsed_min"] = elapsed / 60

    # Yorgunluk DURUMU (j anı için, yalnızca j ve öncesine bakarak)
    w["fatigue_state"] = (
        (elapsed >= WARMUP_SEC)
        & (hr60 >= HR_HIGH * hr_max_sofar)
        & (w["speed_rel_median"] < SPEED_LOW)
    ).astype(int)

    # ETİKET: t anında yorgun değilken (t, t + 2 dk] içinde yorgunluk başlıyor mu?
    state = w["fatigue_state"].to_numpy()
    csum = np.concatenate([[0], np.cumsum(state)])
    start = np.arange(len(ts)) + 1                                  # t'den sonraki ilk ölçüm
    end = np.searchsorted(ts, ts + HORIZON_SEC, side="right")       # t + 2 dk'ya kadar
    w["label"] = ((csum[end] - csum[start]) > 0).astype(int)

    # Yalnızca anlamlı satırlar: ısınma bitti, şu an yorgun değil, 2 dk'lık gelecek veride var
    w["usable"] = (elapsed >= WARMUP_SEC) & (state == 0) & (ts + HORIZON_SEC <= ts[-1])
    return w


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Tüm antrenmanlar için özellik + etiket tablosu (yalnızca kullanılabilir satırlar)."""
    parts = [add_features_and_label(g) for _, g in df.groupby("workout_id", sort=False)]
    out = pd.concat(parts, ignore_index=True)
    out = out[out["usable"]].dropna(subset=FEATURES)
    return out.reset_index(drop=True)
