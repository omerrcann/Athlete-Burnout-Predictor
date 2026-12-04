"""Modeli sızıntısız kurguyla değerlendirir ve sonuçları reports/ klasörüne yazar.

Çalıştırma (proje kökünden):
    python -m src.train

Ne yapıyor?
1. Koşu antrenmanlarını SQLite'tan okur.
2. Geçmişe dayalı özellikleri ve "2 dk içinde yorgunluk başlayacak mı?" etiketini üretir.
3. Modelleri iki farklı gruplu çapraz doğrulama ile karşılaştırır:
   - GroupKFold(antrenman): aynı antrenmanın satırları hem train hem testte olmaz.
   - GroupKFold(sporcu):    model, hiç görmediği sporcularda test edilir.
4. Sonuçları, grafikleri ve özellik önemini reports/ klasörüne yazar.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build_dataset

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "burnout_model.db"
REPORT_DIR = ROOT / "reports"
SEED = 42


def load_runs(db_path: Path = DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            """SELECT t.workout_id, w.user_id, t.timestamp_sec, t.heart_rate, t.speed, t.altitude
               FROM Telemetry_Logs t JOIN Workouts w ON w.workout_id = t.workout_id
               WHERE w.sport_type = 'run'
               ORDER BY t.workout_id, t.timestamp_sec""",
            conn,
        )


def models() -> dict:
    return {
        "Dummy (hep pozitif oranı)": DummyClassifier(strategy="prior"),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=SEED,
        ),
    }


def out_of_fold(model, X, y, groups, n_splits=5) -> np.ndarray:
    """Her satır için, o satırın grubunu hiç görmemiş bir modelin tahmini."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
    return oof


def per_fold_ap(y, p, groups, n_splits=5) -> list[float]:
    return [
        average_precision_score(y.iloc[te], p[te])
        for _, te in GroupKFold(n_splits=n_splits).split(p, y, groups)
    ]


def evaluate(data: pd.DataFrame) -> tuple[dict, dict]:
    X, y = data[FEATURES], data["label"]
    results, oofs = {}, {}
    for split_name, groups in [("antrenman", data["workout_id"]), ("sporcu", data["user_id"])]:
        results[split_name] = {}
        n_splits = min(5, groups.nunique())
        # Kural tabanlı referans: "şu anki hız, medyana ne kadar yakın düştü?" (eğitim gerekmez)
        rule = -data["speed_rel_median"].to_numpy()
        candidates = {"Kural: sadece anlık hız oranı": None, **models()}
        for name, model in candidates.items():
            p = rule if model is None else out_of_fold(model, X, y, groups, n_splits)
            aps = per_fold_ap(y, p, groups, n_splits)
            results[split_name][name] = {
                "PR_AUC": round(float(average_precision_score(y, p)), 4),
                "PR_AUC_fold_std": round(float(np.std(aps)), 4),
                "ROC_AUC": round(float(roc_auc_score(y, p)), 4),
            }
            oofs[(split_name, name)] = p
    return results, oofs


def operating_point(y, p, min_precision=0.5) -> dict:
    """Yanlış alarmı sınırlayan bir eşik: kesinlik >= min_precision iken en yüksek duyarlılık."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= min_precision)[0]
    if len(ok) == 0:
        return {}
    i = ok[np.argmax(rec[ok])]
    pred = (p >= thr[i]).astype(int)
    return {
        "esik": round(float(thr[i]), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
    }


def plot_pr(y, oofs, split_name, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for (s, name), p in oofs.items():
        if s != split_name or name.startswith("Dummy"):
            continue
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), color="grey", ls="--", label=f"Rastgele (pozitif oranı={y.mean():.3f})")
    ax.set(xlabel="Recall (yakalanan yorgunluk başlangıçları)", ylabel="Precision (alarmların doğruluğu)",
           title=f"Precision-Recall, GroupKFold ({split_name} bazında)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(data, model_name, path):
    from sklearn.inspection import permutation_importance

    model = models()[model_name]

    # Önem, eğitimde kullanılmayan antrenmanlar üzerinde ölçülüyor
    ids = data["workout_id"].unique()
    rng = np.random.default_rng(SEED)
    test_ids = rng.choice(ids, size=len(ids) // 5, replace=False)
    tr, te = ~data["workout_id"].isin(test_ids), data["workout_id"].isin(test_ids)
    model.fit(data.loc[tr, FEATURES], data.loc[tr, "label"])
    r = permutation_importance(model, data.loc[te, FEATURES], data.loc[te, "label"],
                               scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=-1)
    order = np.argsort(r.importances_mean)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(np.array(FEATURES)[order], r.importances_mean[order], xerr=r.importances_std[order], color="#3b7dd8")
    ax.set(title=f"Permutation importance\n({model_name}, görülmemiş antrenmanlar)",
           xlabel="PR-AUC'deki ortalama düşüş")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    raw = load_runs()
    data = build_dataset(raw)
    y = data["label"]

    summary = {
        "veri": {
            "antrenman": int(data["workout_id"].nunique()),
            "sporcu": int(data["user_id"].nunique()),
            "satir": int(len(data)),
            "pozitif_orani": round(float(y.mean()), 4),
        },
    }
    results, oofs = evaluate(data)
    summary["sonuclar"] = results
    best = max(results["antrenman"], key=lambda k: results["antrenman"][k]["PR_AUC"])
    summary["en_iyi_model"] = best
    summary["calisma_noktasi_precision>=0.5"] = {
        split: operating_point(y, oofs[(split, best)]) for split in ("antrenman", "sporcu")
    }

    plot_pr(y, oofs, "antrenman", REPORT_DIR / "pr_curve_workout.png")
    plot_pr(y, oofs, "sporcu", REPORT_DIR / "pr_curve_athlete.png")
    plot_importance(data, best, REPORT_DIR / "feature_importance.png")

    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
