"""Modul pelatihan: split, pipeline, perbandingan 3 model, cross-validation,
evaluasi akhir, dan penyimpanan artifact (joblib + JSON + CSV data uji).

Alur (dipakai sekali, tidak diulang di dashboard):
  1. Muat data, split 80/20 stratified (random_state=42).
  2. Bangun 3 pipeline: Logistic Regression, Random Forest,
     HistGradientBoosting (class_weight="balanced").
  3. Pilih model berdasarkan F1 rata-rata 5-fold cross-validation DI DATA LATIH.
  4. Evaluasi model terpilih (dan semua model) SEKALI di data uji.
  5. Simpan: model_terpilih.joblib, hasil_cv.json, evaluasi_akhir.json,
     data_uji.csv (2.000 baris data uji + skor risiko; dipakai dashboard
     sebagai simulasi mesin).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

from data import FEATURES, TARGET, load_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
NUMERIC = ["Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


def bangun_pipelines() -> dict[str, Pipeline]:
    """Kolom 'Type' dikode OneHot, 5 sensor diskala; semuanya dalam satu Pipeline."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
        ]
    )
    return {
        "Logistic Regression": Pipeline(
            [("pre", pre), ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", ColumnTransformer(
                    [("num", StandardScaler(), NUMERIC),
                     ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])],
                )),
                ("clf", RandomForestClassifier(
                    n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
                )),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("pre", ColumnTransformer(
                    [("num", StandardScaler(), NUMERIC),
                     ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])],
                )),
                ("clf", HistGradientBoostingClassifier(
                    class_weight="balanced", random_state=RANDOM_STATE
                )),
            ]
        ),
    }


def main() -> None:
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    print(f"Data siap: {df.shape[0]} baris.")

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Latih: {X_train.shape[0]} baris, uji: {X_test.shape[0]} baris (stratified, rs={RANDOM_STATE}).")

    pipelines = bangun_pipelines()

    # --- 1) Seleksi model: 5-fold CV F1 di data LATIH --------------------------------
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    hasil_cv: dict[str, dict] = {}
    for nama, pipe in pipelines.items():
        skors = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        hasil_cv[nama] = {
            "f1_rata": round(float(skors.mean()), 4),
            "f1_std": round(float(skors.std()), 4),
            "f1_per_fold": [round(float(s), 4) for s in skors],
        }
        print(f"CV F1 {nama}: {skors.mean():.4f} +/- {skors.std():.4f}")
    nama_terpilih = max(hasil_cv, key=lambda k: hasil_cv[k]["f1_rata"])
    print(f"Model terpilih (F1 CV tertinggi di data latih): {nama_terpilih}")

    # --- 2) Latih ulang semua model di data latih utuh, evaluasi SEKALI di uji -------
    evaluasi: dict[str, dict] = {}
    proba_uji: dict[str, np.ndarray] = {}
    for nama, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        proba_uji[nama] = y_proba
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        # Kurva ROC disederhanakan (~200 titik) tetapi titik terakhir (1, 1) selalu ikut.
        indeks = np.unique(np.r_[np.arange(0, len(fpr), max(1, len(fpr) // 200)), len(fpr) - 1])
        cm = confusion_matrix(y_test, y_pred, normalize="true")
        evaluasi[nama] = {
            "akurasi": round(float((y_pred == y_test).mean()), 4),
            "presisi": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "auc_roc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "confusion_matrix": [[round(float(v), 4) for v in row] for row in cm],
            "roc": {
                "fpr": [round(float(fpr[i]), 5) for i in indeks],
                "tpr": [round(float(tpr[i]), 5) for i in indeks],
            },
        }
        print(
            f"Evaluasi uji {nama}: akurasi={evaluasi[nama]['akurasi']:.4f} "
            f"F1={evaluasi[nama]['f1']:.4f} AUC={evaluasi[nama]['auc_roc']:.4f}"
        )

    # --- 3) Permutation importance model terpilih di data uji ------------------------
    n_repeats = 20
    import_result = permutation_importance(
        pipelines[nama_terpilih], X_test, y_test, n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1
    )
    urut = sorted(
        zip(FEATURES, import_result.importances_mean, import_result.importances_std),
        key=lambda p: p[1],
        reverse=True,
    )
    importance = {k: round(float(m), 4) for k, m, _ in urut}
    importance_std = {k: round(float(s), 4) for k, _, s in urut}

    # --- 4) Skor risiko (P(y) mentah) untuk baris data uji ----------------------------
    # ID mesin hanya label simulasi (bukan fitur model), jadi baru ditambahkan di sini.
    data_uji = X_test.copy()
    data_uji.insert(0, "id_mesin", [f"MES-{i:04d}" for i in range(1, len(data_uji) + 1)])
    data_uji["skor_risiko"] = np.round(proba_uji[nama_terpilih], 4)
    data_uji[TARGET] = y_test
    data_uji.to_csv(MODEL_DIR / "data_uji.csv", index=False)

    # --- 5) Simpan artifact ------------------------------------------------------------
    joblib.dump(pipelines[nama_terpilih], MODEL_DIR / "model_terpilih.joblib")
    hasil_cv["model_terpilih"] = nama_terpilih
    (MODEL_DIR / "hasil_cv.json").write_text(json.dumps(hasil_cv, indent=2), encoding="utf-8")
    (MODEL_DIR / "evaluasi_akhir.json").write_text(
        json.dumps(
            {
                "model_terpilih": nama_terpilih,
                "criteria": f"F1 {CV_FOLDS}-fold cross-validation di data latih",
                "waktu_pelatihan": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "jumlah_baris_uji": int(len(X_test)),
                "model": evaluasi,
                "permutation_importance": importance,
                "permutation_importance_std": importance_std,
                "permutation_n_repeats": n_repeats,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSelesai dalam {time.time() - t0:.1f} detik. Artifact tersimpan di {MODEL_DIR}/")


if __name__ == "__main__":
    main()
