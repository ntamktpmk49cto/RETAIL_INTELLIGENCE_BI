"""
train_deployment_model.py

Tao artifact SVR danh cho TRIỂN KHAI sau khi da hoan tat danh gia holdout Test.

Khac voi artifacts/best_model.joblib (fit tren Train + Validation),
artifact nay duoc fit tren toan bo features_all.csv (Train + Validation + Test)
de du bao cac ngay sau ngay cuoi cung cua dataset.

QUAN TRONG:
- Khong dung artifact nay de tinh lai hay bao cao ket qua Test.
- Ket qua holdout Test trong model_results/model_comparison.csv duoc giu nguyen.
- Khong ghi de best_model.joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"

DATE_COL = "Date"
TARGET_COL = "Revenue"


def main() -> None:
    features_path = PROCESSED_DIR / "features_all.csv"
    prep_metadata_path = PROCESSED_DIR / "metadata.json"

    if not features_path.is_file():
        raise FileNotFoundError(
            f"Khong tim thay {features_path}. Hay chay preprocessing.py truoc."
        )
    if not prep_metadata_path.is_file():
        raise FileNotFoundError(f"Khong tim thay {prep_metadata_path}.")

    data = pd.read_csv(features_path, encoding="utf-8-sig")
    data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce")

    prep_metadata = json.loads(
        prep_metadata_path.read_text(encoding="utf-8")
    )
    feature_columns = prep_metadata.get("feature_columns", [])

    if not feature_columns:
        raise ValueError("metadata.json khong co danh sach feature_columns.")

    required = set(feature_columns) | {DATE_COL, TARGET_COL}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"features_all.csv thieu cot: {missing}")

    if data[DATE_COL].isna().any():
        raise ValueError("features_all.csv co Date khong hop le.")
    if data[TARGET_COL].isna().any():
        raise ValueError("features_all.csv co Revenue bi thieu.")
    if data[feature_columns].isna().any().any():
        raise ValueError("features_all.csv con feature bi thieu.")
    if not data[DATE_COL].is_monotonic_increasing:
        raise ValueError("features_all.csv phai duoc sap xep tang dan theo Date.")

    X = data[feature_columns].astype(float)
    y = data[TARGET_COL].astype(float)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature co gia tri NaN/inf.")
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("Revenue co gia tri NaN/inf.")

    # Cau hinh duoc chon truoc do bang Validation RMSE:
    # SVR RBF, C=1.0, epsilon=0.1, gamma='scale'.
    # Ca X va y duoc chuan hoa trong artifact.
    model = TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("x_scaler", StandardScaler()),
                (
                    "model",
                    SVR(
                        kernel="rbf",
                        C=1.0,
                        epsilon=0.1,
                        gamma="scale",
                    ),
                ),
            ]
        ),
        transformer=StandardScaler(),
    )

    print("=" * 72)
    print("HUAN LUYEN SVR DEPLOYMENT MODEL")
    print("=" * 72)
    print(f"So dong: {len(data):,}")
    print(f"So feature: {len(feature_columns)}")
    print(
        f"Khoang du lieu: {data[DATE_COL].min():%Y-%m-%d} -> "
        f"{data[DATE_COL].max():%Y-%m-%d}"
    )
    print("Cau hinh: RBF, C=1.0, epsilon=0.1, gamma=scale")
    print("Muc dich: fit tren toan bo lich su de du bao tuong lai.")

    model.fit(X, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "svr_deployment.joblib"
    metadata_path = ARTIFACT_DIR / "svr_deployment_metadata.json"

    joblib.dump(model, model_path)

    deployment_metadata = {
        "model_name": "SVR",
        "kernel": "rbf",
        "C": 1.0,
        "epsilon": 0.1,
        "gamma": "scale",
        "target": TARGET_COL,
        "date_column": DATE_COL,
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "training_rows": int(len(data)),
        "training_start": data[DATE_COL].min().strftime("%Y-%m-%d"),
        "training_end": data[DATE_COL].max().strftime("%Y-%m-%d"),
        "training_source": "processed/features_all.csv",
        "purpose": "deployment_forecasting_only",
        "selection_method": "Selected previously using validation RMSE",
        "holdout_test_metrics_file": "model_results/model_comparison.csv",
        "sklearn_version": sklearn.__version__,
        "note": (
            "Artifact nay da fit tren toan bo du lieu, bao gom ca giai doan Test. "
            "Chi dung de du bao cac ngay sau training_end. Khong dung artifact nay "
            "de tinh lai hoac bao cao ket qua holdout Test."
        ),
    }
    metadata_path.write_text(
        json.dumps(deployment_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDA TAO ARTIFACT:")
    print(f"- {model_path}")
    print(f"- {metadata_path}")
    print(f"Scikit-learn: {sklearn.__version__}")
    print("\nKhong ghi de best_model.joblib hoac cac bao cao Test cu.")


if __name__ == "__main__":
    main()
