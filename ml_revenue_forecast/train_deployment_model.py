"""
Tạo artifact SVR dành cho triển khai dự báo sau khi dữ liệu đã được tiền xử lý.

Artifact deployment được fit trên toàn bộ features_all.csv. Không dùng artifact
này để tính lại các chỉ số holdout Test cũ.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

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


def train_deployment_model() -> dict[str, Any]:
    """Fit SVR từ features_all.csv, lưu artifact và metadata theo cách an toàn."""
    features_path = PROCESSED_DIR / "features_all.csv"
    prep_metadata_path = PROCESSED_DIR / "metadata.json"
    if not features_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {features_path}. Hãy tiền xử lý dữ liệu trước.")
    if not prep_metadata_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {prep_metadata_path}.")

    data = pd.read_csv(features_path, encoding="utf-8-sig")
    data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce")
    prep_metadata = json.loads(prep_metadata_path.read_text(encoding="utf-8"))
    feature_columns = prep_metadata.get("feature_columns", [])
    if not feature_columns:
        raise ValueError("metadata.json không có danh sách feature_columns.")

    required = set(feature_columns) | {DATE_COL, TARGET_COL}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"features_all.csv thiếu cột: {missing}")
    if data[DATE_COL].isna().any() or data[TARGET_COL].isna().any() or data[feature_columns].isna().any().any():
        raise ValueError("features_all.csv còn ngày, Revenue hoặc feature bị thiếu.")
    if not data[DATE_COL].is_monotonic_increasing:
        raise ValueError("features_all.csv phải được sắp xếp tăng dần theo Date.")

    X = data[feature_columns].astype(float)
    y = data[TARGET_COL].astype(float)
    if not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("features_all.csv có giá trị NaN/inf.")

    model = TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("x_scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
            ]
        ),
        transformer=StandardScaler(),
    )
    model.fit(X, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "svr_deployment.joblib"
    metadata_path = ARTIFACT_DIR / "svr_deployment_metadata.json"
    metadata = {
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
            "Artifact này được fit trên toàn bộ dữ liệu hiện có để dự báo sau training_end. "
            "Không dùng artifact này để tính lại hoặc báo cáo các chỉ số holdout Test cũ."
        ),
    }

    model_fd, model_tmp = tempfile.mkstemp(prefix="svr_deployment_", suffix=".tmp", dir=ARTIFACT_DIR)
    metadata_fd, metadata_tmp = tempfile.mkstemp(prefix="svr_metadata_", suffix=".tmp", dir=ARTIFACT_DIR)
    os.close(model_fd)
    os.close(metadata_fd)
    try:
        joblib.dump(model, model_tmp)
        Path(metadata_tmp).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(model_tmp, model_path)
        os.replace(metadata_tmp, metadata_path)
    finally:
        for temp_path in (model_tmp, metadata_tmp):
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return metadata


def main() -> None:
    metadata = train_deployment_model()
    print("=" * 72)
    print("ĐÃ HUẤN LUYỆN SVR DEPLOYMENT MODEL")
    print(f"Số dòng: {metadata['training_rows']:,}")
    print(f"Số feature: {metadata['feature_count']}")
    print(f"Khoảng dữ liệu: {metadata['training_start']} -> {metadata['training_end']}")
    print(f"Scikit-learn: {metadata['sklearn_version']}")
    print(f"Artifact: {ARTIFACT_DIR / 'svr_deployment.joblib'}")
    print("Không ghi đè best_model.joblib hoặc các chỉ số holdout Test cũ.")


if __name__ == "__main__":
    main()
