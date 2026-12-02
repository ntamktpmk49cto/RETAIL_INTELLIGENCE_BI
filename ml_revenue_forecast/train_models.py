"""
train_models.py
Huấn luyện và so sánh Decision Tree, SVR, ANN trên dataset DATATHON 2026.

Nguyên tắc:
- Đọc các tập train/validation/test đã tạo bởi preprocessing.py.
- Không xáo trộn dữ liệu theo thời gian.
- Chọn siêu tham số bằng validation (không dùng test).
- Sau khi chọn cấu hình, fit lại trên train + validation rồi mới đánh giá test.
- SVR và ANN được chuẩn hóa X và y bên trong Pipeline/TransformedTargetRegressor.
- Có baseline Naive và Seasonal Naive để đánh giá giá trị thực tế của ML.
- Đánh giá theo rolling one-step-ahead: ở mỗi ngày dự báo, các lag có thể dùng
  doanh thu thực tế của những ngày trước đó. Dự báo nhiều ngày tương lai liên tục
  sẽ cần cơ chế recursive riêng, không phải chức năng của script này.
"""

from __future__ import annotations

import json
import itertools
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"
RESULT_DIR = BASE_DIR / "model_results"
RANDOM_STATE = 42
TARGET_COL = "Revenue"
DATE_COL = "Date"


def print_header(message: str) -> None:
    print("\n" + "=" * 78)
    print(message)
    print("=" * 78)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    required_files = [
        PROCESSED_DIR / "train.csv",
        PROCESSED_DIR / "validation.csv",
        PROCESSED_DIR / "test.csv",
        PROCESSED_DIR / "metadata.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy các file đầu vào sau:\n- "
            + "\n- ".join(missing)
            + "\nHãy chạy preprocessing.py trước."
        )

    train = pd.read_csv(PROCESSED_DIR / "train.csv", parse_dates=[DATE_COL])
    validation = pd.read_csv(PROCESSED_DIR / "validation.csv", parse_dates=[DATE_COL])
    test = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=[DATE_COL])
    metadata = json.loads((PROCESSED_DIR / "metadata.json").read_text(encoding="utf-8"))

    feature_columns = metadata.get("feature_columns")
    if not feature_columns:
        feature_file = PROCESSED_DIR / "feature_columns.json"
        if feature_file.exists():
            loaded = json.loads(feature_file.read_text(encoding="utf-8"))
            feature_columns = loaded.get("feature_columns", loaded)
    if not feature_columns:
        raise ValueError("Không tìm thấy danh sách feature trong metadata.json.")

    for name, frame in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        needed = set(feature_columns) | {TARGET_COL, DATE_COL}
        absent = sorted(needed - set(frame.columns))
        if absent:
            raise ValueError(f"Tập {name} thiếu cột: {absent}")
        if frame[DATE_COL].isna().any():
            raise ValueError(f"Tập {name} có Date không hợp lệ.")
        if frame[TARGET_COL].isna().any():
            raise ValueError(f"Tập {name} có Revenue bị thiếu.")
        if frame[feature_columns].isna().any().any():
            cols = frame[feature_columns].columns[
                frame[feature_columns].isna().any()
            ].tolist()
            raise ValueError(f"Tập {name} có feature bị thiếu: {cols}")
        if not np.isfinite(frame[feature_columns].to_numpy(dtype=float)).all():
            raise ValueError(f"Tập {name} có feature vô hạn hoặc không hữu hạn.")
        if not np.isfinite(frame[TARGET_COL].to_numpy(dtype=float)).all():
            raise ValueError(f"Tập {name} có Revenue vô hạn hoặc không hữu hạn.")
        if not frame[DATE_COL].is_monotonic_increasing:
            raise ValueError(f"Tập {name} không được sắp xếp tăng dần theo Date.")

    if train[DATE_COL].max() >= validation[DATE_COL].min():
        raise ValueError("Mốc thời gian Train/Validation bị chồng lấn.")
    if validation[DATE_COL].max() >= test[DATE_COL].min():
        raise ValueError("Mốc thời gian Validation/Test bị chồng lấn.")

    return train, validation, test, list(feature_columns), metadata


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)

    denominator = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(
        2.0 * np.abs(y_pred - y_true),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    smape = float(np.mean(smape_terms) * 100.0)

    return {
        "MAE": float(mae),
        "RMSE": rmse,
        "R2": float(r2),
        "sMAPE_pct": smape,
    }


def make_svr(params: dict[str, Any]) -> TransformedTargetRegressor:
    regressor = Pipeline(
        steps=[
            ("x_scaler", StandardScaler()),
            (
                "model",
                SVR(
                    kernel="rbf",
                    C=params["C"],
                    epsilon=params["epsilon"],
                    gamma="scale",
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
    )


def make_ann(params: dict[str, Any]) -> TransformedTargetRegressor:
    regressor = Pipeline(
        steps=[
            ("x_scaler", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=params["hidden_layer_sizes"],
                    activation="relu",
                    solver="adam",
                    alpha=params["alpha"],
                    learning_rate_init=0.001,
                    max_iter=2000,
                    early_stopping=False,
                    n_iter_no_change=40,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
    )


def candidate_configs() -> dict[str, list[dict[str, Any]]]:
    dt_configs = [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in itertools.product([4, 8, 12, None], [5, 15])
    ]
    svr_configs = [
        {"C": c, "epsilon": epsilon}
        for c, epsilon in itertools.product([1.0, 10.0, 100.0], [0.05, 0.1])
    ]
    ann_configs = [
        {"hidden_layer_sizes": hidden, "alpha": alpha}
        for hidden, alpha in itertools.product([(32,), (64,), (64, 32)], [0.0001, 0.001])
    ]
    return {
        "DecisionTree": dt_configs,
        "SVR": svr_configs,
        "ANN_MLP": ann_configs,
    }


def make_model(model_name: str, params: dict[str, Any]):
    if model_name == "DecisionTree":
        return DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
    if model_name == "SVR":
        return make_svr(params)
    if model_name == "ANN_MLP":
        return make_ann(params)
    raise ValueError(f"Model không được hỗ trợ: {model_name}")


def add_baseline_rows(
    rows: list[dict[str, Any]],
    split_name: str,
    frame: pd.DataFrame,
) -> None:
    y = frame[TARGET_COL].to_numpy(dtype=float)
    for model_name, lag_col in [
        ("Baseline_Naive_lag1", "revenue_lag_1"),
        ("Baseline_SeasonalNaive_lag7", "revenue_lag_7"),
    ]:
        if lag_col not in frame.columns:
            continue
        pred = frame[lag_col].to_numpy(dtype=float)
        row = {"model": model_name, "split": split_name, "params": "baseline"}
        row.update(regression_metrics(y, pred))
        rows.append(row)


def main() -> None:
    print_header("HUẤN LUYỆN VÀ SO SÁNH DT / SVR / ANN - DATATHON 2026")

    train, validation, test, features, metadata = load_data()
    print(f"Train      : {len(train):,} dòng | {train[DATE_COL].min().date()} -> {train[DATE_COL].max().date()}")
    print(f"Validation : {len(validation):,} dòng | {validation[DATE_COL].min().date()} -> {validation[DATE_COL].max().date()}")
    print(f"Test       : {len(test):,} dòng | {test[DATE_COL].min().date()} -> {test[DATE_COL].max().date()}")
    print(f"Số feature : {len(features)}")
    print("Chế độ     : rolling one-step-ahead; không shuffle.")
    print("Tiêu chí chọn cấu hình: RMSE thấp nhất trên Validation.")

    X_train = train[features].astype(float)
    y_train = train[TARGET_COL].astype(float)
    X_val = validation[features].astype(float)
    y_val = validation[TARGET_COL].astype(float)
    X_test = test[features].astype(float)
    y_test = test[TARGET_COL].astype(float)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    search_rows: list[dict[str, Any]] = []
    best_models: dict[str, Any] = {}
    best_params: dict[str, dict[str, Any]] = {}
    best_validation_metrics: dict[str, dict[str, float]] = {}

    configs_by_model = candidate_configs()

    for model_name, configs in configs_by_model.items():
        print_header(f"TUNING {model_name} - {len(configs)} CẤU HÌNH")
        best_rmse = float("inf")
        best_model = None
        best_config: dict[str, Any] | None = None
        best_metrics: dict[str, float] | None = None

        for index, params in enumerate(configs, start=1):
            model = make_model(model_name, params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(X_train, y_train)
            convergence_warning = any(
                issubclass(item.category, ConvergenceWarning) for item in caught
            )
            predictions = model.predict(X_val)
            metrics = regression_metrics(y_val.to_numpy(), predictions)

            row = {
                "model": model_name,
                "candidate": index,
                "params": json.dumps(params, ensure_ascii=False, default=str),
                "convergence_warning": convergence_warning,
            }
            row.update(metrics)
            search_rows.append(row)

            print(
                f"[{index:02d}/{len(configs):02d}] "
                f"RMSE={metrics['RMSE']:,.2f} | "
                f"MAE={metrics['MAE']:,.2f} | "
                f"convergence_warning={convergence_warning} | params={params}"
            )

            if metrics["RMSE"] < best_rmse:
                best_rmse = metrics["RMSE"]
                best_model = model
                best_config = params
                best_metrics = metrics

        if best_model is None or best_config is None or best_metrics is None:
            raise RuntimeError(f"Không tìm được cấu hình phù hợp cho {model_name}.")

        best_models[model_name] = best_model
        best_params[model_name] = best_config
        best_validation_metrics[model_name] = best_metrics
        print(
            f"=> BEST {model_name}: Validation RMSE={best_rmse:,.2f}; "
            f"params={best_config}"
        )

    # Lưu toàn bộ kết quả tuning trên validation.
    search_df = pd.DataFrame(search_rows).sort_values(
        ["model", "RMSE"], ascending=[True, True]
    )
    search_df.to_csv(RESULT_DIR / "hyperparameter_search_validation.csv", index=False, encoding="utf-8-sig")

    # Refit cấu hình tốt nhất của mỗi họ mô hình trên Train + Validation.
    combined = pd.concat([train, validation], ignore_index=True)
    X_combined = combined[features].astype(float)
    y_combined = combined[TARGET_COL].astype(float)

    comparison_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    # Validation metrics của cấu hình tốt nhất theo từng họ.
    for model_name, metrics in best_validation_metrics.items():
        row = {
            "model": model_name,
            "selected_params": json.dumps(best_params[model_name], ensure_ascii=False, default=str),
            "selection_split": "validation",
        }
        row.update({f"validation_{k}": v for k, v in metrics.items()})
        comparison_rows.append(row)

    # Refit và đánh giá một lần trên Test.
    test_model_metrics: dict[str, dict[str, float]] = {}
    test_predictions_by_model: dict[str, np.ndarray] = {}
    final_convergence_status: dict[str, bool] = {}

    for model_name in configs_by_model:
        print_header(f"REFIT + TEST: {model_name}")
        final_model = make_model(model_name, best_params[model_name])
        with warnings.catch_warnings(record=True) as final_warnings:
            warnings.simplefilter("always")
            final_model.fit(X_combined, y_combined)
        final_convergence_warning = any(
            issubclass(item.category, ConvergenceWarning)
            for item in final_warnings
        )

        test_predictions = final_model.predict(X_test)
        metrics = regression_metrics(y_test.to_numpy(), test_predictions)
        test_model_metrics[model_name] = metrics
        test_predictions_by_model[model_name] = test_predictions
        final_convergence_status[model_name] = final_convergence_warning

        joblib.dump(final_model, ARTIFACT_DIR / f"{model_name.lower()}_best.joblib")
        print(
            f"TEST: MAE={metrics['MAE']:,.2f} | RMSE={metrics['RMSE']:,.2f} | "
            f"R2={metrics['R2']:.4f} | sMAPE={metrics['sMAPE_pct']:.2f}%"
        )

        for row in comparison_rows:
            if row["model"] == model_name:
                row.update({f"test_{k}": v for k, v in metrics.items()})
                break

        prediction_frames.append(
            pd.DataFrame(
                {
                    "Date": test[DATE_COL].dt.strftime("%Y-%m-%d"),
                    "actual_Revenue": y_test.to_numpy(),
                    f"predicted_{model_name}": test_predictions,
                }
            )
        )

    # Baseline metrics on validation/test; baseline never requires fitting.
    baseline_rows: list[dict[str, Any]] = []
    add_baseline_rows(baseline_rows, "validation", validation)
    add_baseline_rows(baseline_rows, "test", test)
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(RESULT_DIR / "baseline_metrics.csv", index=False, encoding="utf-8-sig")

    # Chọn winner trong 3 thuật toán ML theo Validation RMSE.
    winner_name = min(
        best_validation_metrics,
        key=lambda name: best_validation_metrics[name]["RMSE"],
    )
    winner_model_path = ARTIFACT_DIR / f"{winner_name.lower()}_best.joblib"
    joblib.dump(joblib.load(winner_model_path), ARTIFACT_DIR / "best_model.joblib")

    # Tổng hợp dự báo test để phục vụ biểu đồ/đánh giá sau này.
    prediction_output = pd.DataFrame(
        {
            "Date": test[DATE_COL].dt.strftime("%Y-%m-%d"),
            "actual_Revenue": y_test.to_numpy(),
        }
    )
    for model_name, predictions in test_predictions_by_model.items():
        prediction_output[f"predicted_{model_name}"] = predictions

    for lag_col, baseline_name in [
        ("revenue_lag_1", "predicted_Baseline_Naive_lag1"),
        ("revenue_lag_7", "predicted_Baseline_SeasonalNaive_lag7"),
    ]:
        if lag_col in test.columns:
            prediction_output[baseline_name] = test[lag_col].to_numpy(dtype=float)

    prediction_output.to_csv(
        RESULT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "validation_RMSE", ascending=True
    )
    comparison_df.to_csv(
        RESULT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )

    winner_info = {
        "winner_among_ml_models": winner_name,
        "selection_metric": "validation_RMSE",
        "selected_params": best_params[winner_name],
        "validation_metrics": best_validation_metrics[winner_name],
        "test_metrics_after_refit_on_train_plus_validation": test_model_metrics[winner_name],
        "ann_convergence_warning_after_refit": final_convergence_status.get("ANN_MLP", False),
        "training_rows_after_refit": int(len(combined)),
        "test_rows": int(len(test)),
        "forecast_evaluation_mode": "rolling_one_step_ahead",
        "feature_count": len(features),
        "target": TARGET_COL,
        "date_column": DATE_COL,
        "test_was_used_for_model_selection": False,
        "note": (
            "Winner is selected among DecisionTree, SVR, ANN_MLP using validation RMSE. "
            "Compare against baseline_metrics.csv before claiming ML improves over naive forecasts. "
            "Test features use actual prior-day revenue for rolling one-step-ahead evaluation."
        ),
    }
    (RESULT_DIR / "best_model_metadata.json").write_text(
        json.dumps(winner_info, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print_header("KẾT QUẢ TỔNG HỢP")
    display_cols = [
        "model",
        "validation_RMSE",
        "test_MAE",
        "test_RMSE",
        "test_R2",
        "test_sMAPE_pct",
    ]
    print(comparison_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"\nMô hình ML được chọn theo Validation RMSE: {winner_name}")
    print("Lưu ý: kiểm tra baseline_metrics.csv để so sánh với Naive/Seasonal Naive.")
    print(f"\nArtifacts: {ARTIFACT_DIR}")
    print(f"Results  : {RESULT_DIR}")
    print("\nHoàn tất. Dữ liệu raw và các module cũ không bị thay đổi.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nLOI: {exc}")
        raise
