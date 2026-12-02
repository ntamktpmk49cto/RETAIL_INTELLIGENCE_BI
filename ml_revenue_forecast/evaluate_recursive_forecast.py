"""
evaluate_recursive_forecast.py

Backtest du bao nhieu ngay lien tiep (7 va 30 ngay) cho SVR da chon.
- Dung best_model.joblib da fit tren Train + Validation.
- Khong fit lai, khong chon lai mo hinh bang Test.
- Moi cua so forecast bat dau tu mot ngay trong Test, dung doanh thu thuc te
  den ngay truoc origin; sau do cap nhat lag/rolling bang gia tri du bao.
- Cac cua so khong chong lan: sau moi chu ky 7/30 ngay, mo phong cap nhat
  bang doanh thu thuc te va tao mot chu ky du bao moi.
- So sanh SVR voi Naive va Seasonal Naive theo cung cac moc thoi gian.

Chay tu thu muc AI_SemanticSearch:
  & ".\\.venv\\Scripts\\python.exe" ".\\ml_revenue_forecast\\evaluate_recursive_forecast.py"
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_SALES = SCRIPT_DIR / "data" / "raw" / "analytical" / "sales.csv"
PROCESSED_DIR = SCRIPT_DIR / "processed"
MODEL_PATH = SCRIPT_DIR / "artifacts" / "best_model.joblib"
METADATA_PATH = PROCESSED_DIR / "metadata.json"
TEST_PATH = PROCESSED_DIR / "test.csv"
OUTPUT_DIR = SCRIPT_DIR / "model_results" / "recursive_backtest"

TARGET = "Revenue"
DATE = "Date"
HORIZONS = (7, 30)
LAGS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 14, 28)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    denominator = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(
        2.0 * np.abs(y_pred - y_true),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    total_actual = float(np.sum(np.abs(y_true)))
    wape = (
        float(np.sum(np.abs(y_pred - y_true)) / total_actual * 100.0)
        if total_actual > 0 else float("nan")
    )
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "sMAPE_pct": float(np.mean(smape_terms) * 100.0),
        "WAPE_pct": wape,
    }


def build_feature_row(
    forecast_date: pd.Timestamp,
    history: list[float],
    first_date: pd.Timestamp,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Recreate exactly the features defined in preprocessing.py."""
    if len(history) < max(max(LAGS), max(ROLLING_WINDOWS)):
        raise ValueError("Khong du 28 ngay lich su de tao lag/rolling.")

    d = pd.Timestamp(forecast_date)
    dow = int(d.dayofweek)
    day_of_month = int(d.day)
    month = int(d.month)
    quarter = int(d.quarter)
    day_of_year = int(d.dayofyear)
    week_of_year = int(d.isocalendar().week)

    row = {
        "day_of_week": dow,
        "day_of_month": day_of_month,
        "month": month,
        "quarter": quarter,
        "day_of_year": day_of_year,
        "week_of_year": week_of_year,
        "is_weekend": int(dow >= 5),
        "is_month_start": int(d.is_month_start),
        "is_month_end": int(d.is_month_end),
        "time_index": int((d - first_date).days),
        "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
        "month_sin": float(np.sin(2 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * (month - 1) / 12.0)),
        "day_of_year_sin": float(
            np.sin(2 * np.pi * (day_of_year - 1) / 365.25)
        ),
        "day_of_year_cos": float(
            np.cos(2 * np.pi * (day_of_year - 1) / 365.25)
        ),
    }

    hist = np.asarray(history, dtype=float)
    for lag in LAGS:
        row[f"revenue_lag_{lag}"] = float(hist[-lag])

    for window in ROLLING_WINDOWS:
        past_window = hist[-window:]
        row[f"revenue_roll_mean_{window}"] = float(np.mean(past_window))
        # pandas rolling.std() mac dinh ddof=1; dung cung quy tac voi preprocessing.py.
        row[f"revenue_roll_std_{window}"] = float(np.std(past_window, ddof=1))

    missing = [column for column in feature_columns if column not in row]
    if missing:
        raise ValueError(f"Chua tao duoc cac feature: {missing}")

    return pd.DataFrame(
        [[row[column] for column in feature_columns]],
        columns=feature_columns,
    )


def load_inputs():
    for path in [RAW_SALES, TEST_PATH, METADATA_PATH, MODEL_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Khong tim thay: {path}\n"
                "Hay kiem tra da chay preprocessing.py va train_models.py."
            )

    sales = pd.read_csv(RAW_SALES, encoding="utf-8-sig", parse_dates=[DATE])
    test = pd.read_csv(TEST_PATH, encoding="utf-8-sig", parse_dates=[DATE])
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if not {"Date", "Revenue"}.issubset(sales.columns):
        raise ValueError("sales.csv phai co Date va Revenue.")
    if sales[DATE].isna().any() or sales[TARGET].isna().any():
        raise ValueError("sales.csv co Date/Revenue bi thieu hoac khong hop le.")

    sales = sales.sort_values(DATE).reset_index(drop=True)
    expected_dates = pd.date_range(sales[DATE].min(), sales[DATE].max(), freq="D")
    if not pd.DatetimeIndex(sales[DATE]).equals(expected_dates):
        raise ValueError("sales.csv khong con la chuoi ngay lien tuc nhu luc preprocessing.")

    if not test[DATE].is_monotonic_increasing:
        raise ValueError("test.csv khong duoc sap xep tang dan theo Date.")

    # Doi chieu nhan Test trong processed voi sales.csv goc.
    check = test[[DATE, TARGET]].merge(
        sales[[DATE, TARGET]],
        on=DATE,
        how="left",
        suffixes=("_processed", "_raw"),
        validate="one_to_one",
    )
    if check["Revenue_raw"].isna().any():
        raise ValueError("Co ngay trong test.csv khong tim thay trong sales.csv.")
    if not np.allclose(
        check["Revenue_processed"].to_numpy(dtype=float),
        check["Revenue_raw"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError("Revenue trong test.csv khong khop sales.csv goc.")

    feature_columns = metadata.get("feature_columns", [])
    if len(feature_columns) != int(metadata.get("feature_count", -1)):
        raise ValueError("feature_columns trong metadata.json khong khop feature_count.")

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = joblib.load(MODEL_PATH)
    version_warnings = [
        str(item.message)
        for item in captured
        if issubclass(item.category, InconsistentVersionWarning)
    ]

    return sales, test, feature_columns, model, version_warnings


def run_recursive_backtest(
    sales: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    model,
    horizon: int,
) -> tuple[list[dict], list[dict]]:
    actual_dates = pd.DatetimeIndex(sales[DATE])
    actual_values = sales[TARGET].astype(float).to_numpy()
    first_date = pd.Timestamp(actual_dates.min())

    test_start = pd.Timestamp(test[DATE].min())
    test_end = pd.Timestamp(test[DATE].max())
    start_index = int(actual_dates.get_loc(test_start))
    end_index = int(actual_dates.get_loc(test_end))

    prediction_rows: list[dict] = []
    step_rows: list[dict] = []

    # Forecast windows are non-overlapping. At each new origin, actual history
    # up to that origin is considered observable and is used to re-forecast.
    for window_start in range(start_index, end_index + 1, horizon):
        window_end = min(window_start + horizon - 1, end_index)
        model_history = actual_values[:window_start].astype(float).tolist()
        naive_history = actual_values[:window_start].astype(float).tolist()
        seasonal_history = actual_values[:window_start].astype(float).tolist()

        origin_date = actual_dates[window_start] - pd.Timedelta(days=1)

        for absolute_index in range(window_start, window_end + 1):
            forecast_date = pd.Timestamp(actual_dates[absolute_index])
            step_number = absolute_index - window_start + 1

            x_row = build_feature_row(
                forecast_date, model_history, first_date, feature_columns
            )
            svr_prediction = float(np.asarray(model.predict(x_row)).reshape(-1)[0])

            # Recursive Naive: carry forward the last available value.
            naive_prediction = float(naive_history[-1])

            # Recursive Seasonal Naive: reuse the value 7 days before this step.
            seasonal_prediction = float(seasonal_history[-7])

            actual_value = float(actual_values[absolute_index])
            prediction_rows.append(
                {
                    "horizon_days": horizon,
                    "origin_date": origin_date.strftime("%Y-%m-%d"),
                    "Date": forecast_date.strftime("%Y-%m-%d"),
                    "step_ahead": step_number,
                    "actual_Revenue": actual_value,
                    "predicted_SVR": svr_prediction,
                    "predicted_Naive": naive_prediction,
                    "predicted_SeasonalNaive7": seasonal_prediction,
                }
            )

            # Recursive update: future actual is unknown during this window.
            model_history.append(svr_prediction)
            naive_history.append(naive_prediction)
            seasonal_history.append(seasonal_prediction)

    # Horizon-step diagnostics show how errors evolve as the forecast moves
    # farther from the origin.
    pred_df = pd.DataFrame(prediction_rows)
    for step, group in pred_df.groupby("step_ahead"):
        for model_name, column in [
            ("SVR", "predicted_SVR"),
            ("Naive", "predicted_Naive"),
            ("SeasonalNaive7", "predicted_SeasonalNaive7"),
        ]:
            row = {
                "horizon_days": horizon,
                "step_ahead": int(step),
                "model": model_name,
                "rows": int(len(group)),
            }
            row.update(
                metrics(
                    group["actual_Revenue"].to_numpy(dtype=float),
                    group[column].to_numpy(dtype=float),
                )
            )
            step_rows.append(row)

    return prediction_rows, step_rows


def main() -> None:
    print("=" * 78)
    print("BACKTEST DU BAO DE QUY 7/30 NGAY - SVR")
    print("=" * 78)

    sales, test, features, model, version_warnings = load_inputs()
    print(f"So ngay sales.csv : {len(sales):,}")
    print(f'Test              : {test[DATE].min():%Y-%m-%d} -> {test[DATE].max():%Y-%m-%d} ({len(test):,} ngay)')
    print(f"So feature        : {len(features)}")
    print("Mo hinh            : artifacts/best_model.joblib")
    print("Che do             : recursive multi-step; khong dung doanh thu thuc te trong cua so forecast.")

    if version_warnings:
        print("\nCANH BAO PHIEN BAN SCIKIT-LEARN:")
        for message in version_warnings:
            print("-", message)
        print("Nen dung dung phien ban scikit-learn da tao artifact de tranh sai lech tuong thich.")

    all_predictions: list[dict] = []
    all_step_metrics: list[dict] = []
    for horizon in HORIZONS:
        print(f"\nDang backtest horizon {horizon} ngay...")
        predictions, step_metrics = run_recursive_backtest(
            sales, test, features, model, horizon
        )
        all_predictions.extend(predictions)
        all_step_metrics.extend(step_metrics)

    pred_df = pd.DataFrame(all_predictions)
    step_df = pd.DataFrame(all_step_metrics)

    summary_rows = []
    for horizon, horizon_df in pred_df.groupby("horizon_days"):
        for model_name, column in [
            ("SVR", "predicted_SVR"),
            ("Naive", "predicted_Naive"),
            ("SeasonalNaive7", "predicted_SeasonalNaive7"),
        ]:
            row = {
                "horizon_days": int(horizon),
                "model": model_name,
                "forecast_rows": int(len(horizon_df)),
                "forecast_windows": int(horizon_df["origin_date"].nunique()),
            }
            row.update(
                metrics(
                    horizon_df["actual_Revenue"].to_numpy(dtype=float),
                    horizon_df[column].to_numpy(dtype=float),
                )
            )
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["horizon_days", "RMSE"], ascending=[True, True]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_DIR / "recursive_forecast_metrics.csv", index=False, encoding="utf-8-sig")
    step_df.to_csv(OUTPUT_DIR / "recursive_forecast_by_step.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUTPUT_DIR / "recursive_forecast_predictions.csv", index=False, encoding="utf-8-sig")

    lines = [
        "KET QUA BACKTEST DU BAO DE QUY 7/30 NGAY - SVR",
        "Phuong phap: non-overlapping forecast windows; tai moi origin co the cap nhat bang actual history.",
        "Trong tung cua so forecast, cac ngay sau origin duoc cap nhat bang prediction, khong dung actual.",
        f"Test: {test[DATE].min():%Y-%m-%d} -> {test[DATE].max():%Y-%m-%d}",
        "",
        summary_df.to_string(index=False, float_format=lambda value: f"{value:,.4f}"),
        "",
        "Luu y: day la ket qua backtest voi artifact SVR da fit tren Train + Validation.",
        "Khong su dung Test de chon lai mo hinh. Cac chi so nay phan anh du bao nhieu ngay lien tiep,",
        "khac voi rolling one-step-ahead metrics trong model_comparison.csv.",
    ]
    (OUTPUT_DIR / "recursive_forecast_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\nKET QUA TONG HOP:")
    print(summary_df.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    negative_count = int((pred_df["predicted_SVR"] < 0).sum())
    print(f"\nSo du bao SVR am trong backtest: {negative_count}")
    print(f"Da luu bao cao tai: {OUTPUT_DIR}")
    print("- recursive_forecast_metrics.csv")
    print("- recursive_forecast_by_step.csv")
    print("- recursive_forecast_predictions.csv")
    print("- recursive_forecast_summary.txt")
    print("\nHoan tat. Script khong sua sales.csv, processed data hoac model artifact.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nLOI: {exc}")
        raise
