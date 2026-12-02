r"""
predict.py

Du bao doanh thu 7 hoac 30 ngay lien tiep bang SVR deployment model.

Chay tu thu muc AI_SemanticSearch:
    & ".\.venv\Scripts\python.exe" ".\ml_revenue_forecast\predict.py" --days 7
    & ".\.venv\Scripts\python.exe" ".\ml_revenue_forecast\predict.py" --days 30

Import tu Streamlit:
    from ml_revenue_forecast.predict import forecast_revenue
    forecast_df = forecast_revenue(7)

Luu y:
- Forecast la recursive: prediction ngay truoc duoc dua vao history de tao lag/rolling.
- Khong su dung doanh thu thuc te tuong lai.
- DATATHON 2026 la du lieu mo phong TMĐT thoi trang Viet Nam, khong dai dien
  doanh thu hien tai cua mot nha ban le thuc te.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn


BASE_DIR = Path(__file__).resolve().parent
RAW_SALES_PATH = BASE_DIR / "data" / "raw" / "analytical" / "sales.csv"
PROCESSED_DIR = BASE_DIR / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"
OUTPUT_DIR = BASE_DIR / "forecasts"

MODEL_PATH = ARTIFACT_DIR / "svr_deployment.joblib"
MODEL_METADATA_PATH = ARTIFACT_DIR / "svr_deployment_metadata.json"
PREPROCESSING_METADATA_PATH = PROCESSED_DIR / "metadata.json"

DATE_COL = "Date"
TARGET_COL = "Revenue"
LAGS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 14, 28)


def _load_resources():
    paths = [
        RAW_SALES_PATH,
        MODEL_PATH,
        MODEL_METADATA_PATH,
        PREPROCESSING_METADATA_PATH,
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Khong tim thay {path}\n"
                "Hay chay preprocessing.py va train_deployment_model.py truoc."
            )

    sales = pd.read_csv(RAW_SALES_PATH, encoding="utf-8-sig")
    if not {DATE_COL, TARGET_COL}.issubset(sales.columns):
        raise ValueError("sales.csv phai co hai cot Date va Revenue.")

    sales[DATE_COL] = pd.to_datetime(sales[DATE_COL], errors="coerce")
    sales[TARGET_COL] = pd.to_numeric(sales[TARGET_COL], errors="coerce")
    if sales[DATE_COL].isna().any() or sales[TARGET_COL].isna().any():
        raise ValueError("sales.csv co Date/Revenue bi thieu hoac khong hop le.")

    sales = sales.sort_values(DATE_COL).reset_index(drop=True)
    if sales[DATE_COL].duplicated().any():
        raise ValueError("sales.csv co Date bi trung.")

    expected_dates = pd.date_range(
        sales[DATE_COL].min(), sales[DATE_COL].max(), freq="D"
    )
    if not pd.DatetimeIndex(sales[DATE_COL]).equals(expected_dates):
        raise ValueError("sales.csv khong tao thanh chuoi ngay lien tuc.")

    model_metadata: dict[str, Any] = json.loads(
        MODEL_METADATA_PATH.read_text(encoding="utf-8")
    )
    preprocessing_metadata: dict[str, Any] = json.loads(
        PREPROCESSING_METADATA_PATH.read_text(encoding="utf-8")
    )

    feature_columns = preprocessing_metadata.get("feature_columns", [])
    if not feature_columns:
        raise ValueError("metadata.json khong co feature_columns.")

    if feature_columns != model_metadata.get("feature_columns"):
        raise ValueError(
            "Feature columns trong preprocessing va deployment model khong khop."
        )

    saved_version = model_metadata.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        raise RuntimeError(
            "Sai phien ban scikit-learn: artifact duoc tao bang "
            f"{saved_version}, nhung moi truong hien tai la {sklearn.__version__}. "
            "Hay kich hoat dung .venv va cai dung phien ban scikit-learn da ghi "
            "trong svr_deployment_metadata.json truoc khi load artifact."
        )

    model = joblib.load(MODEL_PATH)
    return sales, model, feature_columns, model_metadata


def _make_feature_row(
    forecast_date: pd.Timestamp,
    history: list[float],
    first_date: pd.Timestamp,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Tao feature dung cung cong thuc voi preprocessing.py."""
    if len(history) < 28:
        raise ValueError("Can toi thieu 28 ngay lich su de tao lag/rolling.")

    date = pd.Timestamp(forecast_date)
    # Su dung API day_of_week/day_of_year de tranh Pandas deprecation warnings.
    dow = int(date.day_of_week)
    day_of_year = int(date.day_of_year)
    month = int(date.month)

    values = {
        "day_of_week": dow,
        "day_of_month": int(date.day),
        "month": month,
        "quarter": int(date.quarter),
        "day_of_year": day_of_year,
        "week_of_year": int(date.isocalendar().week),
        "is_weekend": int(dow >= 5),
        "is_month_start": int(date.is_month_start),
        "is_month_end": int(date.is_month_end),
        "time_index": int((date - first_date).days),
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

    history_array = np.asarray(history, dtype=float)
    for lag in LAGS:
        values[f"revenue_lag_{lag}"] = float(history_array[-lag])

    for window in ROLLING_WINDOWS:
        recent = history_array[-window:]
        values[f"revenue_roll_mean_{window}"] = float(np.mean(recent))
        # Dong bo voi pandas rolling.std() mac dinh ddof=1 trong preprocessing.py.
        values[f"revenue_roll_std_{window}"] = float(np.std(recent, ddof=1))

    missing_features = [
        feature for feature in feature_columns if feature not in values
    ]
    if missing_features:
        raise ValueError(f"Khong tao duoc feature: {missing_features}")

    row = pd.DataFrame(
        [[values[name] for name in feature_columns]],
        columns=feature_columns,
    )
    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError("Feature cua ngay du bao co NaN/inf.")
    return row


def forecast_revenue(days: int = 7) -> pd.DataFrame:
    """Tra ve Date, step_ahead, predicted_Revenue cho 7 hoac 30 ngay."""
    if days not in (7, 30):
        raise ValueError("Hien tai chi ho tro du bao 7 hoac 30 ngay.")

    sales, model, feature_columns, model_metadata = _load_resources()
    history = sales[TARGET_COL].astype(float).tolist()
    first_date = pd.Timestamp(sales[DATE_COL].min())
    last_date = pd.Timestamp(sales[DATE_COL].max())

    predictions = []
    for step in range(1, days + 1):
        forecast_date = last_date + pd.Timedelta(days=step)
        x = _make_feature_row(
            forecast_date,
            history,
            first_date,
            feature_columns,
        )
        prediction = float(np.asarray(model.predict(x)).reshape(-1)[0])

        predictions.append(
            {
                "Date": forecast_date.strftime("%Y-%m-%d"),
                "step_ahead": step,
                "predicted_Revenue": prediction,
            }
        )
        # Recursive update: ngay tiep theo dung du bao nay, khong dung actual tuong lai.
        history.append(prediction)

    result = pd.DataFrame(predictions)
    result.attrs["model_name"] = "SVR"
    result.attrs["forecast_days"] = days
    result.attrs["historical_data_end"] = last_date.strftime("%Y-%m-%d")
    result.attrs["training_end"] = model_metadata.get("training_end")
    result.attrs["training_rows"] = model_metadata.get("training_rows")
    result.attrs["sklearn_version"] = model_metadata.get("sklearn_version")
    result.attrs["data_source"] = "DATATHON 2026 - simulated Vietnam fashion e-commerce"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Du bao doanh thu DATATHON bang SVR deployment model."
    )
    parser.add_argument(
        "--days",
        type=int,
        choices=(7, 30),
        default=7,
        help="So ngay du bao: 7 hoac 30 (mac dinh 7).",
    )
    args = parser.parse_args()

    result = forecast_revenue(args.days)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"svr_forecast_{args.days}days.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print(f"DU BAO DOANH THU {args.days} NGAY TIEP THEO - SVR")
    print("=" * 72)
    print("Nguon du lieu       : DATATHON 2026 (du lieu mo phong)")
    print(f"Ngay cuoi lich su  : {result.attrs['historical_data_end']}")
    print(f"So ngay du bao     : {args.days}")
    print(f"Tong doanh thu     : {result['predicted_Revenue'].sum():,.0f} VND")
    print(f"Trung binh/ngay    : {result['predicted_Revenue'].mean():,.0f} VND")

    if (result["predicted_Revenue"] < 0).any():
        print(
            "CANH BAO: Co du bao am. Khong tu dong cat ve 0 de tranh "
            "thay doi am tham dau ra mo hinh."
        )

    print("\nChi tiet du bao:")
    print(
        result.to_string(
            index=False,
            formatters={"predicted_Revenue": lambda value: f"{value:,.0f}"},
        )
    )
    print(f"\nDa luu ket qua: {output_path}")


if __name__ == "__main__":
    main()
