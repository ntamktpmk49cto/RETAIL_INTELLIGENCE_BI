r"""Prepare daily revenue time-series features and chronological splits.

This script only reads the original DATATHON sales.csv and writes derived
files under ml_revenue_forecast/processed. It never changes raw data.

Run from the AI_SemanticSearch project root:
    & ".\.venv\Scripts\python.exe" ".\ml_revenue_forecast\preprocessing.py"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_PATH = SCRIPT_DIR / "data" / "raw" / "analytical" / "sales.csv"
OUTPUT_DIR = SCRIPT_DIR / "processed"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
LAGS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 14, 28)
TARGET_COLUMN = "Revenue"
DATE_COLUMN = "Date"

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "day_of_week": "Thứ trong tuần, Monday=0 đến Sunday=6",
    "day_of_month": "Ngày trong tháng",
    "month": "Tháng trong năm",
    "quarter": "Quý trong năm",
    "day_of_year": "Ngày thứ bao nhiêu trong năm",
    "week_of_year": "Tuần ISO trong năm",
    "is_weekend": "1 nếu là thứ Bảy hoặc Chủ nhật, ngược lại 0",
    "is_month_start": "1 nếu là ngày đầu tháng",
    "is_month_end": "1 nếu là ngày cuối tháng",
    "time_index": "Số ngày tính từ ngày đầu tiên của chuỗi",
    "dow_sin": "Mã hóa chu kỳ thứ trong tuần dạng sin",
    "dow_cos": "Mã hóa chu kỳ thứ trong tuần dạng cos",
    "month_sin": "Mã hóa chu kỳ tháng dạng sin",
    "month_cos": "Mã hóa chu kỳ tháng dạng cos",
    "day_of_year_sin": "Mã hóa chu kỳ mùa vụ năm dạng sin",
    "day_of_year_cos": "Mã hóa chu kỳ mùa vụ năm dạng cos",
    "revenue_lag_1": "Doanh thu ngày liền trước",
    "revenue_lag_7": "Doanh thu 7 ngày trước",
    "revenue_lag_14": "Doanh thu 14 ngày trước",
    "revenue_lag_28": "Doanh thu 28 ngày trước",
    "revenue_roll_mean_7": "Trung bình doanh thu 7 ngày trước, không gồm ngày dự báo",
    "revenue_roll_std_7": "Độ lệch chuẩn doanh thu 7 ngày trước, không gồm ngày dự báo",
    "revenue_roll_mean_14": "Trung bình doanh thu 14 ngày trước, không gồm ngày dự báo",
    "revenue_roll_std_14": "Độ lệch chuẩn doanh thu 14 ngày trước, không gồm ngày dự báo",
    "revenue_roll_mean_28": "Trung bình doanh thu 28 ngày trước, không gồm ngày dự báo",
    "revenue_roll_std_28": "Độ lệch chuẩn doanh thu 28 ngày trước, không gồm ngày dự báo",
}


def load_and_validate_sales(path: Path) -> pd.DataFrame:
    """Load sales.csv and validate its daily time index without modifying it."""
    if not path.exists():
        raise FileNotFoundError(
            f"Khong tim thay sales.csv: {path}\n"
            "Hay kiem tra dataset da duoc sao chep vao data/raw/analytical chua."
        )

    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {DATE_COLUMN, TARGET_COLUMN}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"sales.csv thieu cot bat buoc: {sorted(missing_columns)}")

    df = df.copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        bad_count = int(df[DATE_COLUMN].isna().sum())
        raise ValueError(f"Cot Date co {bad_count} gia tri khong doc duoc.")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df[TARGET_COLUMN].isna().any():
        bad_count = int(df[TARGET_COLUMN].isna().sum())
        raise ValueError(f"Cot Revenue co {bad_count} gia tri thieu/khong hop le.")
    if not np.isfinite(df[TARGET_COLUMN].to_numpy(dtype=float)).all():
        raise ValueError("Cot Revenue co gia tri vo cuc (inf/-inf).")

    if df[DATE_COLUMN].duplicated().any():
        duplicate_count = int(df[DATE_COLUMN].duplicated().sum())
        raise ValueError(f"Phat hien {duplicate_count} ngay Date bi trung.")

    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    expected_dates = pd.date_range(df[DATE_COLUMN].min(), df[DATE_COLUMN].max(), freq="D")
    actual_dates = pd.DatetimeIndex(df[DATE_COLUMN])
    if len(expected_dates) != len(actual_dates) or not expected_dates.equals(actual_dates):
        missing_dates = expected_dates.difference(actual_dates)
        extra_dates = actual_dates.difference(expected_dates)
        raise ValueError(
            "Chuoi Date khong lien tuc theo ngay. "
            f"So ngay thieu={len(missing_dates)}, so ngay ngoai pham vi={len(extra_dates)}."
        )

    # COGS remains in the raw source for business analysis, but is intentionally
    # not used as a feature because future COGS is unknown at forecast time.
    print(f"Da doc {len(df):,} dong; {df[DATE_COLUMN].min():%Y-%m-%d} -> "
          f"{df[DATE_COLUMN].max():%Y-%m-%d}.")
    if "COGS" in df.columns:
        print("COGS duoc giu trong sales.csv goc nhung KHONG dua vao feature du bao.")
    negative_count = int((df[TARGET_COLUMN] < 0).sum())
    if negative_count:
        print(f"CANH BAO: co {negative_count} ngay Revenue am; giu nguyen, khong tu dong xoa.")
    print("Khong loai outlier theo IQR; cac ngay bat thuong duoc giu nguyen.")
    return df[[DATE_COLUMN, TARGET_COLUMN]].copy()


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create leakage-safe calendar, lag and shifted rolling features."""
    dates = df[DATE_COLUMN]
    revenue = df[TARGET_COLUMN].astype(float)
    features = pd.DataFrame({DATE_COLUMN: dates})

    # Calendar features are known in advance for future dates.
    features["day_of_week"] = dates.dt.dayofweek
    features["day_of_month"] = dates.dt.day
    features["month"] = dates.dt.month
    features["quarter"] = dates.dt.quarter
    features["day_of_year"] = dates.dt.dayofyear
    features["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    features["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    features["is_month_start"] = dates.dt.is_month_start.astype(int)
    features["is_month_end"] = dates.dt.is_month_end.astype(int)
    features["time_index"] = (dates - dates.min()).dt.days.astype(int)

    # Cyclical encoding retains adjacency between the ends of a calendar cycle.
    features["dow_sin"] = np.sin(2 * np.pi * features["day_of_week"] / 7.0)
    features["dow_cos"] = np.cos(2 * np.pi * features["day_of_week"] / 7.0)
    features["month_sin"] = np.sin(2 * np.pi * (features["month"] - 1) / 12.0)
    features["month_cos"] = np.cos(2 * np.pi * (features["month"] - 1) / 12.0)
    features["day_of_year_sin"] = np.sin(2 * np.pi * (features["day_of_year"] - 1) / 365.25)
    features["day_of_year_cos"] = np.cos(2 * np.pi * (features["day_of_year"] - 1) / 365.25)

    # Historical target features. Every lag ends strictly before the target date.
    for lag in LAGS:
        features[f"revenue_lag_{lag}"] = revenue.shift(lag)

    # shift(1) is essential: the rolling window must not include today's target.
    previous_revenue = revenue.shift(1)
    for window in ROLLING_WINDOWS:
        rolling = previous_revenue.rolling(window=window, min_periods=window)
        features[f"revenue_roll_mean_{window}"] = rolling.mean()
        features[f"revenue_roll_std_{window}"] = rolling.std(ddof=1)

    features[TARGET_COLUMN] = revenue
    feature_columns = [c for c in features.columns if c not in (DATE_COLUMN, TARGET_COLUMN)]

    before = len(features)
    features = features.dropna(subset=feature_columns).reset_index(drop=True)
    removed_for_history = before - len(features)
    if features.empty:
        raise ValueError("Khong con du dong sau khi tao lag/rolling features.")

    print(f"So dong ban dau: {before:,}; loai {removed_for_history:,} dong dau do chua du lich su.")
    print(f"So dong co the huan luyen: {len(features):,}; so feature: {len(feature_columns)}.")
    return features, feature_columns


def chronological_split(
    features: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split oldest -> newest into train/validation/test, with no shuffling."""
    total = len(features)
    train_end = int(total * TRAIN_RATIO)
    validation_end = int(total * (TRAIN_RATIO + VALIDATION_RATIO))

    if train_end < 100 or validation_end <= train_end or total - validation_end < 1:
        raise ValueError("Du lieu qua it de chia train/validation/test theo ty le da cau hinh.")

    train = features.iloc[:train_end].copy().reset_index(drop=True)
    validation = features.iloc[train_end:validation_end].copy().reset_index(drop=True)
    test = features.iloc[validation_end:].copy().reset_index(drop=True)
    return train, validation, test


def save_outputs(
    all_features: pd.DataFrame,
    feature_columns: List[str],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    source_path: Path,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_features.to_csv(OUTPUT_DIR / "features_all.csv", index=False, encoding="utf-8-sig")
    train.to_csv(OUTPUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(OUTPUT_DIR / "validation.csv", index=False, encoding="utf-8-sig")
    test.to_csv(OUTPUT_DIR / "test.csv", index=False, encoding="utf-8-sig")

    feature_info = [
        {"feature": col, "description": FEATURE_DESCRIPTIONS.get(col, "")}
        for col in feature_columns
    ]
    with (OUTPUT_DIR / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump(feature_info, f, ensure_ascii=False, indent=2)

    split_rows = []
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        split_rows.append({
            "split": name,
            "rows": len(part),
            "start_date": part[DATE_COLUMN].min().strftime("%Y-%m-%d"),
            "end_date": part[DATE_COLUMN].max().strftime("%Y-%m-%d"),
            "revenue_mean": float(part[TARGET_COLUMN].mean()),
            "revenue_median": float(part[TARGET_COLUMN].median()),
            "revenue_min": float(part[TARGET_COLUMN].min()),
            "revenue_max": float(part[TARGET_COLUMN].max()),
        })
    pd.DataFrame(split_rows).to_csv(
        OUTPUT_DIR / "split_summary.csv", index=False, encoding="utf-8-sig"
    )

    metadata = {
        "source_file": str(source_path),
        "target": TARGET_COLUMN,
        "date_column": DATE_COLUMN,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO,
        },
        "split_method": "Chronological; no shuffle",
        "lag_days": list(LAGS),
        "rolling_windows_days": list(ROLLING_WINDOWS),
        "rolling_rule": "Revenue.shift(1).rolling(window); excludes target date",
        "cogs_used_as_feature": False,
        "outliers_removed": False,
        "original_rows": int(len(all_features) + max(LAGS)),
        "model_ready_rows": int(len(all_features)),
    }
    with (OUTPUT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main() -> int:
    source_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    source_path = source_path.resolve()
    print("=" * 72)
    print("PREPROCESSING + FEATURE ENGINEERING - DATATHON 2026")
    print("Chi doc sales.csv goc; ghi du lieu da xu ly vao thu muc processed.")
    print("=" * 72)

    raw = load_and_validate_sales(source_path)
    features, feature_columns = build_features(raw)
    train, validation, test = chronological_split(features)
    save_outputs(features, feature_columns, train, validation, test, source_path)

    print("\nCHIA DU LIEU THEO THOI GIAN:")
    for name, part in (("TRAIN", train), ("VALIDATION", validation), ("TEST", test)):
        print(
            f"- {name:10s}: {len(part):4,d} dong | "
            f"{part[DATE_COLUMN].min():%Y-%m-%d} -> {part[DATE_COLUMN].max():%Y-%m-%d}"
        )
    print("\nDa tao cac file trong:")
    print(OUTPUT_DIR)
    print("- features_all.csv")
    print("- train.csv")
    print("- validation.csv")
    print("- test.csv")
    print("- feature_columns.json")
    print("- split_summary.csv")
    print("- metadata.json")
    print("\nHoan tat. Du lieu raw khong bi thay doi.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nLOI: {exc}", file=sys.stderr)
        raise
