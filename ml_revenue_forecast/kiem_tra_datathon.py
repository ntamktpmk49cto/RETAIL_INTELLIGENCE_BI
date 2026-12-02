from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

# Datathon files should be placed under:
# ml_revenue_forecast/data/raw/
# This script is expected to be saved in ml_revenue_forecast/.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
AUDIT_DIR = BASE_DIR / "audit"
CHUNK_SIZE = 100_000

DATE_HINTS = ("date", "time", "timestamp")
EXPECTED_FILES = {
    "sales.csv",
    "sample_submission.csv",
    "customers.csv",
    "geography.csv",
    "products.csv",
    "promotions.csv",
    "orders.csv",
    "order_items.csv",
    "payments.csv",
    "shipments.csv",
    "returns.csv",
    "reviews.csv",
    "inventory.csv",
    "web_traffic.csv",
}


def detect_date_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if any(hint in c.lower() for hint in DATE_HINTS)]


def audit_csv(path: Path) -> tuple[dict, list[dict], list[dict]]:
    """Read a CSV in chunks; count rows/missing values and inspect date ranges."""
    relative_path = str(path.relative_to(DATA_DIR))
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    columns = list(header.columns)
    date_columns = detect_date_columns(columns)

    row_count = 0
    missing_counts = {c: 0 for c in columns}
    date_stats = {
        c: {"min": None, "max": None, "parse_failed": 0, "non_null": 0}
        for c in date_columns
    }
    first_dtypes: dict[str, str] = {}

    for chunk in pd.read_csv(
        path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8-sig",
    ):
        row_count += len(chunk)
        missing = chunk.isna().sum()
        for c in columns:
            missing_counts[c] += int(missing.get(c, 0))

        if not first_dtypes:
            first_dtypes = {c: str(t) for c, t in chunk.dtypes.items()}

        for c in date_columns:
            raw = chunk[c]
            parsed = pd.to_datetime(raw, errors="coerce")
            non_null = int(raw.notna().sum())
            valid = parsed.dropna()
            date_stats[c]["non_null"] += non_null
            date_stats[c]["parse_failed"] += non_null - len(valid)
            if not valid.empty:
                chunk_min = valid.min()
                chunk_max = valid.max()
                if date_stats[c]["min"] is None or chunk_min < date_stats[c]["min"]:
                    date_stats[c]["min"] = chunk_min
                if date_stats[c]["max"] is None or chunk_max > date_stats[c]["max"]:
                    date_stats[c]["max"] = chunk_max

    summary = {
        "file": relative_path,
        "rows": row_count,
        "columns_count": len(columns),
        "columns": ", ".join(columns),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "missing_cells": sum(missing_counts.values()),
        "columns_with_missing": sum(v > 0 for v in missing_counts.values()),
        "read_status": "OK",
        "error": "",
    }

    missing_rows = []
    for c, n in missing_counts.items():
        if n:
            missing_rows.append({
                "file": relative_path,
                "column": c,
                "missing_count": n,
                "missing_rate_pct": round(n / row_count * 100, 4) if row_count else 0,
            })

    date_rows = []
    for c, stats in date_stats.items():
        date_rows.append({
            "file": relative_path,
            "date_column": c,
            "min_date": stats["min"].date().isoformat() if stats["min"] is not None else "",
            "max_date": stats["max"].date().isoformat() if stats["max"] is not None else "",
            "non_null_values": stats["non_null"],
            "parse_failed_values": stats["parse_failed"],
            "sample_dtypes": first_dtypes.get(c, "unknown"),
        })

    return summary, missing_rows, date_rows


def inspect_sales() -> tuple[list[dict], list[dict], list[str]]:
    """Validate the provided daily sales series and inspect the sample forecast dates."""
    messages: list[str] = []
    sales_path = DATA_DIR / "analytical" / "sales.csv"
    if not sales_path.exists():
        # Also support the flat folder structure used by some mirrors.
        sales_path = DATA_DIR / "sales.csv"
    if not sales_path.exists():
        return [], [], ["KHÔNG TÌM THẤY sales.csv trong data/raw/analytical hoặc data/raw/."]

    sales = pd.read_csv(sales_path, low_memory=False, encoding="utf-8-sig")
    required = {"Date", "Revenue", "COGS"}
    missing_columns = sorted(required - set(sales.columns))
    if missing_columns:
        return [], [], [f"sales.csv thiếu cột bắt buộc: {', '.join(missing_columns)}"]

    sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce")
    sales["Revenue"] = pd.to_numeric(sales["Revenue"], errors="coerce")
    sales["COGS"] = pd.to_numeric(sales["COGS"], errors="coerce")
    valid_dates = sales["Date"].dropna()

    metric_rows: list[dict] = []
    if valid_dates.empty:
        return [], [], ["Không có ngày hợp lệ trong sales.csv."]

    start_date = valid_dates.min().normalize()
    end_date = valid_dates.max().normalize()
    expected_dates = pd.date_range(start_date, end_date, freq="D")
    actual_dates = pd.DatetimeIndex(valid_dates.dt.normalize().unique())
    missing_dates = expected_dates.difference(actual_dates)
    duplicate_dates = int(sales["Date"].duplicated().sum())

    metric_rows.append({
        "metric": "Số dòng sales.csv",
        "value": len(sales),
        "note": "Số quan sát thực tế đọc từ file",
    })
    metric_rows.append({
        "metric": "Khoảng ngày bắt đầu",
        "value": start_date.date().isoformat(),
        "note": "",
    })
    metric_rows.append({
        "metric": "Khoảng ngày kết thúc",
        "value": end_date.date().isoformat(),
        "note": "",
    })
    metric_rows.append({
        "metric": "Số ngày lịch cần có",
        "value": len(expected_dates),
        "note": "Tính cả ngày đầu và ngày cuối",
    })
    metric_rows.append({
        "metric": "Số ngày bị thiếu",
        "value": len(missing_dates),
        "note": ", ".join(d.date().isoformat() for d in missing_dates[:20]),
    })
    metric_rows.append({
        "metric": "Số dòng trùng ngày",
        "value": duplicate_dates,
        "note": "Số dòng có Date trùng với dòng đứng trước",
    })
    metric_rows.append({
        "metric": "Revenue bị thiếu",
        "value": int(sales["Revenue"].isna().sum()),
        "note": "",
    })
    metric_rows.append({
        "metric": "Revenue bằng 0",
        "value": int((sales["Revenue"] == 0).sum()),
        "note": "Không tự xóa các ngày doanh thu bằng 0",
    })
    metric_rows.append({
        "metric": "Revenue âm",
        "value": int((sales["Revenue"] < 0).sum()),
        "note": "Cần kiểm tra nghiệp vụ nếu có",
    })
    metric_rows.append({
        "metric": "COGS bị thiếu",
        "value": int(sales["COGS"].isna().sum()),
        "note": "",
    })
    metric_rows.append({
        "metric": "Tổng Revenue",
        "value": round(float(sales["Revenue"].sum()), 2),
        "note": "Theo đơn vị được mô tả trong tài liệu DATATHON: VND",
    })
    metric_rows.append({
        "metric": "Tổng COGS",
        "value": round(float(sales["COGS"].sum()), 2),
        "note": "Theo đơn vị được mô tả trong tài liệu DATATHON: VND",
    })

    sales_sorted = sales.dropna(subset=["Date"]).sort_values("Date").copy()
    sales_sorted["Year"] = sales_sorted["Date"].dt.year
    annual = (
        sales_sorted.groupby("Year", as_index=False)
        .agg(
            Days=("Date", "count"),
            Revenue_Total=("Revenue", "sum"),
            Revenue_Mean=("Revenue", "mean"),
            COGS_Total=("COGS", "sum"),
            COGS_Mean=("COGS", "mean"),
        )
    )
    annual["Revenue_Total"] = annual["Revenue_Total"].round(2)
    annual["Revenue_Mean"] = annual["Revenue_Mean"].round(2)
    annual["COGS_Total"] = annual["COGS_Total"].round(2)
    annual["COGS_Mean"] = annual["COGS_Mean"].round(2)
    annual_rows = annual.to_dict(orient="records")

    if len(missing_dates) == 0:
        messages.append("Chuỗi sales.csv không thiếu ngày lịch trong khoảng min–max.")
    else:
        messages.append(f"CẢNH BÁO: sales.csv thiếu {len(missing_dates)} ngày lịch.")
    if duplicate_dates == 0:
        messages.append("Không có ngày Date bị trùng trong sales.csv.")
    else:
        messages.append(f"CẢNH BÁO: có {duplicate_dates} dòng Date trùng.")
    if (sales["Revenue"] < 0).any():
        messages.append("CẢNH BÁO: có Revenue âm; cần kiểm tra, không tự xóa.")
    if sales["Revenue"].isna().any():
        messages.append("CẢNH BÁO: có Revenue bị thiếu.")

    # Check sample_submission if present; it is a date template, not actual test labels.
    sample_path = DATA_DIR / "analytical" / "sample_submission.csv"
    if not sample_path.exists():
        sample_path = DATA_DIR / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, encoding="utf-8-sig")
        if "Date" in sample.columns:
            sample_dates = pd.to_datetime(sample["Date"], errors="coerce").dropna()
            if not sample_dates.empty:
                messages.append(
                    "sample_submission.csv: "
                    f"{len(sample)} dòng, từ {sample_dates.min().date()} "
                    f"đến {sample_dates.max().date()}. Đây chỉ là mẫu ngày dự báo, "
                    "không chứa doanh thu thực tế của tập test."
                )

    return metric_rows, annual_rows, messages


def main() -> int:
    print("=" * 72)
    print("KIỂM TRA DATASET DATATHON 2026")
    print("=" * 72)
    print(f"Thư mục dữ liệu: {DATA_DIR}")

    if not DATA_DIR.exists():
        print("LỖI: Chưa tìm thấy thư mục data/raw.")
        print("Hãy đặt các thư mục analytical, master, transaction, operational vào đúng vị trí.")
        return 1

    csv_files = sorted(DATA_DIR.rglob("*.csv"))
    if not csv_files:
        print("LỖI: Không tìm thấy file CSV nào trong data/raw.")
        return 1

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    table_summaries: list[dict] = []
    missing_summaries: list[dict] = []
    date_summaries: list[dict] = []

    print(f"Tìm thấy {len(csv_files)} file CSV. Bắt đầu đọc theo từng khối {CHUNK_SIZE:,} dòng...\n")
    for index, path in enumerate(csv_files, start=1):
        print(f"[{index}/{len(csv_files)}] {path.relative_to(DATA_DIR)} ...", end=" ", flush=True)
        try:
            summary, missing_rows, date_rows = audit_csv(path)
            table_summaries.append(summary)
            missing_summaries.extend(missing_rows)
            date_summaries.extend(date_rows)
            print(f"OK - {summary['rows']:,} dòng, {summary['columns_count']} cột")
        except Exception as exc:
            table_summaries.append({
                "file": str(path.relative_to(DATA_DIR)),
                "rows": "",
                "columns_count": "",
                "columns": "",
                "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
                "missing_cells": "",
                "columns_with_missing": "",
                "read_status": "ERROR",
                "error": str(exc),
            })
            print(f"LỖI - {exc}")

    summary_df = pd.DataFrame(table_summaries)
    missing_df = pd.DataFrame(missing_summaries, columns=[
        "file", "column", "missing_count", "missing_rate_pct"
    ])
    date_df = pd.DataFrame(date_summaries, columns=[
        "file", "date_column", "min_date", "max_date",
        "non_null_values", "parse_failed_values", "sample_dtypes"
    ])

    summary_df.to_csv(AUDIT_DIR / "01_bang_tong_quan_dataset.csv", index=False, encoding="utf-8-sig")
    missing_df.to_csv(AUDIT_DIR / "02_gia_tri_thieu.csv", index=False, encoding="utf-8-sig")
    date_df.to_csv(AUDIT_DIR / "03_pham_vi_thoi_gian.csv", index=False, encoding="utf-8-sig")

    metrics, annual, messages = inspect_sales()
    if metrics:
        pd.DataFrame(metrics).to_csv(
            AUDIT_DIR / "04_kiem_tra_sales_daily.csv", index=False, encoding="utf-8-sig"
        )
    if annual:
        pd.DataFrame(annual).to_csv(
            AUDIT_DIR / "05_doanh_thu_theo_nam.csv", index=False, encoding="utf-8-sig"
        )

    actual_names = {p.name for p in csv_files}
    missing_expected = sorted(EXPECTED_FILES - actual_names)
    if missing_expected:
        messages.append("Thiếu file theo danh sách dự kiến: " + ", ".join(missing_expected))
    else:
        messages.append("Đã tìm thấy đủ 14 tên file CSV theo danh sách dự kiến.")

    (AUDIT_DIR / "06_ket_luan_kiem_tra.txt").write_text(
        "KIỂM TRA DATASET DATATHON 2026\n"
        + "\n".join(f"- {m}" for m in messages)
        + "\n\nLưu ý: Báo cáo này chỉ kiểm tra cấu trúc, missing values và chuỗi sales.csv. "
          "Chưa tự động loại hóa đơn hủy, hoàn trả hoặc điều chỉnh dữ liệu.\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("KẾT QUẢ KIỂM TRA SALES.CSV")
    print("=" * 72)
    for message in messages:
        print("- " + message)

    print("\nĐã xuất các báo cáo vào:")
    print(AUDIT_DIR)
    for output in sorted(AUDIT_DIR.iterdir()):
        print("- " + output.name)

    errors = int((summary_df["read_status"] == "ERROR").sum())
    print(f"\nHoàn tất. File CSV đọc lỗi: {errors}/{len(csv_files)}.")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
