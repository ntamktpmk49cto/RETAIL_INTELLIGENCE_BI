# -*- coding: utf-8 -*-
"""Read-only audit for DATATHON 2026 transaction/revenue consistency.

Run from AI_SemanticSearch root:
    .\\.venv\\Scripts\\python.exe .\\ml_revenue_forecast\\kiem_tra_giao_dich_doanh_thu.py

The script never edits or deletes raw CSV files. It writes audit CSV/TXT outputs only.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
AUDIT = ROOT / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)

FILES = {
    "sales": RAW / "analytical" / "sales.csv",
    "orders": RAW / "transaction" / "orders.csv",
    "order_items": RAW / "transaction" / "order_items.csv",
    "products": RAW / "master" / "products.csv",
    "returns": RAW / "transaction" / "returns.csv",
    "payments": RAW / "transaction" / "payments.csv",
    "shipments": RAW / "transaction" / "shipments.csv",
}

REQUIRED = {
    "sales": {"Date", "Revenue", "COGS"},
    "orders": {"order_id", "order_date", "order_status"},
    "order_items": {"order_id", "product_id", "quantity", "unit_price", "discount_amount"},
    "products": {"product_id", "cogs"},
    "returns": {"return_id", "order_id", "product_id", "return_date", "return_quantity", "refund_amount"},
    "payments": {"order_id", "payment_value"},
    "shipments": {"order_id"},
}


def read_required(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = REQUIRED[name] - set(header)
    if missing:
        raise ValueError(f"{path.name} thiếu cột bắt buộc: {sorted(missing)}. Cột hiện có: {header}")
    usecols = columns if columns is not None else sorted(REQUIRED[name])
    return pd.read_csv(path, usecols=usecols, low_memory=False)


def write_csv(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(AUDIT / filename, index=False, encoding="utf-8-sig")


def safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def compare_daily(sales: pd.DataFrame, order_level: pd.DataFrame, label: str) -> dict:
    daily = order_level.groupby("order_date", as_index=False).agg(
        candidate_revenue=("net_revenue", "sum"),
        candidate_cogs=("item_cogs", "sum"),
        candidate_orders=("order_id", "nunique"),
    )
    merged = sales.merge(daily, left_on="Date", right_on="order_date", how="left")
    for col in ["candidate_revenue", "candidate_cogs", "candidate_orders"]:
        merged[col] = merged[col].fillna(0)
    rev_diff = merged["candidate_revenue"] - merged["Revenue"]
    cogs_diff = merged["candidate_cogs"] - merged["COGS"]
    denom_rev = merged["Revenue"].abs().sum()
    denom_cogs = merged["COGS"].abs().sum()
    return {
        "scenario": label,
        "sales_days": int(len(merged)),
        "days_with_orders": int((merged["candidate_orders"] > 0).sum()),
        "sales_total_revenue": float(merged["Revenue"].sum()),
        "candidate_total_revenue": float(merged["candidate_revenue"].sum()),
        "revenue_total_difference": float(merged["candidate_revenue"].sum() - merged["Revenue"].sum()),
        "revenue_abs_error_sum": float(rev_diff.abs().sum()),
        "revenue_mae_per_day": float(rev_diff.abs().mean()),
        "revenue_wape_pct": float(rev_diff.abs().sum() / denom_rev * 100) if denom_rev else None,
        "sales_total_cogs": float(merged["COGS"].sum()),
        "candidate_total_cogs": float(merged["candidate_cogs"].sum()),
        "cogs_total_difference": float(merged["candidate_cogs"].sum() - merged["COGS"].sum()),
        "cogs_mae_per_day": float(cogs_diff.abs().mean()),
        "cogs_wape_pct": float(cogs_diff.abs().sum() / denom_cogs * 100) if denom_cogs else None,
    }


def main() -> int:
    print("=" * 72)
    print("KIỂM TRA GIAO DỊCH VÀ ĐỐI CHIẾU DOANH THU DATATHON 2026")
    print("Chế độ: CHỈ ĐỌC dữ liệu gốc; chỉ xuất báo cáo audit.")
    print("=" * 72)

    sales = read_required("sales", ["Date", "Revenue", "COGS"])
    orders = read_required("orders", ["order_id", "order_date", "order_status"])
    items = read_required("order_items", ["order_id", "product_id", "quantity", "unit_price", "discount_amount"])
    products = read_required("products", ["product_id", "cogs"])
    returns = read_required("returns", ["return_id", "order_id", "product_id", "return_date", "return_quantity", "refund_amount"])
    payments = read_required("payments", ["order_id", "payment_value"])
    shipments = read_required("shipments", ["order_id"])

    # Normalize dates and numeric columns without modifying source files.
    sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce").dt.normalize()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce").dt.normalize()
    returns["return_date"] = pd.to_datetime(returns["return_date"], errors="coerce").dt.normalize()
    for col in ["Revenue", "COGS"]:
        sales[col] = safe_num(sales[col])
    for col in ["quantity", "unit_price", "discount_amount"]:
        items[col] = safe_num(items[col])
    products["cogs"] = safe_num(products["cogs"])
    returns["return_quantity"] = safe_num(returns["return_quantity"])
    returns["refund_amount"] = safe_num(returns["refund_amount"])
    payments["payment_value"] = safe_num(payments["payment_value"])

    # 1) Status distribution, row count and order-level totals by status.
    orders["status_clean"] = orders["order_status"].astype("string").str.strip().str.lower().fillna("<missing>")
    status_counts = orders.groupby(["status_clean", "order_status"], dropna=False).agg(
        order_rows=("order_id", "size"), unique_orders=("order_id", "nunique")
    ).reset_index()
    write_csv(status_counts, "07_trang_thai_don_hang.csv")

    # 2) Key / relationship checks.
    relation_rows = []
    def add_relation(name: str, left: pd.Series, right: pd.Series):
        right_values = set(right.dropna().tolist())
        left_values = left.dropna()
        relation_rows.append({
            "relationship": name,
            "source_rows_non_null": int(len(left_values)),
            "unmatched_rows": int((~left_values.isin(right_values)).sum()),
        })

    add_relation("order_items.order_id -> orders.order_id", items["order_id"], orders["order_id"])
    add_relation("order_items.product_id -> products.product_id", items["product_id"], products["product_id"])
    add_relation("payments.order_id -> orders.order_id", payments["order_id"], orders["order_id"])
    add_relation("shipments.order_id -> orders.order_id", shipments["order_id"], orders["order_id"])
    add_relation("returns.order_id -> orders.order_id", returns["order_id"], orders["order_id"])
    add_relation("returns.product_id -> products.product_id", returns["product_id"], products["product_id"])
    relation_df = pd.DataFrame(relation_rows)
    write_csv(relation_df, "08_khoa_va_lien_ket.csv")

    key_rows = []
    for table_name, frame, key in [
        ("orders", orders, "order_id"),
        ("products", products, "product_id"),
        ("returns", returns, "return_id"),
        ("payments", payments, "order_id"),
        ("shipments", shipments, "order_id"),
    ]:
        key_rows.append({
            "table": table_name,
            "key": key,
            "rows": int(len(frame)),
            "null_key_rows": int(frame[key].isna().sum()),
            "duplicate_key_rows": int(frame.duplicated([key]).sum()),
            "unique_key_count": int(frame[key].nunique(dropna=True)),
        })
    write_csv(pd.DataFrame(key_rows), "09_khoa_trung_va_thieu.csv")

    # 3) Item-level revenue build according to schema: qty * unit_price - discount.
    items = items.merge(products[["product_id", "cogs"]], on="product_id", how="left", indicator=True)
    unmatched_product_item_rows = int((items["_merge"] != "both").sum())
    items.drop(columns=["_merge"], inplace=True)
    items["gross_item_value"] = items["quantity"] * items["unit_price"]
    items["discount_amount_filled"] = items["discount_amount"].fillna(0)
    items["net_item_value"] = items["gross_item_value"] - items["discount_amount_filled"]
    items["item_cogs"] = items["quantity"] * items["cogs"]

    order_items = items.groupby("order_id", as_index=False).agg(
        item_rows=("product_id", "size"),
        total_quantity=("quantity", "sum"),
        gross_revenue=("gross_item_value", "sum"),
        discount=("discount_amount_filled", "sum"),
        net_revenue=("net_item_value", "sum"),
        item_cogs=("item_cogs", "sum"),
        missing_product_cogs=("cogs", lambda s: int(s.isna().sum())),
    )
    order_level = orders.merge(order_items, on="order_id", how="left")
    for col in ["gross_revenue", "discount", "net_revenue", "item_cogs", "total_quantity"]:
        order_level[col] = order_level[col].fillna(0)
    order_level["order_date"] = pd.to_datetime(order_level["order_date"], errors="coerce").dt.normalize()

    # Candidate scenarios are diagnostic only. No scenario is automatically selected as correct.
    scenarios = []
    scenarios.append(compare_daily(sales, order_level.dropna(subset=["order_date"]), "Tất cả trạng thái đơn hàng"))
    cancel_mask = order_level["status_clean"].str.contains(r"cancel|void", regex=True, na=False)
    scenarios.append(compare_daily(sales, order_level.loc[~cancel_mask].dropna(subset=["order_date"]), "Loại trạng thái có chứa cancel/void (chỉ để so sánh)"))
    fulfillment_mask = order_level["status_clean"].str.contains(r"ship|deliver|return|complete", regex=True, na=False)
    scenarios.append(compare_daily(sales, order_level.loc[fulfillment_mask].dropna(subset=["order_date"]), "Chỉ trạng thái có ship/deliver/return/complete (chỉ để so sánh)"))
    write_csv(pd.DataFrame(scenarios), "10_doi_chieu_sales_va_giao_dich.csv")

    # 4) Returns and payments diagnostics; do not blindly subtract refunds from original order date.
    return_summary = pd.DataFrame([{
        "return_rows": int(len(returns)),
        "unique_return_ids": int(returns["return_id"].nunique(dropna=True)),
        "orders_with_returns": int(returns["order_id"].nunique(dropna=True)),
        "total_return_quantity": float(returns["return_quantity"].sum()),
        "total_refund_amount": float(returns["refund_amount"].sum()),
        "negative_refund_rows": int((returns["refund_amount"] < 0).sum()),
        "missing_return_date_rows": int(returns["return_date"].isna().sum()),
        "missing_refund_rows": int(returns["refund_amount"].isna().sum()),
    }])
    write_csv(return_summary, "11_tong_hop_hoan_tra.csv")

    payment_summary = pd.DataFrame([{
        "payment_rows": int(len(payments)),
        "unique_payment_order_ids": int(payments["order_id"].nunique(dropna=True)),
        "duplicate_payment_order_rows": int(payments.duplicated(["order_id"]).sum()),
        "missing_payment_value_rows": int(payments["payment_value"].isna().sum()),
        "negative_payment_rows": int((payments["payment_value"] < 0).sum()),
        "total_payment_value": float(payments["payment_value"].sum()),
    }])
    write_csv(payment_summary, "12_tong_hop_thanh_toan.csv")

    # 5) Numeric anomalies in order items.
    anomalies = pd.DataFrame([
        {"check": "quantity missing", "rows": int(items["quantity"].isna().sum())},
        {"check": "quantity <= 0", "rows": int((items["quantity"] <= 0).sum())},
        {"check": "unit_price missing", "rows": int(items["unit_price"].isna().sum())},
        {"check": "unit_price < 0", "rows": int((items["unit_price"] < 0).sum())},
        {"check": "discount missing", "rows": int(items["discount_amount"].isna().sum())},
        {"check": "discount < 0", "rows": int((items["discount_amount"] < 0).sum())},
        {"check": "discount > gross item value", "rows": int((items["discount_amount_filled"] > items["gross_item_value"]).sum())},
        {"check": "product COGS missing after join", "rows": int(items["cogs"].isna().sum())},
        {"check": "product unmatched order item rows", "rows": unmatched_product_item_rows},
    ])
    write_csv(anomalies, "13_bat_thuong_chi_tiet_don_hang.csv")

    # 6) Human-readable summary.
    lines = [
        "KIỂM TRA GIAO DỊCH VÀ ĐỐI CHIẾU DOANH THU DATATHON 2026",
        "Lưu ý: Đây là báo cáo chẩn đoán; KHÔNG tự động quyết định lọc trạng thái hay trừ hoàn tiền.",
        "",
        f"Số ngày trong sales.csv: {len(sales):,}",
        f"Số đơn trong orders.csv: {len(orders):,}",
        f"Số dòng order_items.csv: {len(items):,}",
        f"Số bản ghi returns.csv: {len(returns):,}",
        f"Số bản ghi payments.csv: {len(payments):,}",
        f"Số order_items không ghép được product: {unmatched_product_item_rows:,}",
        "",
        "TRẠNG THÁI ĐƠN HÀNG:",
    ]
    for _, row in status_counts.iterrows():
        lines.append(f"- {row['order_status']!s}: {int(row['order_rows']):,} dòng")
    lines += ["", "CÁC KỊCH BẢN ĐỐI CHIẾU DOANH THU:"]
    for row in scenarios:
        lines.append(
            f"- {row['scenario']}: tổng Revenue giao dịch={row['candidate_total_revenue']:,.2f}; "
            f"Revenue sales.csv={row['sales_total_revenue']:,.2f}; "
            f"WAPE={row['revenue_wape_pct']:.2f}%" if row["revenue_wape_pct"] is not None else
            f"- {row['scenario']}: không tính được WAPE"
        )
    lines += [
        "",
        f"Tổng refund_amount trong returns.csv: {returns['refund_amount'].sum():,.2f}",
        f"Tổng payment_value trong payments.csv: {payments['payment_value'].sum():,.2f}",
        "",
        "CHÚ Ý DIỄN GIẢI:",
        "1. Chỉ dùng chênh lệch với sales.csv để điều tra, không chọn bộ lọc chỉ vì một kịch bản có sai số thấp hơn.",
        "2. Refund được ghi nhận theo return_date; không tự trừ vào order_date khi chưa xác định quy tắc tạo sales.csv.",
        "3. Revenue ở bước dựng từ order_items = quantity * unit_price - discount_amount theo schema.",
        "4. COGS ở bước dựng = quantity * products.cogs theo schema.",
        "5. Nếu trạng thái đơn không hiển thị rõ canceled/returned, cần xem giá trị thực tế trong 07_trang_thai_don_hang.csv.",
        "",
        f"Các báo cáo được lưu tại: {AUDIT}",
    ]
    (AUDIT / "14_ket_luan_doi_chieu_giao_dich.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\nHoàn tất kiểm tra. Các báo cáo mới:")
    for name in [
        "07_trang_thai_don_hang.csv",
        "08_khoa_va_lien_ket.csv",
        "09_khoa_trung_va_thieu.csv",
        "10_doi_chieu_sales_va_giao_dich.csv",
        "11_tong_hop_hoan_tra.csv",
        "12_tong_hop_thanh_toan.csv",
        "13_bat_thuong_chi_tiet_don_hang.csv",
        "14_ket_luan_doi_chieu_giao_dich.txt",
    ]:
        print(f"- {AUDIT / name}")
    print("\nKhông có file CSV gốc nào bị sửa hoặc xóa.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nLỖI KIỂM TRA: {exc}", file=sys.stderr)
        raise
