from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

# Script chi doc CSV goc va tao them bao cao trong audit/.
# Khong sua, xoa hay ghi de bat ky CSV nguon nao.

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
AUDIT = ROOT / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)


def read_csv(folder: str, filename: str, **kwargs) -> pd.DataFrame:
    path = RAW / folder / filename
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file: {path}")
    return pd.read_csv(path, low_memory=False, **kwargs)


def money_metrics(actual: pd.Series, candidate: pd.Series) -> dict[str, float]:
    a = pd.to_numeric(actual, errors="coerce").fillna(0.0).astype(float)
    c = pd.to_numeric(candidate, errors="coerce").fillna(0.0).astype(float)
    abs_sum = float((a - c).abs().sum())
    total_actual = float(a.sum())
    return {
        "sales_total": total_actual,
        "candidate_total": float(c.sum()),
        "total_difference_candidate_minus_sales": float(c.sum() - total_actual),
        "daily_MAE": float((a - c).abs().mean()),
        "daily_WAPE_pct": abs_sum / abs(total_actual) * 100 if total_actual else np.nan,
    }


def main() -> None:
    print("=" * 76)
    print("KIEM TRA PHI VAN CHUYEN VA DOI CHIEU DON HOAN TRA")
    print("Chi doc du lieu goc; chi tao bao cao audit bo sung.")
    print("=" * 76)

    sales = read_csv("analytical", "sales.csv", usecols=["Date", "Revenue", "COGS"])
    sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce")
    sales = sales.dropna(subset=["Date"]).copy()
    sales["Revenue"] = pd.to_numeric(sales["Revenue"], errors="coerce").fillna(0.0)
    sales["COGS"] = pd.to_numeric(sales["COGS"], errors="coerce").fillna(0.0)

    orders = read_csv("transaction", "orders.csv", usecols=["order_id", "order_date", "order_status"])
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["status_clean"] = orders["order_status"].astype("string").str.strip().str.lower()

    items = read_csv(
        "transaction", "order_items.csv",
        usecols=["order_id", "product_id", "quantity", "unit_price", "discount_amount"],
    )
    products = read_csv("master", "products.csv", usecols=["product_id", "cogs"])
    items = items.merge(products, on="product_id", how="left", validate="many_to_one")
    for col in ["quantity", "unit_price", "discount_amount", "cogs"]:
        items[col] = pd.to_numeric(items[col], errors="coerce")
    items["gross_item"] = items["quantity"] * items["unit_price"]
    items["net_item"] = items["gross_item"] - items["discount_amount"].fillna(0.0)
    items["item_cogs"] = items["quantity"] * items["cogs"]
    order_items = items.groupby("order_id", as_index=False).agg(
        item_revenue=("net_item", "sum"), item_cogs=("item_cogs", "sum")
    )

    shipments = read_csv("transaction", "shipments.csv", usecols=["order_id", "shipping_fee"])
    shipments["shipping_fee"] = pd.to_numeric(shipments["shipping_fee"], errors="coerce").fillna(0.0)
    ship_by_order = shipments.groupby("order_id", as_index=False).agg(
        shipping_fee=("shipping_fee", "sum"), shipment_rows=("shipping_fee", "size")
    )

    payments = read_csv("transaction", "payments.csv", usecols=["order_id", "payment_value"])
    payments["payment_value"] = pd.to_numeric(payments["payment_value"], errors="coerce").fillna(0.0)

    returns = read_csv("transaction", "returns.csv", usecols=["return_id", "order_id", "return_date", "return_quantity", "refund_amount"])
    returns["return_date"] = pd.to_datetime(returns["return_date"], errors="coerce")
    returns["refund_amount"] = pd.to_numeric(returns["refund_amount"], errors="coerce").fillna(0.0)
    returns["return_quantity"] = pd.to_numeric(returns["return_quantity"], errors="coerce").fillna(0.0)

    # Gan du lieu cap don hang, sau do tong hop theo ngay dat don.
    orders_aug = orders.merge(order_items, on="order_id", how="left", validate="one_to_one")
    orders_aug = orders_aug.merge(ship_by_order, on="order_id", how="left", validate="one_to_one")
    orders_aug = orders_aug.merge(payments, on="order_id", how="left", validate="one_to_one")
    for col in ["item_revenue", "item_cogs", "shipping_fee", "payment_value"]:
        orders_aug[col] = orders_aug[col].fillna(0.0)
    orders_aug["item_plus_shipping"] = orders_aug["item_revenue"] + orders_aug["shipping_fee"]

    # Xem phi van chuyen co giai thich khoan chenh lech hay khong.
    by_day = orders_aug.groupby("order_date", as_index=False).agg(
        item_revenue=("item_revenue", "sum"),
        shipping_fee=("shipping_fee", "sum"),
        item_plus_shipping=("item_plus_shipping", "sum"),
        payment_value=("payment_value", "sum"),
        item_cogs=("item_cogs", "sum"),
        order_count=("order_id", "nunique"),
    ).rename(columns={"order_date": "Date"})
    daily = sales.merge(by_day, on="Date", how="left")
    numeric_cols = ["item_revenue", "shipping_fee", "item_plus_shipping", "payment_value", "item_cogs", "order_count"]
    daily[numeric_cols] = daily[numeric_cols].fillna(0.0)

    candidates = [
        ("item_revenue_all_status", "item_revenue"),
        ("item_revenue_plus_shipping_all_status", "item_plus_shipping"),
        ("payment_value_all_status", "payment_value"),
        ("payment_plus_shipping_all_status", None),
    ]
    daily["payment_plus_shipping"] = daily["payment_value"] + daily["shipping_fee"]
    candidates[-1] = ("payment_plus_shipping_all_status", "payment_plus_shipping")

    status_summary = orders_aug.groupby("status_clean", dropna=False).agg(
        order_count=("order_id", "nunique"),
        item_revenue=("item_revenue", "sum"),
        shipping_fee=("shipping_fee", "sum"),
        payment_value=("payment_value", "sum"),
    ).reset_index()

    metric_rows = []
    for label, col in candidates:
        vals = money_metrics(daily["Revenue"], daily[col])
        vals["scenario"] = label
        vals["daily_days_with_orders"] = int((daily["order_count"] > 0).sum())
        metric_rows.append(vals)
    metrics = pd.DataFrame(metric_rows)[[
        "scenario", "sales_total", "candidate_total", "total_difference_candidate_minus_sales",
        "daily_MAE", "daily_WAPE_pct", "daily_days_with_orders"
    ]]

    # So sanh tap ma don co status=returned va tap ma don co return record.
    returned_status_ids = set(orders.loc[orders["status_clean"].eq("returned"), "order_id"].dropna())
    return_record_ids = set(returns["order_id"].dropna())
    status_no_return = sorted(returned_status_ids - return_record_ids)
    return_not_status = sorted(return_record_ids - returned_status_ids)

    returns_joined = returns.merge(
        orders[["order_id", "status_clean"]], on="order_id", how="left", validate="many_to_one"
    )
    return_status_summary = returns_joined.groupby("status_clean", dropna=False).agg(
        return_rows=("return_id", "count"),
        unique_orders=("order_id", "nunique"),
        refund_amount=("refund_amount", "sum"),
        return_quantity=("return_quantity", "sum"),
    ).reset_index()

    mismatch_rows = []
    for label, ids in [
        ("returned_status_without_return_record", status_no_return),
        ("has_return_record_but_status_not_returned", return_not_status),
    ]:
        if ids:
            temp = orders.loc[orders["order_id"].isin(ids), ["order_id", "status_clean"]].copy()
            temp["mismatch_type"] = label
            mismatch_rows.append(temp)
    mismatch_examples = pd.concat(mismatch_rows, ignore_index=True) if mismatch_rows else pd.DataFrame(
        columns=["order_id", "status_clean", "mismatch_type"]
    )

    # Top 20 ngay co chenh lech tuyet doi lon nhat, theo hai ung vien quan trong.
    daily["diff_items_plus_shipping"] = daily["item_plus_shipping"] - daily["Revenue"]
    daily["abs_diff_items_plus_shipping"] = daily["diff_items_plus_shipping"].abs()
    top_days = daily.sort_values("abs_diff_items_plus_shipping", ascending=False).head(20)[[
        "Date", "Revenue", "item_revenue", "shipping_fee", "item_plus_shipping",
        "diff_items_plus_shipping", "order_count"
    ]]

    status_summary.to_csv(AUDIT / "15_doanh_thu_va_phi_ship_theo_trang_thai.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(AUDIT / "16_doi_chieu_co_phi_van_chuyen.csv", index=False, encoding="utf-8-sig")
    return_status_summary.to_csv(AUDIT / "17_hoan_tra_theo_trang_thai_don.csv", index=False, encoding="utf-8-sig")
    mismatch_examples.to_csv(AUDIT / "18_ma_don_chenh_trang_thai_hoan.csv", index=False, encoding="utf-8-sig")
    top_days.to_csv(AUDIT / "19_top_ngay_chenh_lech_doanh_thu.csv", index=False, encoding="utf-8-sig")

    report = []
    report.append("KIEM TRA BO SUNG PHI VAN CHUYEN VA HOAN TRA")
    report.append("Chi doc CSV goc; cac ket qua la chan doan, khong tu dong loc don.")
    report.append("")
    report.append(f"Tong sales.csv Revenue: {sales['Revenue'].sum():,.2f}")
    report.append(f"Tong doanh thu tu order_items: {orders_aug['item_revenue'].sum():,.2f}")
    report.append(f"Tong shipping_fee: {orders_aug['shipping_fee'].sum():,.2f}")
    report.append(f"Tong item_revenue + shipping_fee: {orders_aug['item_plus_shipping'].sum():,.2f}")
    report.append(f"Tong payment_value: {orders_aug['payment_value'].sum():,.2f}")
    report.append("")
    report.append("DOI CHIEU CAC UNG VIEN (WAPE tinh tren sai so tung ngay):")
    report.append(metrics.to_string(index=False))
    report.append("")
    report.append(f"So don status=returned: {len(returned_status_ids):,}")
    report.append(f"So don co it nhat mot return record: {len(return_record_ids):,}")
    report.append(f"Don status=returned nhung khong co return record: {len(status_no_return):,}")
    report.append(f"Don co return record nhung status khong phai returned: {len(return_not_status):,}")
    report.append(f"Tong return records: {len(returns):,}")
    report.append(f"Tong so luong hoan: {returns['return_quantity'].sum():,.0f}")
    report.append(f"Tong tien hoan: {returns['refund_amount'].sum():,.2f}")
    report.append("")
    report.append("Cac file chi tiet: 15 den 19 trong thu muc audit.")
    (AUDIT / "20_ket_luan_phi_ship_va_hoan_tra.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))
    print(f"\nDa luu bao cao bo sung tai: {AUDIT}")
    print("Du lieu goc khong bi sua hoac xoa.")


if __name__ == "__main__":
    main()
