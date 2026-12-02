"""Phân tích hiệu quả sản phẩm và ảnh chụp tồn kho trên DATATHON 2026.

Quy ước:
- Doanh số sản phẩm lấy từ các dòng order_items thuộc đơn delivered.
- Giá trị hàng hóa sau giảm giá = quantity * unit_price - discount_amount.
- Chỉ số này là giá trị hàng hóa theo giao dịch, không thay thế target Revenue
  trong sales.csv và không được xem là số liệu đã hòa giải với sales.csv.
- inventory.csv là ảnh chụp tồn kho cuối tháng; trang dùng snapshot mới nhất
  và hiển thị rõ số sản phẩm có bản ghi trong snapshot đó.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
ORDERS_PATH = RAW_DIR / "transaction" / "orders.csv"
ORDER_ITEMS_PATH = RAW_DIR / "transaction" / "order_items.csv"
PRODUCTS_PATH = RAW_DIR / "master" / "products.csv"
INVENTORY_PATH = RAW_DIR / "operational" / "inventory.csv"


def _require_columns(frame: pd.DataFrame, required: set[str], table_name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{table_name} thiếu cột bắt buộc: {', '.join(sorted(missing))}")


def build_product_analytics(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    inventory: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Làm sạch và liên kết dữ liệu giao dịch với danh mục và tồn kho.

    Returns
    -------
    sales_detail:
        Các dòng hàng thuộc đơn delivered, đã bổ sung product attributes và
        gross_item_value / net_item_value.
    latest_inventory:
        Ảnh chụp tồn kho ở snapshot_date mới nhất.
    metadata:
        Các số liệu kiểm tra quy mô dữ liệu và phạm vi thời gian.
    """
    _require_columns(orders, {"order_id", "order_date", "order_status"}, "orders.csv")
    _require_columns(
        order_items,
        {"order_id", "product_id", "quantity", "unit_price", "discount_amount"},
        "order_items.csv",
    )
    _require_columns(
        products,
        {"product_id", "product_name", "category", "segment", "price"},
        "products.csv",
    )
    _require_columns(
        inventory,
        {
            "snapshot_date", "product_id", "stock_on_hand", "units_sold",
            "stockout_days", "fill_rate", "stockout_flag", "overstock_flag",
            "product_name", "category", "segment",
        },
        "inventory.csv",
    )

    order_frame = orders[["order_id", "order_date", "order_status"]].copy()
    order_frame["order_id"] = pd.to_numeric(order_frame["order_id"], errors="coerce")
    order_frame["order_date"] = pd.to_datetime(order_frame["order_date"], errors="coerce")
    order_frame["order_status"] = order_frame["order_status"].astype("string").str.strip().str.lower()
    order_frame = order_frame.dropna(subset=["order_id", "order_date", "order_status"])
    order_frame["order_id"] = order_frame["order_id"].astype("int64")
    if order_frame["order_id"].duplicated().any():
        raise ValueError("orders.csv có order_id trùng; cần kiểm tra khóa chính trước khi tổng hợp.")

    delivered_orders = order_frame.loc[
        order_frame["order_status"].eq("delivered"), ["order_id", "order_date"]
    ].copy()
    if delivered_orders.empty:
        raise ValueError("Không tìm thấy đơn hàng có trạng thái delivered.")

    item_columns = ["order_id", "product_id", "quantity", "unit_price", "discount_amount"]
    item_frame = order_items[item_columns].copy()
    for column in item_columns:
        item_frame[column] = pd.to_numeric(item_frame[column], errors="coerce")
    item_frame = item_frame.dropna(subset=item_columns).copy()
    item_frame["order_id"] = item_frame["order_id"].astype("int64")
    item_frame["product_id"] = item_frame["product_id"].astype("int64")
    item_frame["quantity"] = item_frame["quantity"].astype("int64")
    item_frame = item_frame.loc[item_frame["quantity"].gt(0)].copy()

    # Giữ nguyên các dòng chi tiết hợp lệ; không drop duplicate order/product ở đây,
    # vì nhiều dòng hàng có cùng mã sản phẩm vẫn phải được cộng vào số lượng/giá trị.
    detail = item_frame.merge(delivered_orders, on="order_id", how="inner", validate="many_to_one")

    product_frame = products[["product_id", "product_name", "category", "segment", "price"]].copy()
    product_frame["product_id"] = pd.to_numeric(product_frame["product_id"], errors="coerce")
    product_frame["price"] = pd.to_numeric(product_frame["price"], errors="coerce")
    product_frame = product_frame.dropna(subset=["product_id"]).copy()
    product_frame["product_id"] = product_frame["product_id"].astype("int64")
    if product_frame["product_id"].duplicated().any():
        raise ValueError("products.csv có product_id trùng; cần kiểm tra khóa chính trước khi tổng hợp.")

    detail = detail.merge(product_frame, on="product_id", how="left", validate="many_to_one")
    if detail["product_name"].isna().any():
        missing_ids = int(detail.loc[detail["product_name"].isna(), "product_id"].nunique())
        raise ValueError(f"Có {missing_ids:,} product_id trong giao dịch không có trong products.csv.")

    detail["category"] = detail["category"].fillna("Chưa phân loại")
    detail["segment"] = detail["segment"].fillna("Chưa phân loại")
    detail["gross_item_value"] = detail["quantity"] * detail["unit_price"]
    detail["net_item_value"] = detail["gross_item_value"] - detail["discount_amount"]
    if (detail["net_item_value"] < -0.01).any():
        raise ValueError("Có dòng giá trị hàng hóa sau giảm giá âm; cần kiểm tra discount_amount.")

    inventory_frame = inventory.copy()
    inventory_frame["snapshot_date"] = pd.to_datetime(inventory_frame["snapshot_date"], errors="coerce")
    inventory_frame["product_id"] = pd.to_numeric(inventory_frame["product_id"], errors="coerce")
    inventory_frame = inventory_frame.dropna(subset=["snapshot_date", "product_id"]).copy()
    inventory_frame["product_id"] = inventory_frame["product_id"].astype("int64")
    if inventory_frame.duplicated(["snapshot_date", "product_id"]).any():
        raise ValueError("inventory.csv có bản ghi trùng theo snapshot_date và product_id.")
    latest_date = inventory_frame["snapshot_date"].max()
    latest_inventory = inventory_frame.loc[inventory_frame["snapshot_date"].eq(latest_date)].copy()
    if latest_inventory.empty:
        raise ValueError("Không có bản ghi tồn kho hợp lệ.")

    metadata: dict[str, Any] = {
        "source_order_rows": int(len(order_frame)),
        "delivered_order_count": int(delivered_orders["order_id"].nunique()),
        "delivered_line_count": int(len(detail)),
        "sales_start_date": detail["order_date"].min(),
        "sales_end_date": detail["order_date"].max(),
        "catalog_product_count": int(product_frame["product_id"].nunique()),
        "sold_product_count": int(detail["product_id"].nunique()),
        "delivered_quantity": int(detail["quantity"].sum()),
        "gross_item_value": float(detail["gross_item_value"].sum()),
        "discount_amount": float(detail["discount_amount"].sum()),
        "net_item_value": float(detail["net_item_value"].sum()),
        "inventory_snapshot_date": latest_date,
        "inventory_product_count": int(latest_inventory["product_id"].nunique()),
        "inventory_stock_on_hand": int(latest_inventory["stock_on_hand"].sum()),
        "inventory_units_sold": int(latest_inventory["units_sold"].sum()),
        "inventory_stockout_flag_count": int(latest_inventory["stockout_flag"].fillna(0).astype(int).sum()),
        "inventory_overstock_flag_count": int(latest_inventory["overstock_flag"].fillna(0).astype(int).sum()),
        "inventory_stockout_days": int(latest_inventory["stockout_days"].sum()),
        "inventory_mean_fill_rate": float(latest_inventory["fill_rate"].mean()),
    }
    return detail, latest_inventory, metadata


def load_product_analytics_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Đọc các CSV cần thiết cho Product Analytics."""
    paths = [ORDERS_PATH, ORDER_ITEMS_PATH, PRODUCTS_PATH, INVENTORY_PATH]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy file dữ liệu Product Analytics:\n" + "\n".join(str(path) for path in missing)
        )

    orders = pd.read_csv(ORDERS_PATH, usecols=["order_id", "order_date", "order_status"])
    order_items = pd.read_csv(
        ORDER_ITEMS_PATH,
        usecols=["order_id", "product_id", "quantity", "unit_price", "discount_amount"],
    )
    products = pd.read_csv(
        PRODUCTS_PATH,
        usecols=["product_id", "product_name", "category", "segment", "price"],
    )
    inventory = pd.read_csv(
        INVENTORY_PATH,
        usecols=[
            "snapshot_date", "product_id", "stock_on_hand", "units_sold", "stockout_days",
            "fill_rate", "stockout_flag", "overstock_flag", "product_name", "category", "segment",
        ],
    )
    return build_product_analytics(orders, order_items, products, inventory)


def summarize_products(sales_detail: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp số lượng, số đơn và giá trị hàng hóa ở cấp sản phẩm."""
    if sales_detail.empty:
        return pd.DataFrame(
            columns=[
                "product_id", "product_name", "category", "segment", "quantity_sold",
                "order_count", "gross_item_value", "discount_amount", "net_item_value",
                "average_unit_price",
            ]
        )
    grouped = sales_detail.groupby(
        ["product_id", "product_name", "category", "segment"], as_index=False, dropna=False
    ).agg(
        quantity_sold=("quantity", "sum"),
        order_count=("order_id", "nunique"),
        gross_item_value=("gross_item_value", "sum"),
        discount_amount=("discount_amount", "sum"),
        net_item_value=("net_item_value", "sum"),
        weighted_unit_value=("gross_item_value", "sum"),
    )
    grouped["average_unit_price"] = grouped["weighted_unit_value"] / grouped["quantity_sold"].replace(0, np.nan)
    return grouped.drop(columns="weighted_unit_value").sort_values(
        "net_item_value", ascending=False
    ).reset_index(drop=True)


def summarize_categories(sales_detail: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp hiệu quả bán hàng theo danh mục."""
    if sales_detail.empty:
        return pd.DataFrame(
            columns=["category", "quantity_sold", "order_count", "product_count", "net_item_value", "discount_amount"]
        )
    return sales_detail.groupby("category", as_index=False, dropna=False).agg(
        quantity_sold=("quantity", "sum"),
        order_count=("order_id", "nunique"),
        product_count=("product_id", "nunique"),
        net_item_value=("net_item_value", "sum"),
        discount_amount=("discount_amount", "sum"),
    ).sort_values("net_item_value", ascending=False).reset_index(drop=True)
