"""Market Basket Analysis cho DATATHON 2026.

Chỉ sử dụng đơn hàng có trạng thái ``delivered``. Mỗi sản phẩm được tính
một lần trong một giỏ hàng (order_id), bất kể số lượng hoặc số dòng trùng.
Support được tính trên tổng số đơn delivered; confidence và lift là luật
kết hợp có hướng A -> B.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
ORDERS_PATH = RAW_DIR / "transaction" / "orders.csv"
ORDER_ITEMS_PATH = RAW_DIR / "transaction" / "order_items.csv"
PRODUCTS_PATH = RAW_DIR / "master" / "products.csv"


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} thiếu cột bắt buộc: {', '.join(sorted(missing))}")


def build_market_basket_rules(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Tạo luật A -> B và bảng cặp sản phẩm từ các đơn delivered.

    Parameters
    ----------
    orders:
        Cần có order_id và order_status.
    order_items:
        Cần có order_id và product_id; quantity không tham gia đếm đồng xuất hiện.
    products:
        Cần có product_id; các trường mô tả có thể có product_name, category,
        segment, price.

    Returns
    -------
    rules_df:
        Mỗi dòng là một luật có hướng A -> B.
    pairs_df:
        Mỗi dòng là một cặp không có hướng, dùng cho bảng cặp phổ biến.
    metadata:
        Các số liệu kiểm tra phạm vi và kích thước giỏ hàng.
    """
    _require_columns(orders, {"order_id", "order_status"}, "orders.csv")
    _require_columns(order_items, {"order_id", "product_id"}, "order_items.csv")
    _require_columns(products, {"product_id"}, "products.csv")

    order_frame = orders[["order_id", "order_status"]].copy()
    order_frame["order_id"] = pd.to_numeric(order_frame["order_id"], errors="coerce")
    order_frame = order_frame.dropna(subset=["order_id", "order_status"])
    order_frame["order_id"] = order_frame["order_id"].astype("int64")
    order_frame["order_status"] = order_frame["order_status"].astype(str).str.strip().str.lower()

    # Không gộp shipped/paid/created/returned vào giỏ hàng đã hoàn tất.
    delivered = order_frame.loc[order_frame["order_status"].eq("delivered"), "order_id"]
    delivered_ids = set(delivered.astype("int64").tolist())
    if not delivered_ids:
        raise ValueError("Không tìm thấy đơn hàng có trạng thái delivered.")

    item_frame = order_items[["order_id", "product_id"]].copy()
    item_frame["order_id"] = pd.to_numeric(item_frame["order_id"], errors="coerce")
    item_frame["product_id"] = pd.to_numeric(item_frame["product_id"], errors="coerce")
    item_frame = item_frame.dropna(subset=["order_id", "product_id"]).copy()
    item_frame["order_id"] = item_frame["order_id"].astype("int64")
    item_frame["product_id"] = item_frame["product_id"].astype("int64")
    item_frame = item_frame.loc[item_frame["order_id"].isin(delivered_ids)]

    # Một product_id chỉ xuất hiện một lần trong mỗi basket.
    item_frame = item_frame.drop_duplicates(["order_id", "product_id"])
    if item_frame.empty:
        raise ValueError("Không có dòng sản phẩm hợp lệ thuộc các đơn delivered.")

    product_frame = products.copy()
    product_frame["product_id"] = pd.to_numeric(product_frame["product_id"], errors="coerce")
    product_frame = product_frame.dropna(subset=["product_id"]).copy()
    product_frame["product_id"] = product_frame["product_id"].astype("int64")
    if product_frame["product_id"].duplicated().any():
        raise ValueError("products.csv có product_id trùng lặp.")

    optional_fields = [c for c in ["product_name", "category", "segment", "price"] if c in product_frame.columns]
    product_frame = product_frame[["product_id", *optional_fields]].copy()
    if "product_name" not in product_frame:
        product_frame["product_name"] = product_frame["product_id"].map(lambda x: f"Product {x}")
    if "category" not in product_frame:
        product_frame["category"] = "Chưa phân loại"
    if "segment" not in product_frame:
        product_frame["segment"] = ""
    if "price" not in product_frame:
        product_frame["price"] = np.nan

    valid_product_ids = set(product_frame["product_id"].tolist())
    unmatched_product_ids = set(item_frame["product_id"].unique().tolist()) - valid_product_ids
    if unmatched_product_ids:
        raise ValueError(
            f"Có {len(unmatched_product_ids):,} product_id trong order_items.csv không tồn tại trong products.csv."
        )

    item_frame = item_frame.sort_values(["order_id", "product_id"], kind="mergesort")
    order_values = item_frame["order_id"].to_numpy(dtype=np.int64)
    product_values = item_frame["product_id"].to_numpy(dtype=np.int64)

    # Tạo ranh giới basket bằng NumPy, tránh groupby.apply trên hơn 500 nghìn đơn.
    starts = np.r_[0, np.flatnonzero(order_values[1:] != order_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(order_values)]

    single_counts: Counter[int] = Counter()
    pair_counts: Counter[tuple[int, int]] = Counter()
    basket_sizes: list[int] = []
    for start, end in zip(starts, ends):
        basket = product_values[start:end]
        # Dữ liệu đã drop_duplicates và sort nên basket chứa product_id duy nhất.
        basket_size = int(end - start)
        basket_sizes.append(basket_size)
        single_counts.update(map(int, basket))
        if basket_size >= 2:
            pair_counts.update(combinations(map(int, basket), 2))

    total_delivered_orders = len(delivered_ids)
    multi_product_orders = sum(size >= 2 for size in basket_sizes)
    product_lookup = product_frame.set_index("product_id").to_dict(orient="index")

    pair_records: list[dict[str, Any]] = []
    rule_records: list[dict[str, Any]] = []
    for (product_a, product_b), pair_count in pair_counts.items():
        count_a = int(single_counts[product_a])
        count_b = int(single_counts[product_b])
        support = pair_count / total_delivered_orders
        support_a = count_a / total_delivered_orders
        support_b = count_b / total_delivered_orders
        confidence_ab = pair_count / count_a
        confidence_ba = pair_count / count_b
        lift_ab = confidence_ab / support_b if support_b else np.nan
        lift_ba = confidence_ba / support_a if support_a else np.nan

        a = product_lookup[product_a]
        b = product_lookup[product_b]
        pair_records.append({
            "product_a_id": product_a,
            "product_a_name": a.get("product_name", f"Product {product_a}"),
            "product_a_category": a.get("category", "Chưa phân loại"),
            "product_b_id": product_b,
            "product_b_name": b.get("product_name", f"Product {product_b}"),
            "product_b_category": b.get("category", "Chưa phân loại"),
            "pair_order_count": int(pair_count),
            "support": support,
        })

        for antecedent, consequent, antecedent_count, consequent_count, confidence, lift in [
            (product_a, product_b, count_a, count_b, confidence_ab, lift_ab),
            (product_b, product_a, count_b, count_a, confidence_ba, lift_ba),
        ]:
            ant = product_lookup[antecedent]
            con = product_lookup[consequent]
            rule_records.append({
                "antecedent_id": antecedent,
                "antecedent_name": ant.get("product_name", f"Product {antecedent}"),
                "antecedent_category": ant.get("category", "Chưa phân loại"),
                "antecedent_order_count": antecedent_count,
                "consequent_id": consequent,
                "consequent_name": con.get("product_name", f"Product {consequent}"),
                "consequent_category": con.get("category", "Chưa phân loại"),
                "consequent_price": con.get("price", np.nan),
                "pair_order_count": int(pair_count),
                "support": support,
                "confidence": confidence,
                "lift": lift,
                "total_delivered_orders": total_delivered_orders,
            })

    pairs_df = pd.DataFrame(pair_records)
    rules_df = pd.DataFrame(rule_records)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(
            ["pair_order_count", "support"], ascending=[False, False]
        ).reset_index(drop=True)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            ["pair_order_count", "confidence"], ascending=[False, False]
        ).reset_index(drop=True)

    metadata = {
        "total_orders_in_orders_file": int(len(order_frame)),
        "delivered_order_count": int(total_delivered_orders),
        "multi_product_order_count": int(multi_product_orders),
        "multi_product_order_rate": float(multi_product_orders / total_delivered_orders),
        "unique_sold_product_count": int(len(single_counts)),
        "unique_pair_count": int(len(pair_counts)),
        "directed_rule_count": int(len(rules_df)),
        "max_products_per_order": int(max(basket_sizes)) if basket_sizes else 0,
        "duplicate_order_product_lines_removed": int(
            len(order_items.loc[pd.to_numeric(order_items["order_id"], errors="coerce").isin(delivered_ids)])
            - len(item_frame)
        ),
    }
    return rules_df, pairs_df, metadata


def load_market_basket_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Đọc ba bảng DATATHON và tạo luật kết hợp."""
    required_paths = [ORDERS_PATH, ORDER_ITEMS_PATH, PRODUCTS_PATH]
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy các file dữ liệu Market Basket Analysis:\n"
            + "\n".join(str(path) for path in missing)
        )

    orders = pd.read_csv(ORDERS_PATH, usecols=["order_id", "order_status"])
    order_items = pd.read_csv(ORDER_ITEMS_PATH, usecols=["order_id", "product_id"])
    products = pd.read_csv(
        PRODUCTS_PATH,
        usecols=lambda col: col in {"product_id", "product_name", "category", "segment", "price"},
    )
    return build_market_basket_rules(orders, order_items, products)
