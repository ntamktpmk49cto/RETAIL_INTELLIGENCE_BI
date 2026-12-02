"""Unit tests cho Product Analytics."""
from __future__ import annotations

import unittest

import pandas as pd

from ml_revenue_forecast.product_analytics import (
    build_product_analytics,
    summarize_categories,
    summarize_products,
)


class ProductAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame([
            {"order_id": 1, "order_date": "2022-01-01", "order_status": "delivered"},
            {"order_id": 2, "order_date": "2022-01-02", "order_status": "delivered"},
            {"order_id": 3, "order_date": "2022-01-03", "order_status": "returned"},
            {"order_id": 4, "order_date": "2022-01-04", "order_status": "cancelled"},
        ])
        self.items = pd.DataFrame([
            {"order_id": 1, "product_id": 101, "quantity": 2, "unit_price": 100.0, "discount_amount": 10.0},
            {"order_id": 1, "product_id": 102, "quantity": 1, "unit_price": 50.0, "discount_amount": 0.0},
            {"order_id": 2, "product_id": 101, "quantity": 1, "unit_price": 90.0, "discount_amount": 0.0},
            {"order_id": 3, "product_id": 102, "quantity": 5, "unit_price": 50.0, "discount_amount": 0.0},
            {"order_id": 4, "product_id": 101, "quantity": 8, "unit_price": 90.0, "discount_amount": 0.0},
        ])
        self.products = pd.DataFrame([
            {"product_id": 101, "product_name": "Product A", "category": "Casual", "segment": "Everyday", "price": 100.0},
            {"product_id": 102, "product_name": "Product B", "category": "Outdoor", "segment": "Active", "price": 50.0},
        ])
        self.inventory = pd.DataFrame([
            {"snapshot_date": "2022-01-31", "product_id": 101, "stock_on_hand": 7, "units_sold": 3,
             "stockout_days": 1, "fill_rate": .95, "stockout_flag": 1, "overstock_flag": 0,
             "product_name": "Product A", "category": "Casual", "segment": "Everyday"},
            {"snapshot_date": "2022-01-31", "product_id": 102, "stock_on_hand": 5, "units_sold": 1,
             "stockout_days": 0, "fill_rate": 1.0, "stockout_flag": 0, "overstock_flag": 1,
             "product_name": "Product B", "category": "Outdoor", "segment": "Active"},
        ])

    def test_only_delivered_orders_are_included_and_net_value_is_correct(self):
        detail, latest_inventory, meta = build_product_analytics(
            self.orders, self.items, self.products, self.inventory
        )
        self.assertEqual(detail["order_id"].nunique(), 2)
        self.assertEqual(int(detail["quantity"].sum()), 4)
        self.assertAlmostEqual(float(detail["net_item_value"].sum()), 330.0)
        self.assertEqual(meta["delivered_order_count"], 2)
        self.assertEqual(len(latest_inventory), 2)

    def test_product_and_category_summaries(self):
        detail, _, _ = build_product_analytics(
            self.orders, self.items, self.products, self.inventory
        )
        products = summarize_products(detail).set_index("product_id")
        categories = summarize_categories(detail).set_index("category")
        self.assertEqual(int(products.loc[101, "quantity_sold"]), 3)
        self.assertEqual(int(products.loc[101, "order_count"]), 2)
        self.assertAlmostEqual(float(products.loc[101, "net_item_value"]), 280.0)
        self.assertEqual(int(categories.loc["Casual", "product_count"]), 1)
        self.assertAlmostEqual(float(categories["net_item_value"].sum()), 330.0)

    def test_duplicate_inventory_snapshot_product_is_rejected(self):
        duplicated = pd.concat([self.inventory, self.inventory.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "inventory.csv có bản ghi trùng"):
            build_product_analytics(self.orders, self.items, self.products, duplicated)


if __name__ == "__main__":
    unittest.main(verbosity=2)
