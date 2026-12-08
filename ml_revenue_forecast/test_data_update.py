from __future__ import annotations

import unittest

import pandas as pd

from ml_revenue_forecast.data_update import merge_dataset, validate_dataset


class DataUpdateTests(unittest.TestCase):
    def test_sales_upsert_replaces_matching_date_and_keeps_new_day(self):
        old = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02"],
            "Revenue": [100.0, 200.0],
        })
        new = pd.DataFrame({
            "Date": ["2024-01-02", "2024-01-03"],
            "Revenue": [250.0, 300.0],
        })
        result = merge_dataset("sales.csv", old, new, "upsert")
        self.assertEqual(len(result), 3)
        self.assertEqual(float(result.loc[result["Date"].eq(pd.Timestamp("2024-01-02")), "Revenue"].iloc[0]), 250.0)

    def test_sales_rejects_date_gap_after_merge(self):
        old = pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"], "Revenue": [1, 2]})
        new = pd.DataFrame({"Date": ["2024-01-04"], "Revenue": [4]})
        with self.assertRaisesRegex(ValueError, "thiếu 1 ngày"):
            merge_dataset("sales.csv", old, new, "upsert")

    def test_order_items_upsert_appends_rows(self):
        cols = {
            "order_id": [1], "product_id": [10], "quantity": [1],
            "unit_price": [100.0], "discount_amount": [0.0],
        }
        old = pd.DataFrame(cols)
        new = pd.DataFrame({
            "order_id": [2], "product_id": [11], "quantity": [2],
            "unit_price": [200.0], "discount_amount": [10.0],
        })
        result = merge_dataset("order_items.csv", old, new, "upsert")
        self.assertEqual(len(result), 2)

    def test_duplicate_products_are_rejected(self):
        frame = pd.DataFrame({
            "product_id": [1, 1], "product_name": ["A", "A"],
            "category": ["C", "C"], "segment": ["S", "S"], "price": [10, 10],
        })
        with self.assertRaisesRegex(ValueError, "product_id bị trùng"):
            validate_dataset("products.csv", frame)


if __name__ == "__main__":
    unittest.main()
