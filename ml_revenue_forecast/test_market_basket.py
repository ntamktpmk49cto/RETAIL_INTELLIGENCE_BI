"""Unit/integration tests for the DATATHON Market Basket Analysis module.

Run at AI_SemanticSearch project root:
  .venv\\Scripts\\python.exe -m unittest ml_revenue_forecast.test_market_basket -v
"""
from __future__ import annotations

import unittest

import pandas as pd

from ml_revenue_forecast.market_basket import build_market_basket_rules


class MarketBasketRulesTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame({
            "order_id": [1, 2, 3, 4],
            "order_status": ["delivered", "delivered", "returned", "delivered"],
        })
        self.items = pd.DataFrame({
            "order_id": [1, 1, 1, 2, 2, 2, 3, 3, 4],
            "product_id": [10, 20, 20, 10, 20, 30, 10, 30, 30],
            "quantity":   [1,  2,  1,  1,  1,  1,  1,  1,  2],
        })
        self.products = pd.DataFrame({
            "product_id": [10, 20, 30],
            "product_name": ["A", "B", "C"],
            "category": ["Top", "Top", "Bottom"],
            "price": [100.0, 200.0, 300.0],
        })

    def test_returned_order_is_excluded_and_duplicate_line_is_deduplicated(self):
        rules, pairs, meta = build_market_basket_rules(
            self.orders, self.items, self.products
        )
        self.assertEqual(meta["delivered_order_count"], 3)
        self.assertEqual(meta["multi_product_order_count"], 2)
        self.assertEqual(meta["unique_pair_count"], 3)
        self.assertEqual(meta["duplicate_order_product_lines_removed"], 1)
        ab = rules.loc[
            rules["antecedent_id"].eq(10) & rules["consequent_id"].eq(20)
        ].iloc[0]
        self.assertEqual(ab["pair_order_count"], 2)
        self.assertAlmostEqual(ab["support"], 2 / 3)
        self.assertAlmostEqual(ab["confidence"], 1.0)
        self.assertAlmostEqual(ab["lift"], 1.5)

    def test_pairs_are_undirected_but_rules_are_directional(self):
        rules, pairs, _ = build_market_basket_rules(
            self.orders, self.items, self.products
        )
        self.assertEqual(len(pairs), 3)
        self.assertEqual(len(rules), 6)
        ab = rules.loc[rules["antecedent_id"].eq(10) & rules["consequent_id"].eq(20)].iloc[0]
        ba = rules.loc[rules["antecedent_id"].eq(20) & rules["consequent_id"].eq(10)].iloc[0]
        self.assertAlmostEqual(ab["confidence"], ba["confidence"])

    def test_missing_required_column_raises(self):
        with self.assertRaises(ValueError):
            build_market_basket_rules(
                self.orders.drop(columns=["order_status"]),
                self.items,
                self.products,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
