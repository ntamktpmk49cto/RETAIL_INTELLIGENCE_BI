"""Kiểm thử module dự báo và entry point Retail Intelligence độc lập.

Chạy tại thư mục gốc:
    python -m unittest ml_revenue_forecast.test_forecast -v
Lưu ý: forecast tests cần đúng scikit-learn được ghi trong metadata model.
"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import pandas as pd
import sklearn

from ml_revenue_forecast.predict import forecast_revenue

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
SALES_PATH = BASE / "data" / "raw" / "analytical" / "sales.csv"
MODEL_METADATA = BASE / "artifacts" / "svr_deployment_metadata.json"
PREPROCESSING_METADATA = BASE / "processed" / "metadata.json"
APP_PATH = PROJECT_ROOT / "retail_bi_app.py"


class ForecastTests(unittest.TestCase):
    def test_dataset_and_model_metadata(self):
        self.assertTrue(SALES_PATH.is_file())
        self.assertTrue(MODEL_METADATA.is_file())
        self.assertTrue(PREPROCESSING_METADATA.is_file())
        sales = pd.read_csv(SALES_PATH, encoding="utf-8-sig")
        self.assertTrue({"Date", "Revenue"}.issubset(sales.columns))
        self.assertEqual(len(sales), 3833)
        model = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
        prep = json.loads(PREPROCESSING_METADATA.read_text(encoding="utf-8"))
        self.assertEqual(model["sklearn_version"], sklearn.__version__)
        self.assertEqual(model["feature_count"], 26)
        self.assertEqual(model["feature_columns"], prep["feature_columns"])

    def _check_horizon(self, days: int):
        result = forecast_revenue(days)
        self.assertEqual(len(result), days)
        self.assertTrue({"Date", "step_ahead", "predicted_Revenue"}.issubset(result.columns))
        sales = pd.read_csv(SALES_PATH, encoding="utf-8-sig", usecols=["Date"])
        last_date = pd.to_datetime(sales["Date"]).max().normalize()
        expected = pd.date_range(last_date + pd.Timedelta(days=1), periods=days, freq="D")
        actual = pd.to_datetime(result["Date"]).dt.normalize()
        self.assertEqual(list(actual), list(expected))
        values = pd.to_numeric(result["predicted_Revenue"], errors="coerce")
        self.assertFalse(values.isna().any())
        self.assertTrue(all(math.isfinite(float(v)) for v in values))

    def test_forecast_seven_days(self):
        self._check_horizon(7)

    def test_forecast_thirty_days(self):
        self._check_horizon(30)

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            forecast_revenue(14)

    def test_independent_bi_entrypoint(self):
        source = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("ml_revenue_forecast.bi_forecast_page", source)
        self.assertIn("ml_revenue_forecast.bi_market_basket_page", source)
        self.assertIn("ml_revenue_forecast.bi_product_analytics_page", source)
        self.assertNotIn("import app", source)
        self.assertNotIn("pyodbc", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
