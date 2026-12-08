"""Import và cập nhật dữ liệu CSV trực tiếp qua giao diện Streamlit.

Các file sau khi nhập vẫn được lưu vào cấu trúc data/raw hiện tại để những
phân hệ BI đang có tiếp tục đọc cùng một nguồn dữ liệu.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
BACKUP_ROOT = BASE_DIR / "data" / "backups"
IMPORT_LOG_PATH = BASE_DIR / "data" / "import_log.json"
PROCESSED_DIR = BASE_DIR / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"

DATASETS: dict[str, dict[str, Any]] = {
    "sales.csv": {
        "path": RAW_DIR / "analytical" / "sales.csv",
        "required": ["Date", "Revenue"],
        "keys": ["Date"],
        "description": "Doanh thu tổng hợp theo ngày; dùng cho Tổng quan BI và dự báo.",
    },
    "orders.csv": {
        "path": RAW_DIR / "transaction" / "orders.csv",
        "required": ["order_id", "order_date", "order_status"],
        "keys": ["order_id"],
        "description": "Thông tin đơn hàng; trạng thái delivered được dùng trong phân tích mua kèm.",
    },
    "order_items.csv": {
        "path": RAW_DIR / "transaction" / "order_items.csv",
        "required": ["order_id", "product_id", "quantity", "unit_price", "discount_amount"],
        "keys": [],
        "description": "Chi tiết từng dòng sản phẩm trong đơn hàng; không có khóa dòng hàng duy nhất trong schema hiện tại.",
    },
    "products.csv": {
        "path": RAW_DIR / "master" / "products.csv",
        "required": ["product_id", "product_name", "category", "segment", "price"],
        "keys": ["product_id"],
        "description": "Danh mục và thông tin sản phẩm.",
    },
    "inventory.csv": {
        "path": RAW_DIR / "operational" / "inventory.csv",
        "required": [
            "snapshot_date", "product_id", "stock_on_hand", "units_sold",
            "stockout_days", "fill_rate", "stockout_flag", "overstock_flag",
            "product_name", "category", "segment",
        ],
        "keys": ["snapshot_date", "product_id"],
        "description": "Snapshot tồn kho theo sản phẩm và ngày chụp dữ liệu.",
    },
}

ALIASES = {
    "sales": "sales.csv",
    "orders": "orders.csv",
    "order_items": "order_items.csv",
    "products": "products.csv",
    "inventory": "inventory.csv",
}


def identify_dataset(filename: str) -> str | None:
    """Nhận diện dataset theo tên file, cho phép hậu tố như sales_new.csv."""
    stem = Path(filename).stem.lower()
    for prefix, dataset_name in ALIASES.items():
        if stem == prefix or stem.startswith(prefix + "_") or stem.startswith(prefix + "-"):
            return dataset_name
    return None


def _require_columns(frame: pd.DataFrame, required: list[str], dataset_name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} thiếu cột bắt buộc: {', '.join(missing)}. "
            "Vui lòng giữ đúng tên cột trong file mẫu."
        )


def validate_dataset(dataset_name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu và kiểm tra schema trước khi lưu file."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Loại dữ liệu không được hỗ trợ: {dataset_name}")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{dataset_name} không có dòng dữ liệu.")

    result = frame.copy()
    required = DATASETS[dataset_name]["required"]
    _require_columns(result, required, dataset_name)

    if dataset_name == "sales.csv":
        result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
        result["Revenue"] = pd.to_numeric(result["Revenue"], errors="coerce")
        if result["Date"].isna().any():
            raise ValueError("sales.csv có ngày Date trống hoặc không đúng định dạng.")
        if result["Revenue"].isna().any() or not np.isfinite(result["Revenue"].to_numpy(dtype=float)).all():
            raise ValueError("sales.csv có Revenue trống, không phải số hoặc vô cực.")
        result["Date"] = result["Date"].dt.normalize()
        if result["Date"].duplicated().any():
            raise ValueError("sales.csv có Date bị trùng trong file vừa tải lên.")
        result = result.sort_values("Date").reset_index(drop=True)

    elif dataset_name == "orders.csv":
        result["order_id"] = pd.to_numeric(result["order_id"], errors="coerce")
        result["order_date"] = pd.to_datetime(result["order_date"], errors="coerce")
        result["order_status"] = result["order_status"].astype("string").str.strip().str.lower()
        if result["order_id"].isna().any() or result["order_date"].isna().any() or result["order_status"].isna().any() or result["order_status"].eq("").any():
            raise ValueError("orders.csv có order_id, order_date hoặc order_status không hợp lệ.")
        numeric_ids = result["order_id"].to_numpy(dtype=float)
        if not np.isfinite(numeric_ids).all() or not np.equal(numeric_ids, np.floor(numeric_ids)).all():
            raise ValueError("orders.csv: order_id phải là số nguyên hữu hạn.")
        result["order_id"] = result["order_id"].astype("int64")
        if result["order_id"].duplicated().any():
            raise ValueError("orders.csv có order_id bị trùng trong file vừa tải lên.")

    elif dataset_name == "order_items.csv":
        for column in ["order_id", "product_id", "quantity", "unit_price", "discount_amount"]:
            result[column] = pd.to_numeric(result[column], errors="coerce")
            if result[column].isna().any() or not np.isfinite(result[column].to_numpy(dtype=float)).all():
                raise ValueError(f"order_items.csv có {column} trống hoặc không phải số hợp lệ.")
        for column in ["order_id", "product_id", "quantity"]:
            values = result[column].to_numpy(dtype=float)
            if not np.equal(values, np.floor(values)).all():
                raise ValueError(f"order_items.csv: {column} phải là số nguyên.")
            result[column] = result[column].astype("int64")
        if result["quantity"].le(0).any():
            raise ValueError("order_items.csv: quantity phải lớn hơn 0.")
        if result["unit_price"].lt(0).any() or result["discount_amount"].lt(0).any():
            raise ValueError("order_items.csv: unit_price và discount_amount không được âm.")
        if (result["quantity"] * result["unit_price"] - result["discount_amount"] < -0.01).any():
            raise ValueError("order_items.csv có discount_amount lớn hơn giá trị dòng hàng.")

    elif dataset_name == "products.csv":
        result["product_id"] = pd.to_numeric(result["product_id"], errors="coerce")
        result["price"] = pd.to_numeric(result["price"], errors="coerce")
        if result["product_id"].isna().any() or result["price"].isna().any() or not np.isfinite(result["price"].to_numpy(dtype=float)).all():
            raise ValueError("products.csv có product_id hoặc price không hợp lệ.")
        ids = result["product_id"].to_numpy(dtype=float)
        if not np.equal(ids, np.floor(ids)).all():
            raise ValueError("products.csv: product_id phải là số nguyên.")
        result["product_id"] = result["product_id"].astype("int64")
        for column in ["product_name", "category", "segment"]:
            result[column] = result[column].astype("string").str.strip()
            if result[column].isna().any() or result[column].eq("").any():
                raise ValueError(f"products.csv có {column} bị trống.")
        if result["product_id"].duplicated().any():
            raise ValueError("products.csv có product_id bị trùng trong file vừa tải lên.")

    elif dataset_name == "inventory.csv":
        result["snapshot_date"] = pd.to_datetime(result["snapshot_date"], errors="coerce")
        if result["snapshot_date"].isna().any():
            raise ValueError("inventory.csv có snapshot_date không hợp lệ.")
        result["snapshot_date"] = result["snapshot_date"].dt.normalize()
        result["product_id"] = pd.to_numeric(result["product_id"], errors="coerce")
        if result["product_id"].isna().any():
            raise ValueError("inventory.csv có product_id không hợp lệ.")
        ids = result["product_id"].to_numpy(dtype=float)
        if not np.equal(ids, np.floor(ids)).all():
            raise ValueError("inventory.csv: product_id phải là số nguyên.")
        result["product_id"] = result["product_id"].astype("int64")
        numeric_columns = ["stock_on_hand", "units_sold", "stockout_days", "fill_rate", "stockout_flag", "overstock_flag"]
        for column in numeric_columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
            if result[column].isna().any() or not np.isfinite(result[column].to_numpy(dtype=float)).all():
                raise ValueError(f"inventory.csv có {column} không hợp lệ.")
        if result[["stock_on_hand", "units_sold", "stockout_days"]].lt(0).any().any():
            raise ValueError("inventory.csv: tồn kho, số bán và số ngày hết hàng không được âm.")
        if not result["fill_rate"].between(0, 1).all():
            raise ValueError("inventory.csv: fill_rate phải nằm trong khoảng 0 đến 1.")
        if result.duplicated(["snapshot_date", "product_id"]).any():
            raise ValueError("inventory.csv có cặp snapshot_date/product_id bị trùng trong file tải lên.")

    return result


def _validate_sales_continuity(frame: pd.DataFrame) -> None:
    dates = pd.DatetimeIndex(frame["Date"].sort_values())
    expected = pd.date_range(dates.min(), dates.max(), freq="D")
    if not dates.equals(expected):
        missing_count = len(expected.difference(dates))
        raise ValueError(
            f"Dữ liệu sales sau khi ghép còn thiếu {missing_count:,} ngày. "
            "Vì mô hình dự báo cần chuỗi ngày liên tục, vui lòng bổ sung đủ ngày còn thiếu trước khi nhập."
        )


def merge_dataset(dataset_name: str, old_frame: pd.DataFrame | None, new_frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Gộp file mới; mode là 'upsert' hoặc 'replace'."""
    incoming = validate_dataset(dataset_name, new_frame)
    if mode == "replace" or old_frame is None:
        merged = incoming.copy()
    elif mode == "upsert":
        if dataset_name == "order_items.csv":
            # Schema hiện tại không có order_item_id duy nhất; giữ nguyên từng dòng hàng.
            merged = pd.concat([old_frame, incoming], ignore_index=True, sort=False)
        else:
            keys = DATASETS[dataset_name]["keys"]
            existing = old_frame.copy()
            for key in keys:
                if key == "Date":
                    existing[key] = pd.to_datetime(existing[key], errors="coerce").dt.normalize()
                elif key == "snapshot_date":
                    existing[key] = pd.to_datetime(existing[key], errors="coerce").dt.normalize()
            merged = pd.concat([existing, incoming], ignore_index=True, sort=False)
            merged = merged.drop_duplicates(subset=keys, keep="last")
    else:
        raise ValueError("Chế độ nhập dữ liệu không hợp lệ.")

    merged = validate_dataset(dataset_name, merged)
    if dataset_name == "sales.csv":
        _validate_sales_continuity(merged)
    return merged


def _read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    from io import BytesIO

    payload = uploaded_file.getvalue()
    try:
        return pd.read_csv(BytesIO(payload), encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            return pd.read_csv(BytesIO(payload), encoding="cp1258")
        except Exception as exc:  # pragma: no cover - encoding fallback
            raise ValueError(f"Không đọc được file CSV {uploaded_file.name}; hãy lưu file với mã hóa UTF-8.") from exc


def _atomic_write_csv(frame: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".tmp", dir=target_path.parent)
    os.close(handle)
    try:
        frame.to_csv(temp_name, index=False, encoding="utf-8-sig")
        os.replace(temp_name, target_path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def _rebuild_forecast_assets() -> dict[str, Any]:
    """Tạo lại feature/split và fit deployment SVR khi sales.csv thay đổi."""
    from ml_revenue_forecast.preprocessing import (
        build_features,
        chronological_split,
        load_and_validate_sales,
        save_outputs,
    )
    from ml_revenue_forecast.train_deployment_model import train_deployment_model

    raw = load_and_validate_sales(DATASETS["sales.csv"]["path"])
    features, feature_columns = build_features(raw)
    train, validation, test = chronological_split(features)
    save_outputs(features, feature_columns, train, validation, test, DATASETS["sales.csv"]["path"])
    return train_deployment_model()


def _copy_if_exists(source: Path, destination: Path) -> bool:
    if not source.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        shutil.copy2(source, destination)
    return True


def import_uploaded_datasets(uploaded_files: list[Any], mode: str = "upsert") -> dict[str, Any]:
    """Validate, merge, backup and persist one or more uploaded CSVs.

    If sales.csv is included, features and the deployment model are rebuilt
    automatically. A failed refresh triggers rollback of raw and model assets.
    """
    if not uploaded_files:
        raise ValueError("Vui lòng chọn ít nhất một file CSV.")

    selected: dict[str, Any] = {}
    unknown: list[str] = []
    for uploaded in uploaded_files:
        dataset_name = identify_dataset(uploaded.name)
        if dataset_name is None:
            unknown.append(uploaded.name)
            continue
        if dataset_name in selected:
            raise ValueError(f"Bạn đã chọn nhiều hơn một file cho {dataset_name}. Chỉ chọn một file mỗi loại.")
        selected[dataset_name] = uploaded

    if unknown:
        raise ValueError(
            "Không nhận diện được tên file: " + ", ".join(unknown)
            + ". Hãy đặt tên file bắt đầu bằng sales, orders, order_items, products hoặc inventory."
        )
    if not selected:
        raise ValueError("Không nhận diện được file dữ liệu nào được chọn.")

    staged: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, Any]] = []
    for dataset_name, uploaded in selected.items():
        new_frame = validate_dataset(dataset_name, _read_uploaded_csv(uploaded))
        target_path: Path = DATASETS[dataset_name]["path"]
        old_frame = pd.read_csv(target_path, encoding="utf-8-sig") if target_path.is_file() else None
        merged = merge_dataset(dataset_name, old_frame, new_frame, mode)
        staged[dataset_name] = merged
        summaries.append({
            "file": dataset_name,
            "uploaded_rows": int(len(new_frame)),
            "final_rows": int(len(merged)),
        })

    # Kiểm tra tham chiếu giữa các bảng sau khi ghép để tránh dữ liệu mồ côi.
    def get_combined(dataset_name: str) -> pd.DataFrame:
        path = DATASETS[dataset_name]["path"]
        return staged[dataset_name] if dataset_name in staged else pd.read_csv(path, encoding="utf-8-sig")

    if "orders.csv" in staged or "order_items.csv" in staged:
        orders = get_combined("orders.csv")
        items = get_combined("order_items.csv")
        order_ids = set(pd.to_numeric(orders["order_id"], errors="coerce").dropna().astype("int64"))
        item_order_ids = set(pd.to_numeric(items["order_id"], errors="coerce").dropna().astype("int64"))
        orphan_orders = item_order_ids - order_ids
        if orphan_orders:
            raise ValueError(
                f"order_items.csv có {len(orphan_orders):,} order_id không tồn tại trong orders.csv. "
                "Hãy nhập đồng thời file orders.csv tương ứng."
            )

    if "products.csv" in staged or "order_items.csv" in staged or "inventory.csv" in staged:
        products = get_combined("products.csv")
        product_ids = set(pd.to_numeric(products["product_id"], errors="coerce").dropna().astype("int64"))
        items = get_combined("order_items.csv")
        item_ids = set(pd.to_numeric(items["product_id"], errors="coerce").dropna().astype("int64"))
        inventory = get_combined("inventory.csv")
        inventory_ids = set(pd.to_numeric(inventory["product_id"], errors="coerce").dropna().astype("int64"))
        missing_products = (item_ids | inventory_ids) - product_ids
        if missing_products:
            raise ValueError(
                f"Có {len(missing_products):,} product_id trong giao dịch/tồn kho chưa có trong products.csv. "
                "Hãy nhập bổ sung products.csv cùng đợt."
            )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = BACKUP_ROOT / stamp
    raw_backup_dir = backup_dir / "raw"
    for dataset_name in staged:
        source = DATASETS[dataset_name]["path"]
        relative = source.relative_to(RAW_DIR)
        if source.exists():
            _copy_if_exists(source, raw_backup_dir / relative)

    sales_changed = "sales.csv" in staged
    processed_backup = backup_dir / "processed" if sales_changed else None
    artifact_backup = backup_dir / "artifacts" if sales_changed else None
    if sales_changed:
        _copy_if_exists(PROCESSED_DIR, processed_backup)
        _copy_if_exists(ARTIFACT_DIR / "svr_deployment.joblib", artifact_backup / "svr_deployment.joblib")
        _copy_if_exists(ARTIFACT_DIR / "svr_deployment_metadata.json", artifact_backup / "svr_deployment_metadata.json")

    written_paths: list[Path] = []
    try:
        for dataset_name, frame in staged.items():
            target_path = DATASETS[dataset_name]["path"]
            _atomic_write_csv(frame, target_path)
            written_paths.append(target_path)

        model_info = None
        if sales_changed:
            model_info = _rebuild_forecast_assets()

        log = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": mode,
            "files": summaries,
            "sales_model_rebuilt": bool(sales_changed),
            "model_training_rows": (model_info or {}).get("training_rows"),
            "model_training_end": (model_info or {}).get("training_end"),
            "backup_directory": str(backup_dir),
        }
        IMPORT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        IMPORT_LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"log": log, "backup_dir": backup_dir}

    except Exception:
        # Roll back source files.
        for target_path in written_paths:
            relative = target_path.relative_to(RAW_DIR)
            saved = raw_backup_dir / relative
            if saved.exists():
                shutil.copy2(saved, target_path)
            elif target_path.exists():
                target_path.unlink()

        # Restore derived features and deployment model if sales refresh failed.
        if sales_changed:
            if PROCESSED_DIR.exists():
                shutil.rmtree(PROCESSED_DIR)
            if processed_backup and processed_backup.exists():
                shutil.copytree(processed_backup, PROCESSED_DIR)
            for filename in ["svr_deployment.joblib", "svr_deployment_metadata.json"]:
                current = ARTIFACT_DIR / filename
                saved = artifact_backup / filename if artifact_backup else None
                if current.exists():
                    current.unlink()
                if saved and saved.exists():
                    shutil.copy2(saved, current)
        raise


def read_import_log() -> dict[str, Any] | None:
    if not IMPORT_LOG_PATH.is_file():
        return None
    try:
        return json.loads(IMPORT_LOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
