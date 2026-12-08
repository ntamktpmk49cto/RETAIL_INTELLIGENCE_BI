"""Trang nhập/cập nhật dữ liệu dành cho người quản lý không cần chạy script."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from ml_revenue_forecast.data_update import (
    DATASETS,
    import_uploaded_datasets,
    read_import_log,
)


def _dataset_status(dataset_name: str) -> dict[str, str]:
    path: Path = DATASETS[dataset_name]["path"]
    if not path.is_file():
        return {"status": "Chưa có file", "rows": "—", "range": "—"}
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        date_column = "Date" if dataset_name == "sales.csv" else "order_date" if dataset_name == "orders.csv" else "snapshot_date" if dataset_name == "inventory.csv" else None
        date_range = "—"
        if date_column and date_column in frame.columns and not frame.empty:
            dates = pd.to_datetime(frame[date_column], errors="coerce").dropna()
            if not dates.empty:
                date_range = f"{dates.min():%d/%m/%Y} – {dates.max():%d/%m/%Y}"
        return {"status": "Đã có dữ liệu", "rows": f"{len(frame):,}", "range": date_range}
    except Exception as exc:
        return {"status": f"Lỗi đọc file: {exc}", "rows": "—", "range": "—"}


def render_data_update_page() -> None:
    flash = st.session_state.pop("ri_data_update_flash", None)
    st.title("Cập nhật dữ liệu")
    if flash:
        files_text = ", ".join(item["file"] for item in flash["files"])
        st.success(f"Đã cập nhật thành công: {files_text}.")
        st.caption(f"Bản sao lưu: {flash['backup_dir']}")
        if flash.get("sales_model_rebuilt"):
            st.success(
                "Đã cập nhật processed features và SVR deployment model "
                f"({flash['model_training_rows']:,} dòng, đến {flash['model_training_end']})."
            )
    st.caption("Data Management · Nhập CSV trực tiếp trên giao diện, không cần chạy lệnh Python")
    st.info(
        "Người quản lý có thể tải lên các file CSV xuất từ hệ thống bán hàng. "
        "Ứng dụng sẽ kiểm tra cấu trúc, xem trước dữ liệu, lưu bản sao lưu và làm mới các phân hệ BI. "
        "Khi cập nhật sales.csv, hệ thống tự tạo lại đặc trưng và huấn luyện lại mô hình SVR deployment."
    )

    st.subheader("1. Trạng thái dữ liệu hiện tại")
    status_rows = []
    for filename, config in DATASETS.items():
        state = _dataset_status(filename)
        status_rows.append({
            "File dữ liệu": filename,
            "Trạng thái": state["status"],
            "Số dòng": state["rows"],
            "Khoảng thời gian": state["range"],
            "Vai trò": config["description"],
        })
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.subheader("2. Chọn file CSV mới")
    st.markdown(
        "Tải lên một hoặc nhiều file. Tên file cần bắt đầu bằng `sales`, `orders`, "
        "`order_items`, `products` hoặc `inventory` (ví dụ `sales_update.csv`). "
        "File phải giữ đúng tên các cột theo dữ liệu hiện tại."
    )
    uploaded_files = st.file_uploader(
        "Chọn file CSV để nhập",
        type=["csv"],
        accept_multiple_files=True,
        key="ri_data_update_files",
        help="Có thể chọn nhiều file trong cùng một lần nhập. Nên lưu CSV với mã hóa UTF-8.",
    )

    mode_label = st.radio(
        "Cách cập nhật dữ liệu",
        options=[
            "Cập nhật / gộp dữ liệu mới (giữ dữ liệu cũ)",
            "Thay thế toàn bộ file hiện tại",
        ],
        horizontal=True,
        key="ri_data_update_mode",
        help=(
            "Cập nhật: ghép theo khóa Date/order_id/product_id hoặc snapshot_date + product_id. "
            "Riêng order_items.csv được nối thêm vì schema không có mã dòng hàng duy nhất. "
            "Thay thế: ghi đè toàn bộ file hiện tại bằng file vừa tải lên."
        ),
    )
    mode = "upsert" if mode_label.startswith("Cập nhật") else "replace"

    if uploaded_files:
        preview_items = []
        for file in uploaded_files:
            try:
                frame = pd.read_csv(BytesIO(file.getvalue()), encoding="utf-8-sig", nrows=8)
                preview_items.append((file.name, frame))
            except Exception as exc:
                st.error(f"Không xem trước được {file.name}: {exc}")
        for filename, preview in preview_items:
            with st.expander(f"Xem trước: {filename}", expanded=len(preview_items) == 1):
                st.caption(f"Các cột phát hiện: {', '.join(map(str, preview.columns))}")
                st.dataframe(preview, use_container_width=True, hide_index=True)

        if mode == "upsert" and any(file.name.lower().startswith("order_items") for file in uploaded_files):
            st.warning(
                "order_items.csv không có mã dòng hàng duy nhất. Ở chế độ cập nhật, hệ thống sẽ nối thêm các dòng mới. "
                "Không tải lại toàn bộ file cũ lần nữa, nếu không các dòng hàng có thể bị cộng trùng. "
                "Muốn nạp lại toàn bộ bảng này, hãy chọn 'Thay thế toàn bộ file hiện tại'."
            )

    st.markdown("**Quy tắc kiểm tra chính**")
    st.caption(
        "sales.csv: cần Date và Revenue, không trùng ngày và chuỗi ngày sau khi ghép phải liên tục. "
        "Các bảng giao dịch cần đúng cột bắt buộc, khóa hợp lệ và liên kết order_id/product_id tồn tại. "
        "Nếu dữ liệu không đạt kiểm tra, hệ thống từ chối nhập và giữ nguyên dữ liệu hiện tại."
    )

    confirm_col, _ = st.columns([1, 2])
    with confirm_col:
        submit = st.button(
            "Kiểm tra và cập nhật dữ liệu",
            type="primary",
            disabled=not uploaded_files,
            use_container_width=True,
        )

    if submit:
        try:
            with st.spinner("Đang kiểm tra, sao lưu và cập nhật dữ liệu..."):
                result = import_uploaded_datasets(uploaded_files, mode=mode)
            st.cache_data.clear()
            st.session_state["ri_data_update_flash"] = {
                **result["log"],
                "backup_dir": str(result["backup_dir"]),
            }
            st.rerun()
        except Exception as exc:
            st.error(f"Không thể cập nhật dữ liệu: {exc}")
            st.info("Dữ liệu cũ vẫn được giữ nguyên. Hãy kiểm tra thông báo lỗi và file CSV vừa chọn.")

    st.divider()
    st.subheader("3. Lịch sử cập nhật gần nhất")
    log = read_import_log()
    if log:
        st.write(f"**Thời điểm:** {log.get('updated_at', 'Không rõ')}")
        st.write(f"**Chế độ:** {'Gộp dữ liệu' if log.get('mode') == 'upsert' else 'Thay thế toàn bộ'}")
        st.dataframe(pd.DataFrame(log.get("files", [])), use_container_width=True, hide_index=True)
        if log.get("sales_model_rebuilt"):
            st.caption(
                f"SVR deployment gần nhất được huấn luyện với {log.get('model_training_rows'):,} dòng "
                f"đến {log.get('model_training_end')}."
            )
    else:
        st.caption("Chưa có lần cập nhật dữ liệu nào được ghi nhận từ giao diện.")

    with st.expander("Lưu ý vận hành và sao lưu"):
        st.markdown(
            "- File sau khi nhập được lưu trên máy/chủ đang chạy ứng dụng trong thư mục `ml_revenue_forecast/data/raw`.\n"
            "- Mỗi lần cập nhật, ứng dụng tạo bản sao lưu trong `ml_revenue_forecast/data/backups`.\n"
            "- Để dự báo doanh thu, sales.csv cần có đủ dữ liệu theo từng ngày; không bỏ trống ngày.\n"
            "- Khi nhập dữ liệu giao dịch mới, cần cập nhật đồng bộ orders.csv, order_items.csv và products.csv nếu có mã đơn/sản phẩm mới.\n"
            "- Sau khi cập nhật sales.csv, mô hình SVR deployment được huấn luyện lại; các chỉ số đánh giá Test cũ vẫn là kết quả của thí nghiệm ban đầu và không tự động tính lại.\n"
            "- Ứng dụng hiện chưa có phân quyền đăng nhập; chỉ nên mở cho người có quyền trên máy/chủ. Không commit/push dữ liệu khách hàng hoặc dữ liệu kinh doanh nhạy cảm lên repository công khai."
        )
