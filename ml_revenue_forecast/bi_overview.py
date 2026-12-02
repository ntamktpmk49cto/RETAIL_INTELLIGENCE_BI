"""Các trang tổng quan BI cho bộ dữ liệu DATATHON 2026.

Module này chỉ đọc sales.csv cho các chỉ số doanh thu tổng hợp.
Không hợp nhất sales.csv với doanh thu tái dựng từ orders/order_items.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SALES_PATH = BASE_DIR / "data" / "raw" / "analytical" / "sales.csv"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


@st.cache_data(show_spinner=False)
def load_sales() -> pd.DataFrame:
    """Đọc, kiểm tra và chuẩn hóa chuỗi doanh thu tổng hợp theo ngày."""
    if not SALES_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {SALES_PATH}. Hãy giữ nguyên thư mục data/raw/analytical."
        )

    frame = pd.read_csv(SALES_PATH, encoding="utf-8-sig")
    required = {"Date", "Revenue"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"sales.csv thiếu cột bắt buộc: {', '.join(sorted(missing))}")

    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Revenue"] = pd.to_numeric(frame["Revenue"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Revenue"]).copy()
    frame = frame.sort_values("Date").reset_index(drop=True)

    if frame["Date"].duplicated().any():
        raise ValueError("sales.csv có ngày bị trùng; cần kiểm tra dữ liệu trước khi hiển thị.")

    return frame


def _compact_vnd(value: float) -> str:
    """Rút gọn KPI theo triệu VND để không bị cắt trên card hẹp."""
    return f"{value / 1_000_000:,.2f} triệu"


def _apply_chart_theme(fig, height: int = 340):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=86, b=54),
        font=dict(family="Arial, sans-serif", color="#1e293b"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0, font=dict(size=11)),
        title=dict(x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=15)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#edf2f7", zeroline=False, tickformat=",.0f")
    return fig


def render_overview_page() -> None:
    st.title("Tổng quan kinh doanh")
    st.caption(
        "Business Overview · Phân tích chuỗi doanh thu tổng hợp DATATHON 2026"
    )

    try:
        data = load_sales()
    except Exception as exc:  # Hiển thị lỗi thân thiện trong giao diện.
        st.error(f"Không thể tải dữ liệu doanh thu: {exc}")
        st.stop()

    min_date = data["Date"].min().date()
    max_date = data["Date"].max().date()

    with st.container(border=True):
        st.markdown("**Bộ lọc thời gian**")
        selected_range = st.date_input(
            "Chọn khoảng ngày phân tích",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            format="DD/MM/YYYY",
            key="bi_overview_date_range",
            label_visibility="collapsed",
        )

    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    else:
        st.info("Vui lòng chọn đầy đủ ngày bắt đầu và ngày kết thúc.")
        return

    if start_date > end_date:
        st.warning("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
        return

    filtered = data.loc[
        data["Date"].dt.date.between(start_date, end_date)
    ].copy()
    if filtered.empty:
        st.warning("Không có dữ liệu trong khoảng thời gian đã chọn.")
        return

    total_revenue = float(filtered["Revenue"].sum())
    avg_revenue = float(filtered["Revenue"].mean())
    median_revenue = float(filtered["Revenue"].median())
    max_revenue = float(filtered["Revenue"].max())
    max_revenue_date = filtered.loc[filtered["Revenue"].idxmax(), "Date"]

    st.markdown("### Chỉ số doanh thu")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng doanh thu (triệu VND)", _compact_vnd(total_revenue))
    k2.metric("Trung bình/ngày (triệu VND)", _compact_vnd(avg_revenue))
    k3.metric("Trung vị/ngày (triệu VND)", _compact_vnd(median_revenue))
    k4.metric("Doanh thu ngày cao nhất (triệu VND)", _compact_vnd(max_revenue))
    st.caption(
        f"Giá trị đầy đủ: Tổng {total_revenue:,.0f} VND · "
        f"Trung bình {avg_revenue:,.0f} VND/ngày · "
        f"Trung vị {median_revenue:,.0f} VND/ngày · "
        f"Cao nhất {max_revenue:,.0f} VND/ngày."
    )
    st.caption(
        f"Ngày đạt doanh thu cao nhất: {max_revenue_date:%d/%m/%Y} · "
        f"{len(filtered):,} quan sát ngày trong khoảng {start_date:%d/%m/%Y} – {end_date:%d/%m/%Y}."
    )

    st.markdown("### Xu hướng doanh thu")
    # Tính rolling trên toàn bộ lịch sử trước khi áp dụng bộ lọc hiển thị,
    # để 30 ngày đầu của khoảng lọc vẫn dùng đúng 29 ngày trước đó nếu có.
    daily = data[["Date", "Revenue"]].copy()
    daily["Revenue_MA30"] = daily["Revenue"].rolling(30, min_periods=30).mean()
    daily = daily.loc[daily["Date"].dt.date.between(start_date, end_date)]

    left, right = st.columns([1.65, 1])
    with left:
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Date"], y=daily["Revenue"], mode="lines",
                name="Doanh thu/ngày", line=dict(width=1.4, color="#8ab4f8"),
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Date"], y=daily["Revenue_MA30"], mode="lines",
                name="Trung bình trượt 30 ngày", line=dict(width=2.8, color="#1d4ed8"),
            )
        )
        fig_daily.update_layout(title="Doanh thu theo ngày và trung bình trượt 30 ngày")
        _apply_chart_theme(fig_daily, 390)
        st.plotly_chart(fig_daily, use_container_width=True, config=PLOTLY_CONFIG)

    with right:
        month_order = list(range(1, 13))
        monthly = (
            filtered.assign(Month=filtered["Date"].dt.month)
            .groupby("Month", as_index=False)["Revenue"].mean()
            .set_index("Month").reindex(month_order).dropna().reset_index()
        )
        month_names = {
            1: "Tháng 1", 2: "Tháng 2", 3: "Tháng 3", 4: "Tháng 4",
            5: "Tháng 5", 6: "Tháng 6", 7: "Tháng 7", 8: "Tháng 8",
            9: "Tháng 9", 10: "Tháng 10", 11: "Tháng 11", 12: "Tháng 12",
        }
        monthly["Tên tháng"] = monthly["Month"].map(month_names)
        fig_month = px.bar(
            monthly, x="Tên tháng", y="Revenue",
            title="Doanh thu TB theo tháng",
            labels={"Revenue": "Doanh thu trung bình (VND)", "Tên tháng": ""},
        )
        fig_month.update_traces(marker_color="#3b82f6")
        _apply_chart_theme(fig_month, 390)
        fig_month.update_xaxes(tickangle=-35)
        st.plotly_chart(fig_month, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Góc nhìn theo năm và thứ trong tuần")
    c1, c2 = st.columns(2)
    with c1:
        yearly = filtered.assign(Year=filtered["Date"].dt.year).groupby(
            "Year", as_index=False
        )["Revenue"].sum()
        fig_year = px.bar(
            yearly, x="Year", y="Revenue", title="Tổng doanh thu theo năm",
            labels={"Year": "Năm", "Revenue": "Tổng doanh thu (VND)"},
        )
        fig_year.update_traces(marker_color="#2563eb")
        _apply_chart_theme(fig_year, 330)
        st.plotly_chart(fig_year, use_container_width=True, config=PLOTLY_CONFIG)

    with c2:
        weekday_names = {
            0: "Thứ Hai", 1: "Thứ Ba", 2: "Thứ Tư", 3: "Thứ Năm",
            4: "Thứ Sáu", 5: "Thứ Bảy", 6: "Chủ Nhật",
        }
        weekday = filtered.assign(
            Weekday=filtered["Date"].dt.dayofweek
        ).groupby("Weekday", as_index=False)["Revenue"].mean()
        weekday["Tên thứ"] = weekday["Weekday"].map(weekday_names)
        fig_weekday = px.bar(
            weekday, x="Tên thứ", y="Revenue", title="Doanh thu trung bình theo thứ",
            category_orders={"Tên thứ": list(weekday_names.values())},
            labels={"Tên thứ": "", "Revenue": "Doanh thu trung bình (VND)"},
        )
        fig_weekday.update_traces(marker_color="#0f766e")
        _apply_chart_theme(fig_weekday, 330)
        st.plotly_chart(fig_weekday, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("### Dữ liệu doanh thu")
    with st.expander("Xem các quan sát gần nhất trong khoảng đã lọc"):
        recent = filtered.sort_values("Date", ascending=False).head(20).copy()
        recent["Date"] = recent["Date"].dt.strftime("%d/%m/%Y")
        st.dataframe(
            recent.rename(columns={"Date": "Ngày", "Revenue": "Doanh thu (VND)"}),
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "Nguồn dữ liệu của trang này là sales.csv thuộc DATATHON 2026, "
        "bộ dữ liệu mô phỏng thương mại điện tử thời trang tại Việt Nam. "
        "Các thống kê doanh thu trên trang được tính trực tiếp từ bảng tổng hợp này; "
        "không đại diện doanh thu thực tế của một cửa hàng và không được hợp nhất "
        "với doanh thu tái tính từ các bảng giao dịch."
    )


def render_data_page() -> None:
    st.title("Dữ liệu và phạm vi phân tích")
    st.caption("Data Catalog · Nguồn dữ liệu, cấu trúc và giới hạn sử dụng")

    try:
        sales = load_sales()
    except Exception as exc:
        st.error(f"Không thể đọc sales.csv: {exc}")
        return

    a, b, c = st.columns(3)
    a.metric("Số quan sát doanh thu", f"{len(sales):,}")
    b.metric("Ngày bắt đầu", sales["Date"].min().strftime("%d/%m/%Y"))
    c.metric("Ngày kết thúc", sales["Date"].max().strftime("%d/%m/%Y"))

    st.subheader("Nguồn dữ liệu và vai trò")
    source_table = pd.DataFrame([
        {"Nhóm dữ liệu": "Analytical", "Bảng": "sales.csv", "Vai trò trong đồ án": "Nguồn target Revenue chính cho EDA và dự báo"},
        {"Nhóm dữ liệu": "Analytical", "Bảng": "sample_submission.csv", "Vai trò trong đồ án": "Danh sách ngày forecast của cuộc thi; không chứa nhãn doanh thu thực tế"},
        {"Nhóm dữ liệu": "Transaction", "Bảng": "orders.csv, order_items.csv", "Vai trò trong đồ án": "Lọc đơn delivered và tạo giỏ hàng cho Market Basket Analysis"},
        {"Nhóm dữ liệu": "Master", "Bảng": "products.csv", "Vai trò trong đồ án": "Thông tin mô tả sản phẩm phục vụ phân tích sản phẩm và gợi ý mua kèm"},
        {"Nhóm dữ liệu": "Master / Operational", "Bảng": "customers, geography, promotions, inventory, web_traffic, payments, returns, reviews, shipments", "Vai trò trong đồ án": "Nguồn dữ liệu bổ trợ; không phải tất cả đều được dùng làm feature dự báo"},
    ])
    st.dataframe(source_table, use_container_width=True, hide_index=True)

    st.subheader("Phạm vi phân tích giỏ hàng")
    st.markdown(
        "Module Gợi ý mua kèm sử dụng ba bảng `orders.csv`, `order_items.csv` và "
        "`products.csv`. Chỉ các đơn có trạng thái `delivered` được đưa vào giỏ hàng; "
        "mỗi `product_id` được tính một lần trong một `order_id` khi đo đồng xuất hiện. "
        "Các chỉ số Support, Confidence và Lift mô tả mối liên hệ thống kê trong dữ liệu, "
        "không chứng minh quan hệ nhân quả."
    )

    st.subheader("Cấu trúc bảng sales.csv")
    st.dataframe(
        pd.DataFrame([
            {"Cột": "Date", "Kiểu dữ liệu": "Ngày", "Ý nghĩa": "Ngày ghi nhận doanh thu"},
            {"Cột": "Revenue", "Kiểu dữ liệu": "Số thực", "Ý nghĩa": "Doanh thu tổng hợp theo ngày; biến mục tiêu dự báo"},
            {"Cột": "COGS", "Kiểu dữ liệu": "Số thực", "Ý nghĩa": "Giá vốn hàng bán; không sử dụng làm feature do không có sẵn tại thời điểm dự báo"},
        ]), use_container_width=True, hide_index=True
    )

    st.warning(
        "Phân biệt nguồn dữ liệu: DATATHON 2026 mô phỏng thương mại điện tử thời trang; "
        "không phải dữ liệu vận hành của một cửa hàng cụ thể. Đồ án BI này độc lập "
        "với website và cơ sở dữ liệu được phát triển trong học phần trước."
    )
