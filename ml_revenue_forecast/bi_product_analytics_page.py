"""Trang Product Analytics cho Retail Intelligence / DATATHON 2026."""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from ml_revenue_forecast.product_analytics import (
    load_product_analytics_data,
    summarize_categories,
    summarize_products,
)


@st.cache_data(show_spinner="Đang tổng hợp dữ liệu sản phẩm DATATHON...")
def _cached_product_data():
    return load_product_analytics_data()


def _compact_vnd(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f} tỷ VND"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f} triệu VND"
    return f"{value:,.0f} VND"


def _style_figure(fig, height: int = 360):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=14, r=20, t=70, b=24),
        font=dict(family="Arial, sans-serif", color="#334155"),
        title=dict(x=0.02, xanchor="left", font=dict(size=17)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def render_product_analytics_page() -> None:
    st.title("Phân tích sản phẩm")
    st.caption("Product Analytics · Hiệu quả bán hàng và ảnh chụp tồn kho · DATATHON 2026")
    st.info(
        "Doanh số sản phẩm được tổng hợp từ order_items thuộc đơn hàng delivered. "
        "Giá trị hàng hóa sau giảm giá = quantity × unit_price − discount_amount. "
        "Chỉ số này không phải target Revenue trong sales.csv và không được xem là số liệu đã hòa giải với sales.csv."
    )

    try:
        with st.spinner("Đang đọc đơn hàng, chi tiết sản phẩm, danh mục và tồn kho..."):
            sales_detail, latest_inventory, meta = _cached_product_data()
    except Exception as exc:
        st.error(f"Không thể tải dữ liệu Product Analytics: {exc}")
        st.caption(
            "Cần có orders.csv, order_items.csv, products.csv và inventory.csv trong thư mục data/raw tương ứng."
        )
        return

    if sales_detail.empty:
        st.warning("Không có dòng sản phẩm thuộc đơn delivered để phân tích.")
        return

    min_date = sales_detail["order_date"].min().date()
    max_date = sales_detail["order_date"].max().date()
    default_range = (min_date, max_date)
    chosen_range = st.date_input(
        "Khoảng thời gian đơn hàng",
        value=default_range,
        min_value=min_date,
        max_value=max_date,
        key="product_analytics_date_range",
        format="DD/MM/YYYY",
    )
    if isinstance(chosen_range, (tuple, list)) and len(chosen_range) == 2:
        start_date, end_date = chosen_range
    elif isinstance(chosen_range, date):
        start_date = end_date = chosen_range
    else:
        st.warning("Vui lòng chọn đủ ngày bắt đầu và ngày kết thúc.")
        return
    if start_date > end_date:
        st.warning("Ngày bắt đầu không được sau ngày kết thúc.")
        return

    filtered = sales_detail.loc[
        sales_detail["order_date"].dt.date.between(start_date, end_date)
    ].copy()
    category_options = ["Tất cả danh mục", *sorted(filtered["category"].dropna().astype(str).unique())]
    selected_category = st.selectbox(
        "Danh mục sản phẩm",
        options=category_options,
        key="product_analytics_category",
    )
    if selected_category != "Tất cả danh mục":
        filtered = filtered.loc[filtered["category"].astype(str).eq(selected_category)].copy()

    if filtered.empty:
        st.warning("Không có giao dịch delivered trong bộ lọc hiện tại.")
        return

    product_summary = summarize_products(filtered)
    category_summary = summarize_categories(filtered)
    net_value = float(filtered["net_item_value"].sum())
    quantity_sold = int(filtered["quantity"].sum())
    order_count = int(filtered["order_id"].nunique())
    product_count = int(filtered["product_id"].nunique())
    discount_value = float(filtered["discount_amount"].sum())

    st.subheader("Chỉ số hiệu quả sản phẩm")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Giá trị hàng hóa sau giảm giá", _compact_vnd(net_value))
    k2.metric("Số lượng sản phẩm bán", f"{quantity_sold:,}")
    k3.metric("Đơn delivered có sản phẩm", f"{order_count:,}")
    k4.metric("Sản phẩm có phát sinh bán", f"{product_count:,}")
    st.caption(
        f"Giá trị hàng hóa sau giảm giá: {net_value:,.0f} VND · "
        f"Giảm giá trên các dòng hàng: {discount_value:,.0f} VND · "
        f"Thời gian: {start_date:%d/%m/%Y} – {end_date:%d/%m/%Y}."
    )

    st.markdown("### Hiệu quả theo danh mục")
    if category_summary.empty:
        st.info("Không có dữ liệu danh mục phù hợp.")
    else:
        left, right = st.columns(2)
        with left:
            fig_category_value = px.bar(
                category_summary.sort_values("net_item_value", ascending=True),
                x="net_item_value", y="category", orientation="h",
                title="Giá trị hàng hóa sau giảm giá theo danh mục",
                labels={"net_item_value": "Giá trị hàng hóa (VND)", "category": "Danh mục"},
                text=category_summary.sort_values("net_item_value", ascending=True)["net_item_value"].map(
                    lambda value: _compact_vnd(value)
                ),
            )
            fig_category_value.update_traces(marker_color="#2563eb", textposition="outside", cliponaxis=False)
            _style_figure(fig_category_value, max(320, 72 * len(category_summary)))
            st.plotly_chart(fig_category_value, use_container_width=True, config={"displayModeBar": False})
        with right:
            fig_category_qty = px.bar(
                category_summary.sort_values("quantity_sold", ascending=True),
                x="quantity_sold", y="category", orientation="h",
                title="Số lượng sản phẩm bán theo danh mục",
                labels={"quantity_sold": "Số lượng bán", "category": "Danh mục"},
                text="quantity_sold",
            )
            fig_category_qty.update_traces(marker_color="#0f766e", textposition="outside", cliponaxis=False)
            _style_figure(fig_category_qty, max(320, 72 * len(category_summary)))
            st.plotly_chart(fig_category_qty, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### Sản phẩm nổi bật")
    sort_metric = st.radio(
        "Xếp hạng theo",
        options=["Giá trị hàng hóa sau giảm giá", "Số lượng bán", "Số đơn có sản phẩm"],
        horizontal=True,
        key="product_analytics_rank_metric",
    )
    sort_column = {
        "Giá trị hàng hóa sau giảm giá": "net_item_value",
        "Số lượng bán": "quantity_sold",
        "Số đơn có sản phẩm": "order_count",
    }[sort_metric]
    top_n = st.select_slider(
        "Số sản phẩm hiển thị",
        options=[5, 10, 15, 20],
        value=10,
        key="product_analytics_top_n",
    )
    top_products = product_summary.sort_values(sort_column, ascending=False).head(int(top_n)).copy()
    chart_column = "Giá trị hàng hóa (VND)" if sort_column == "net_item_value" else sort_column
    chart_data = top_products.sort_values(sort_column, ascending=True)
    chart_data["product_label"] = chart_data["product_name"].astype(str) + " · ID " + chart_data["product_id"].astype(str)
    fig_products = px.bar(
        chart_data,
        x=sort_column,
        y="product_label",
        orientation="h",
        title=f"Top {len(top_products)} sản phẩm theo {sort_metric.lower()}",
        labels={sort_column: chart_column, "product_label": "Sản phẩm"},
        text=sort_column if sort_column != "net_item_value" else None,
    )
    fig_products.update_traces(marker_color="#3b82f6", textposition="outside", cliponaxis=False)
    _style_figure(fig_products, max(390, 43 * len(top_products)))
    st.plotly_chart(fig_products, use_container_width=True, config={"displayModeBar": False})

    display_products = product_summary.sort_values(sort_column, ascending=False).copy()
    display_products = display_products.rename(columns={
        "product_id": "Mã sản phẩm",
        "product_name": "Tên sản phẩm",
        "category": "Danh mục",
        "segment": "Phân khúc",
        "quantity_sold": "Số lượng bán",
        "order_count": "Số đơn",
        "gross_item_value": "Giá trị trước giảm giá (VND)",
        "discount_amount": "Giảm giá (VND)",
        "net_item_value": "Giá trị sau giảm giá (VND)",
        "average_unit_price": "Đơn giá bình quân (VND)",
    })
    st.dataframe(
        display_products[[
            "Mã sản phẩm", "Tên sản phẩm", "Danh mục", "Phân khúc", "Số lượng bán", "Số đơn",
            "Giá trị trước giảm giá (VND)", "Giảm giá (VND)", "Giá trị sau giảm giá (VND)",
            "Đơn giá bình quân (VND)",
        ]].style.format({
            "Giá trị trước giảm giá (VND)": "{:,.0f}",
            "Giảm giá (VND)": "{:,.0f}",
            "Giá trị sau giảm giá (VND)": "{:,.0f}",
            "Đơn giá bình quân (VND)": "{:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Tải báo cáo hiệu quả sản phẩm CSV",
        data=display_products.to_csv(index=False).encode("utf-8-sig"),
        file_name="datathon_product_analytics.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Phân tích tồn kho – ảnh chụp cuối kỳ mới nhất")
    st.caption(
        f"Snapshot mới nhất: {meta['inventory_snapshot_date']:%d/%m/%Y}. "
        f"Chỉ gồm {meta['inventory_product_count']:,} sản phẩm có bản ghi trong snapshot này, "
        "không đại diện toàn bộ danh mục sản phẩm."
    )
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Tồn kho ghi nhận", f"{meta['inventory_stock_on_hand']:,} đơn vị")
    i2.metric("Số lượng bán trong snapshot", f"{meta['inventory_units_sold']:,}")
    i3.metric("Sản phẩm có stockout_flag", f"{meta['inventory_stockout_flag_count']:,}")
    i4.metric("Sản phẩm có overstock_flag", f"{meta['inventory_overstock_flag_count']:,}")
    st.caption(
        f"Fill rate trung bình theo bản ghi sản phẩm: {meta['inventory_mean_fill_rate']:.2%} · "
        f"Tổng stockout_days trên các bản ghi: {meta['inventory_stockout_days']:,}. "
        "Hai cờ stockout và overstock được trình bày độc lập và có thể đồng thời bằng 1."
    )

    inv = latest_inventory.copy()
    inv_category = inv.groupby("category", as_index=False).agg(
        stock_on_hand=("stock_on_hand", "sum"),
        units_sold=("units_sold", "sum"),
        product_count=("product_id", "nunique"),
        stockout_flag_count=("stockout_flag", "sum"),
        overstock_flag_count=("overstock_flag", "sum"),
    ).sort_values("stock_on_hand", ascending=False)
    inv_left, inv_right = st.columns([1.05, 1.3])
    with inv_left:
        fig_stock = px.bar(
            inv_category.sort_values("stock_on_hand", ascending=True),
            x="stock_on_hand", y="category", orientation="h",
            title="Tồn kho ghi nhận theo danh mục",
            labels={"stock_on_hand": "Tồn kho (đơn vị)", "category": "Danh mục"},
            text="stock_on_hand",
        )
        fig_stock.update_traces(marker_color="#0f766e", textposition="outside", cliponaxis=False)
        _style_figure(fig_stock, max(330, 68 * len(inv_category)))
        st.plotly_chart(fig_stock, use_container_width=True, config={"displayModeBar": False})
    with inv_right:
        st.markdown("#### Các sản phẩm có số ngày stockout cao")
        inv_display = inv.sort_values(
            ["stockout_days", "stock_on_hand"], ascending=[False, True]
        ).head(15).copy()
        inv_display = inv_display[[
            "product_id", "product_name", "category", "stock_on_hand", "units_sold",
            "stockout_days", "fill_rate", "stockout_flag", "overstock_flag",
        ]].rename(columns={
            "product_id": "Mã SP", "product_name": "Sản phẩm", "category": "Danh mục",
            "stock_on_hand": "Tồn cuối kỳ", "units_sold": "SL bán trong tháng",
            "stockout_days": "Ngày stockout", "fill_rate": "Fill rate",
            "stockout_flag": "Stockout flag", "overstock_flag": "Overstock flag",
        })
        st.dataframe(
            inv_display.style.format({"Fill rate": "{:.2%}"}),
            use_container_width=True,
            hide_index=True,
        )

    st.warning(
        "Lưu ý dữ liệu: inventory.csv là ảnh chụp tồn kho cuối tháng; snapshot mới nhất có phạm vi sản phẩm riêng. "
        "Các chỉ số tồn kho không được ghép vào phép tính giá trị hàng hóa từ order_items. "
        "Toàn bộ dữ liệu DATATHON là dữ liệu mô phỏng, không phản ánh tồn kho thực tế của một nhà bán lẻ cụ thể."
    )
