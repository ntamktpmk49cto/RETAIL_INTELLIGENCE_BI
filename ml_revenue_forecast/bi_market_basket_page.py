"""Giao diện Market Basket Analysis cho Retail Intelligence."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ml_revenue_forecast.market_basket import load_market_basket_data


@st.cache_data(show_spinner="Đang phân tích các giỏ hàng DATATHON...")
def _cached_market_basket():
    return load_market_basket_data()


def _pct(value: float) -> str:
    return f"{value * 100:,.1f}%"


def render_market_basket_page() -> None:
    st.title("Gợi ý sản phẩm mua cùng nhau")
    st.caption("Market Basket Analysis · Association Rules · DATATHON 2026")
    st.info(
        "Phân tích chỉ sử dụng các đơn hàng có trạng thái delivered. "
        "Mỗi mã sản phẩm được tính một lần trong mỗi đơn hàng; số lượng mua của cùng một mã "
        "không làm tăng số lần đồng xuất hiện. Đây là dữ liệu mô phỏng thương mại điện tử thời trang."
    )

    try:
        with st.spinner("Đang đọc dữ liệu giao dịch và tạo luật kết hợp..."):
            rules, pairs, meta = _cached_market_basket()
    except Exception as exc:
        st.error(f"Không thể tạo phân tích giỏ hàng: {exc}")
        st.info(
            "Kiểm tra ba file: data/raw/transaction/orders.csv, "
            "data/raw/transaction/order_items.csv và data/raw/master/products.csv."
        )
        return

    if rules.empty or pairs.empty:
        st.warning("Không tìm thấy cặp sản phẩm cùng xuất hiện trong đơn delivered.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Đơn delivered", f"{meta['delivered_order_count']:,}")
    m2.metric("Đơn có từ 2 SP", f"{meta['multi_product_order_count']:,}")
    m3.metric("Sản phẩm có bán", f"{meta['unique_sold_product_count']:,}")
    m4.metric("Cặp sản phẩm", f"{meta['unique_pair_count']:,}")
    st.caption(
        f"{_pct(meta['multi_product_order_rate'])} đơn delivered có từ hai mã sản phẩm khác nhau trở lên. "
        f"Mỗi luật được tính trên tổng {meta['delivered_order_count']:,} đơn delivered."
    )

    st.markdown("### Tìm sản phẩm để xem gợi ý")
    sold_ids = set(rules["antecedent_id"].unique()) | set(rules["consequent_id"].unique())
    products = (
        rules[["antecedent_id", "antecedent_name", "antecedent_category"]]
        .drop_duplicates()
        .rename(columns={
            "antecedent_id": "product_id",
            "antecedent_name": "product_name",
            "antecedent_category": "category",
        })
    )
    # Chỉ chọn sản phẩm đã xuất hiện trong ít nhất một cặp được ghi nhận.
    products = products.loc[products["product_id"].isin(sold_ids)].sort_values("product_name")
    category_options = ["Tất cả danh mục", *sorted(products["category"].dropna().astype(str).unique())]
    selected_category = st.selectbox("Lọc danh mục", category_options, key="mba_category_filter")
    if selected_category != "Tất cả danh mục":
        products = products.loc[products["category"].astype(str).eq(selected_category)]
    if products.empty:
        st.warning("Không có sản phẩm phù hợp với danh mục đã chọn.")
        return

    product_options = products["product_id"].astype(int).tolist()
    default_id = int(product_options[0])
    if 791 in product_options:
        default_id = 791
    selected_product_id = st.selectbox(
        "Sản phẩm đang xem",
        options=product_options,
        index=product_options.index(default_id),
        format_func=lambda pid: (
            f"{products.loc[products['product_id'].eq(pid), 'product_name'].iloc[0]} "
            f"(ID: {pid})"
        ),
        key="mba_selected_product",
    )

    control_col1, control_col2 = st.columns(2)
    with control_col1:
        min_pair_count = st.select_slider(
            "Số đơn cùng mua tối thiểu",
            options=[5, 10, 20, 30, 50, 100],
            value=10,
            key="mba_min_pair_count",
        )
    with control_col2:
        min_confidence_pct = st.slider(
            "Confidence tối thiểu (%)",
            min_value=0,
            max_value=100,
            value=20,
            step=5,
            key="mba_min_confidence",
        )

    selected_rules = rules.loc[
        rules["antecedent_id"].eq(int(selected_product_id))
        & rules["pair_order_count"].ge(int(min_pair_count))
        & rules["confidence"].ge(min_confidence_pct / 100)
        & rules["lift"].gt(1)
    ].copy()
    selected_rules = selected_rules.sort_values(
        ["confidence", "pair_order_count", "lift"], ascending=[False, False, False]
    ).reset_index(drop=True)

    selected_name = products.loc[
        products["product_id"].eq(selected_product_id), "product_name"
    ].iloc[0]
    ant_order_count = int(
        rules.loc[rules["antecedent_id"].eq(int(selected_product_id)), "antecedent_order_count"].max()
    )

    st.markdown(f"#### Kết quả cho: {selected_name}")
    r1, r2, r3 = st.columns(3)
    r1.metric("Số đơn có sản phẩm này", f"{ant_order_count:,}")
    r2.metric("Luật gợi ý đạt lọc", f"{len(selected_rules):,}")
    r3.metric(
        "Confidence cao nhất",
        _pct(float(selected_rules["confidence"].max())) if not selected_rules.empty else "—",
    )

    if selected_rules.empty:
        st.warning(
            "Không có luật nào đáp ứng đồng thời ngưỡng số đơn, confidence và lift. "
            "Hãy giảm ngưỡng số đơn cùng mua hoặc confidence để mở rộng kết quả."
        )
    else:
        st.markdown("### Sản phẩm được gợi ý")
        st.caption("Ưu tiên confidence, sau đó số đơn đồng xuất hiện; lift được cung cấp để đánh giá mức liên kết.")
        top_recommendations = selected_rules.head(6)
        rec_cols = st.columns(3)
        for index, row in top_recommendations.iterrows():
            with rec_cols[index % 3]:
                with st.container(border=True):
                    st.markdown(f"**{row['consequent_name']}**")
                    st.caption(str(row["consequent_category"]))
                    if pd.notna(row.get("consequent_price")):
                        st.metric("Giá niêm yết tham chiếu", f"{float(row['consequent_price']):,.0f} VND")
                    st.write(f"**{int(row['pair_order_count']):,}** đơn có cả hai sản phẩm")
                    st.write(f"Confidence: **{_pct(float(row['confidence']))}**")
                    st.write(f"Lift: **{float(row['lift']):,.2f}**")

        chart_data = top_recommendations.copy()
        chart_data["Nhãn"] = chart_data["consequent_name"].astype(str).str.slice(0, 28)
        fig = px.bar(
            chart_data.sort_values("confidence"),
            x="confidence", y="Nhãn", orientation="h",
            title="Confidence của các gợi ý hàng đầu",
            labels={"confidence": "Confidence", "Nhãn": "Sản phẩm gợi ý"},
            text=chart_data.sort_values("confidence")["confidence"].map(lambda x: f"{x:.1%}"),
        )
        fig.update_traces(marker_color="#2563eb", textposition="outside", cliponaxis=False)
        fig.update_layout(
            template="plotly_white", height=330,
            margin=dict(l=12, r=75, t=70, b=18),
            xaxis=dict(tickformat=".0%", range=[0, min(1.15, max(0.15, float(chart_data["confidence"].max()) * 1.18))]),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})

        export = selected_rules.copy()
        export["support_pct"] = export["support"] * 100
        export["confidence_pct"] = export["confidence"] * 100
        export = export.rename(columns={
            "antecedent_name": "Sản phẩm A",
            "consequent_name": "Sản phẩm gợi ý B",
            "pair_order_count": "Số đơn cùng xuất hiện",
            "support_pct": "Support (%)",
            "confidence_pct": "Confidence (%)",
            "lift": "Lift",
        })
        st.download_button(
            "Tải danh sách gợi ý CSV",
            data=export.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"market_basket_recommendations_{selected_product_id}.csv",
            mime="text/csv",
        )
        st.markdown("### Bảng luật kết hợp cho sản phẩm đang chọn")
        display = selected_rules[[
            "consequent_name", "consequent_category", "pair_order_count",
            "support", "confidence", "lift",
        ]].rename(columns={
            "consequent_name": "Sản phẩm gợi ý",
            "consequent_category": "Danh mục",
            "pair_order_count": "Số đơn cùng mua",
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
        }).copy()
        display["Support"] = display["Support"].map(lambda x: f"{x:.4%}")
        display["Confidence"] = display["Confidence"].map(lambda x: f"{x:.2%}")
        display["Lift"] = display["Lift"].map(lambda x: f"{x:,.2f}")
        st.dataframe(display, use_container_width=True, hide_index=True)

    st.markdown("### Các cặp sản phẩm xuất hiện cùng nhau nhiều nhất")
    top_pairs = pairs.head(15).copy()
    top_pairs["Cặp sản phẩm"] = (
        top_pairs["product_a_name"].astype(str)
        + "  +  " + top_pairs["product_b_name"].astype(str)
    )
    fig_pairs = px.bar(
        top_pairs.sort_values("pair_order_count"),
        x="pair_order_count", y="Cặp sản phẩm", orientation="h",
        title="Top 15 cặp sản phẩm theo số đơn đồng xuất hiện",
        labels={"pair_order_count": "Số đơn cùng mua", "Cặp sản phẩm": ""},
    )
    fig_pairs.update_traces(marker_color="#0f766e")
    fig_pairs.update_layout(
        template="plotly_white", height=510,
        margin=dict(l=12, r=25, t=65, b=18), showlegend=False,
    )
    st.plotly_chart(fig_pairs, use_container_width=True, config={"displayModeBar": False, "responsive": True})

    with st.expander("Giải thích Support, Confidence và Lift"):
        st.markdown(
            "- **Support:** tỷ lệ đơn delivered có cả A và B trên tổng số đơn delivered.\n"
            "- **Confidence (A → B):** tỷ lệ đơn có B trong số các đơn đã có A.\n"
            "- **Lift:** confidence chia cho tỷ lệ đơn có B. Lift > 1 cho thấy A và B đồng xuất hiện nhiều hơn mức kỳ vọng nếu độc lập trong dữ liệu.\n\n"
            "Các chỉ số mô tả mức độ đồng xuất hiện, không chứng minh quan hệ nhân quả. "
            "Lift có thể lớn khi một sản phẩm có tần suất nền thấp; do đó cần đọc cùng số đơn đồng xuất hiện và confidence."
        )
    st.warning(
        "Dữ liệu DATATHON 2026 là dữ liệu mô phỏng. Gợi ý phản ánh mẫu đồng mua trong bộ dữ liệu, "
        "không phải bằng chứng về hành vi của khách hàng thực tế. Các đơn có trạng thái returned, "
        "cancelled, shipped, paid hoặc created không được dùng trong phân tích này."
    )
