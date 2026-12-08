"""Ứng dụng Retail Intelligence độc lập cho đồ án Business Intelligence.

Chạy từ thư mục gốc AI_SemanticSearch:
    .venv\\Scripts\\python.exe -m streamlit run retail_bi_app.py

Ứng dụng BI độc lập; không yêu cầu SQL Server hoặc hệ thống bán hàng bên ngoài.
"""
from __future__ import annotations

import streamlit as st

from ml_revenue_forecast.bi_overview import render_data_page, render_overview_page
from ml_revenue_forecast.bi_forecast_page import render_bi_forecast_page
from ml_revenue_forecast.bi_market_basket_page import render_market_basket_page
from ml_revenue_forecast.bi_product_analytics_page import render_product_analytics_page
from ml_revenue_forecast.bi_data_update_page import render_data_update_page


st.set_page_config(
    page_title="Retail Intelligence | DATATHON 2026",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
:root {
  --ri-navy: #10243e;
  --ri-blue: #2563eb;
  --ri-muted: #64748b;
  --ri-border: #e5eaf2;
}
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--ri-border); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
.ri-brand {
  background: linear-gradient(125deg, #10243e 0%, #173f70 58%, #2563eb 100%);
  color: white; border-radius: 18px; padding: 22px 24px; margin-bottom: 22px;
  box-shadow: 0 10px 26px rgba(15, 35, 65, .13);
}
.ri-brand .eyebrow { color: #bfdbfe; font-size: 11px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
.ri-brand h1 { color: white; font-size: 28px; margin: 7px 0 4px 0; font-weight: 800; }
.ri-brand p { color: #dbeafe; margin: 0; font-size: 14px; }
.ri-section { color: #64748b; font-size: 11px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; margin: 4px 0 10px 0; }
div[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e5eaf2; border-radius: 14px; padding: 14px 16px; box-shadow: 0 3px 12px rgba(15, 35, 65, .035); }
[data-testid="stMetricLabel"] { color: #64748b; }
[data-testid="stMetricValue"] { color: #10243e; font-size: clamp(1.15rem, 1.55vw, 1.65rem); line-height: 1.25; white-space: normal; overflow-wrap: anywhere; }
[data-testid="stMetricValue"] > div { white-space: normal; overflow-wrap: anywhere; }
[data-testid="stPlotlyChart"] { border: 1px solid #edf1f6; border-radius: 14px; padding: 5px; background: #fff; }
div[data-testid="stDataFrame"] { border: 1px solid #e5eaf2; border-radius: 12px; overflow: hidden; }
.ri-footer { color: #64748b; font-size: 12px; border-top: 1px solid #e5eaf2; padding-top: 14px; margin-top: 28px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:11px;margin:4px 0 22px 2px;">
          <div style="width:40px;height:40px;border-radius:12px;background:#1d4ed8;color:white;display:flex;align-items:center;justify-content:center;font-size:21px;font-weight:800;">R</div>
          <div>
            <div style="font-size:15px;font-weight:800;color:#10243e;">RETAIL INTELLIGENCE</div>
            <div style="font-size:11px;color:#64748b;">BUSINESS ANALYTICS PLATFORM</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="ri-section">Không gian phân tích</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Điều hướng",
        options=[
            "Tổng quan BI",
            "Dự báo doanh thu",
            "Đánh giá mô hình",
            "Gợi ý mua kèm",
            "Phân tích sản phẩm",
            "Dữ liệu & phạm vi",
            "Cập nhật dữ liệu",
        ],
        format_func=lambda item: {
            "Tổng quan BI": "▦  Tổng quan BI",
            "Dự báo doanh thu": "↗  Dự báo doanh thu",
            "Đánh giá mô hình": "◫  Đánh giá mô hình",
            "Gợi ý mua kèm": "✧  Gợi ý mua kèm",
            "Phân tích sản phẩm": "▥  Phân tích sản phẩm",
            "Dữ liệu & phạm vi": "▤  Dữ liệu & phạm vi",
            "Cập nhật dữ liệu": "⇧  Cập nhật dữ liệu",
        }[item],
        label_visibility="collapsed",
        key="retail_bi_navigation",
    )
    st.divider()
    st.caption("Dữ liệu mô phỏng DATATHON 2026")
    st.caption("Lĩnh vực: Thương mại điện tử thời trang")
    st.caption("Đơn vị doanh thu: VND")

st.markdown(
    """
    <div class="ri-brand">
      <div class="eyebrow">Business Intelligence · Machine Learning</div>
      <h1>Retail Intelligence Platform</h1>
      <p>Phân tích sản phẩm, hành vi mua hàng và dự báo doanh thu thương mại điện tử thời trang</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_page == "Tổng quan BI":
    render_overview_page()
elif selected_page == "Dự báo doanh thu":
    render_bi_forecast_page()
elif selected_page == "Gợi ý mua kèm":
    render_market_basket_page()
elif selected_page == "Phân tích sản phẩm":
    render_product_analytics_page()
elif selected_page == "Đánh giá mô hình":
    st.title("Đánh giá và so sánh mô hình")
    st.caption("Kết quả thực nghiệm đã ghi nhận trên DATATHON 2026")

    import pandas as pd
    import plotly.express as px

    holdout = pd.DataFrame([
        {"Mô hình": "Decision Tree", "MAE": 649327.53, "RMSE": 911967.42, "R²": 0.6542, "sMAPE (%)": 23.53},
        {"Mô hình": "SVR", "MAE": 540154.40, "RMSE": 780037.00, "R²": 0.7470, "sMAPE (%)": 20.12},
        {"Mô hình": "ANN", "MAE": 611384.89, "RMSE": 839989.86, "R²": 0.7067, "sMAPE (%)": 24.56},
        {"Mô hình": "Naive lag 1", "MAE": 659611.38, "RMSE": 976481.00, "R²": 0.60358, "sMAPE (%)": 23.862},
    ])
    st.subheader("So sánh trên tập Test")
    st.dataframe(
        holdout.style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R²": "{:.4f}", "sMAPE (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("### Cơ sở lựa chọn mô hình trên Validation")
    validation = pd.DataFrame([
        {"Mô hình": "Decision Tree", "RMSE Validation": 952347.46},
        {"Mô hình": "SVR", "RMSE Validation": 920767.88},
        {"Mô hình": "ANN", "RMSE Validation": 969851.89},
    ])
    fig_validation = px.bar(
        validation, x="Mô hình", y="RMSE Validation", color="Mô hình",
        title="RMSE Validation – tiêu chí lựa chọn mô hình", text_auto=".3s",
    )
    fig_validation.update_layout(showlegend=False, template="plotly_white", height=320, margin=dict(l=12,r=12,t=45,b=12))
    st.plotly_chart(fig_validation, use_container_width=True, config={"displayModeBar": False})

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_rmse = px.bar(
            holdout, x="Mô hình", y="RMSE", color="Mô hình",
            title="RMSE trên tập Test (VND)", text_auto=".3s",
        )
        fig_rmse.update_layout(showlegend=False, template="plotly_white", height=340, margin=dict(l=12,r=12,t=45,b=12))
        st.plotly_chart(fig_rmse, use_container_width=True, config={"displayModeBar": False})
    with chart_col2:
        fig_r2 = px.bar(
            holdout, x="Mô hình", y="R²", color="Mô hình",
            title="R² trên tập Test", text_auto=".3f",
        )
        fig_r2.update_layout(showlegend=False, template="plotly_white", height=340, margin=dict(l=12,r=12,t=45,b=12), yaxis_range=[0, 1])
        st.plotly_chart(fig_r2, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Backtesting dự báo đệ quy")
    recursive = pd.DataFrame([
        {"Horizon": "7 ngày", "Mô hình": "SVR", "MAE": 621556.06, "RMSE": 918370.91},
        {"Horizon": "7 ngày", "Mô hình": "Naive", "MAE": 1009662.90, "RMSE": 1460820.34},
        {"Horizon": "7 ngày", "Mô hình": "Seasonal Naive 7", "MAE": 1179961.60, "RMSE": 1700528.56},
        {"Horizon": "30 ngày", "Mô hình": "SVR", "MAE": 720838.68, "RMSE": 1062619.75},
        {"Horizon": "30 ngày", "Mô hình": "Naive", "MAE": 1522812.68, "RMSE": 2082766.43},
        {"Horizon": "30 ngày", "Mô hình": "Seasonal Naive 7", "MAE": 1715588.06, "RMSE": 2268959.14},
    ])
    st.dataframe(
        recursive.style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "SVR có RMSE Validation thấp nhất (920.767,88 VND), nên được lựa chọn trước khi đánh giá trên Test. "
        "Tập Test chỉ dùng để đánh giá cuối cùng. Mô hình deployment được huấn luyện trên toàn bộ dữ liệu "
        "hiện có để dự báo; các chỉ số trong bảng là benchmark của thí nghiệm ban đầu. "
        "Khi nhập dữ liệu mới, ứng dụng cập nhật deployment model nhưng không tự tính lại bảng benchmark này."
    )
elif selected_page == "Dữ liệu & phạm vi":
    render_data_page()
elif selected_page == "Cập nhật dữ liệu":
    render_data_update_page()

st.markdown(
    '<div class="ri-footer">Retail Intelligence · DATATHON 2026 · Dữ liệu mô phỏng thương mại điện tử thời trang Việt Nam. Không đại diện doanh thu thực tế của một cửa hàng cụ thể.</div>',
    unsafe_allow_html=True,
)
