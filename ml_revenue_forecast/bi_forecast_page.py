"""Trang dự báo doanh thu cho ứng dụng Retail Intelligence độc lập.

Trang này dùng lại SVR deployment hiện có nhưng có nội dung/trình bày độc lập,
không nhúng logic điều hướng hoặc phụ thuộc cơ sở dữ liệu bên ngoài.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml_revenue_forecast.predict import forecast_revenue

BASE_DIR = Path(__file__).resolve().parent
SALES_PATH = BASE_DIR / "data" / "raw" / "analytical" / "sales.csv"

EVALUATION = {
    "test": {"MAE": 540154.40, "RMSE": 780037.00, "R2": 0.7470, "sMAPE": 20.12},
    "7d": {"MAE": 621556.06, "RMSE": 918370.91, "R2": 0.6494, "WAPE": 21.2350},
    "30d": {"MAE": 720838.68, "RMSE": 1062619.75, "R2": 0.5306, "WAPE": 24.6269},
}


@st.cache_data(show_spinner=False)
def _cached_forecast(days: int) -> pd.DataFrame:
    return forecast_revenue(days)


@st.cache_data(show_spinner=False)
def _load_history(days: int = 90) -> pd.DataFrame:
    if not SALES_PATH.is_file():
        return pd.DataFrame(columns=["Date", "Revenue"])
    data = pd.read_csv(SALES_PATH, encoding="utf-8-sig")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Revenue"] = pd.to_numeric(data["Revenue"], errors="coerce")
    return data.dropna(subset=["Date", "Revenue"]).sort_values("Date").tail(days)


def _compact_money(value: float) -> str:
    """Định dạng số tiền rút gọn để hiển thị trên KPI."""
    return f"{value / 1_000_000:,.2f} triệu"


def _money(value: float) -> str:
    """Định dạng số tiền đầy đủ theo VND cho các chỉ số đánh giá."""
    return f"{float(value):,.0f} VND"


def render_bi_forecast_page() -> None:
    st.title("Dự báo doanh thu")
    st.caption("SVR · Support Vector Regression với kernel RBF · Dữ liệu DATATHON 2026")
    try:
        current_sales = pd.read_csv(SALES_PATH, usecols=["Date"], encoding="utf-8-sig")
        current_sales["Date"] = pd.to_datetime(current_sales["Date"], errors="coerce")
        history_end = current_sales["Date"].dropna().max()
        next_forecast_date = history_end + pd.Timedelta(days=1)
        date_notice = (
            f"Dữ liệu doanh thu hiện có kết thúc ngày {history_end:%d/%m/%Y}; "
            f"ngày dự báo đầu tiên là {next_forecast_date:%d/%m/%Y}. "
        )
    except Exception:
        date_notice = "Không xác định được ngày cuối của dữ liệu doanh thu. "

    st.warning(
        "Nguồn dữ liệu là bộ dữ liệu mô phỏng thương mại điện tử thời trang tại Việt Nam. "
        + date_notice
        + "Các giá trị là kết quả thực nghiệm theo dữ liệu đang nạp, không phải cam kết doanh thu thực tế."
    )

    horizon_label = st.radio(
        "Khoảng thời gian dự báo", ["7 ngày", "30 ngày"], horizontal=True,
        key="retail_bi_forecast_horizon",
    )
    horizon = 7 if horizon_label == "7 ngày" else 30

    try:
        with st.spinner("Đang tạo dự báo bằng SVR..."):
            forecast = _cached_forecast(horizon).copy()
    except Exception as exc:
        st.error(f"Không thể tạo dự báo: {exc}")
        st.info(
            "Kiểm tra file artifacts/svr_deployment.joblib, metadata của mô hình "
            "và phiên bản scikit-learn tương thích (1.9.1 theo artifact hiện tại)."
        )
        return

    if forecast.empty or not {"Date", "step_ahead", "predicted_Revenue"}.issubset(forecast.columns):
        st.error("Kết quả dự báo rỗng hoặc thiếu các cột cần thiết.")
        return

    forecast["Date"] = pd.to_datetime(forecast["Date"], errors="coerce")
    forecast["predicted_Revenue"] = pd.to_numeric(forecast["predicted_Revenue"], errors="coerce")
    forecast = forecast.dropna(subset=["Date", "predicted_Revenue"])
    if len(forecast) != horizon:
        st.error(f"Kết quả dự báo có {len(forecast)} dòng, không đúng {horizon} ngày yêu cầu.")
        return

    total = float(forecast["predicted_Revenue"].sum())
    average = float(forecast["predicted_Revenue"].mean())
    high = float(forecast["predicted_Revenue"].max())
    low = float(forecast["predicted_Revenue"].min())

    st.markdown("### Chỉ số dự báo")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng dự báo (triệu VND)", _compact_money(total))
    k2.metric("Trung bình/ngày (triệu VND)", _compact_money(average))
    k3.metric("Dự báo cao nhất (triệu VND)", _compact_money(high))
    k4.metric("Dự báo thấp nhất (triệu VND)", _compact_money(low))
    st.caption(
        f"Giá trị đầy đủ: Tổng {total:,.0f} VND · Trung bình {average:,.0f} VND/ngày · "
        f"Cao nhất {high:,.0f} VND/ngày · Thấp nhất {low:,.0f} VND/ngày."
    )
    st.caption(
        f"Thời gian: {forecast['Date'].min():%d/%m/%Y} – "
        f"{forecast['Date'].max():%d/%m/%Y} · {horizon} ngày"
    )

    st.markdown("### Doanh thu lịch sử và phần dự báo")
    history = _load_history(90)
    fig = go.Figure()
    if not history.empty:
        fig.add_trace(go.Scatter(
            x=history["Date"], y=history["Revenue"], mode="lines",
            name="Doanh thu lịch sử", line=dict(color="#93c5fd", width=1.8),
        ))
    fig.add_trace(go.Scatter(
        x=forecast["Date"], y=forecast["predicted_Revenue"], mode="lines+markers",
        name="Doanh thu dự báo SVR", line=dict(color="#1d4ed8", width=3),
        marker=dict(size=6),
    ))
    fig.update_layout(
        template="plotly_white", height=420, hovermode="x unified",
        margin=dict(l=12, r=12, t=88, b=18),
        yaxis_title="Doanh thu (VND)", xaxis_title="Ngày",
        legend=dict(orientation="h", y=1.10, yanchor="bottom", x=0, font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#edf2f7", tickformat=",.0f")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### Chi tiết dự báo")
    display = forecast[["Date", "step_ahead", "predicted_Revenue"]].copy()
    display["Date"] = display["Date"].dt.strftime("%d/%m/%Y")
    display["predicted_Revenue"] = display["predicted_Revenue"].round().astype("int64")
    st.dataframe(
        display.rename(columns={
            "Date": "Ngày", "step_ahead": "Bước dự báo",
            "predicted_Revenue": "Doanh thu dự báo (VND)",
        }), use_container_width=True, hide_index=True,
    )
    st.download_button(
        "Tải kết quả dự báo CSV",
        data=forecast.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"retail_svr_forecast_{horizon}days.csv",
        mime="text/csv",
    )

    st.markdown("### Đánh giá SVR trên dữ liệu lịch sử")
    st.caption("Các chỉ số dưới đây được tính trong thực nghiệm holdout/backtesting đã hoàn thành.")
    tabs = st.tabs(["Test từng ngày", "Backtest 7 ngày", "Backtest 30 ngày"])
    for tab, values in zip(tabs, [EVALUATION["test"], EVALUATION["7d"], EVALUATION["30d"]]):
        with tab:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", _money(values["MAE"]))
            m2.metric("RMSE", _money(values["RMSE"]))
            m3.metric("R²", f"{values['R2']:.4f}")
            pct_key = "sMAPE" if "sMAPE" in values else "WAPE"
            m4.metric(pct_key, f"{values[pct_key]:.2f}%")

    st.info(
        "SVR deployment được huấn luyện trên toàn bộ dữ liệu đã tiền xử lý hiện có. "
        "Các chỉ số Test và backtesting ở trên là kết quả thực nghiệm ban đầu; "
        "nếu người quản lý nhập dữ liệu mới, mô hình deployment được huấn luyện lại nhưng "
        "các chỉ số đánh giá lịch sử không tự động tính lại."
    )
    if (forecast["predicted_Revenue"] < 0).any():
        st.warning("Có giá trị dự báo âm. Hệ thống giữ nguyên đầu ra mô hình và không tự ý cắt về 0.")
