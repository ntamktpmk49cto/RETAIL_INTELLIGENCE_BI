# Biên bản tinh gọn mã nguồn

## Mục tiêu
Tạo bản phân phối độc lập cho môn Business Intelligence, không mang theo ứng dụng PHUKIEN STORE của học phần Cơ sở dữ liệu. Bản ZIP gốc được giữ nguyên; đây là bản sao đã chọn lọc.

## Giữ lại
- `retail_bi_app.py` và 4 trang giao diện BI.
- Core logic: dự báo SVR, Market Basket Analysis, Product Analytics.
- Script EDA, preprocessing, huấn luyện, deployment, backtesting và audit DATATHON.
- Dữ liệu DATATHON gốc trong `ml_revenue_forecast/data/raw/` (14 CSV + schema).
- Artifact mô hình, metadata, processed datasets, kết quả model, audit, EDA và forecast.
- Kết quả Market Basket/Product Analytics được giải nén thành các bảng CSV/tài liệu; không giữ ZIP lồng nhau.
- Kiểm thử riêng cho forecast, Market Basket và Product Analytics.

## Loại khỏi bản BI độc lập
- Website/app cũ: `app.py`, `revenue_forecast.py`, các dashboard RFM.
- Semantic Search/API/embedding: `semantic_search.py`, `api_search.py`, `generate_embeddings.py` và các script đánh giá liên quan.
- RFM/K-Means và các CSV/PNG kết quả RFM.
- Công cụ SQL Server và quản lý sản phẩm của đồ án cũ: `pyodbc` scripts, `prepare_products.py`, `them_san_pham_moi.py`, `test_sql_connection.py`.
- `app.py` cũ và `test_ml_integration.py` cũ vì test này kiểm tra luồng nhúng ML vào ứng dụng PHUKIEN trước đây, không phải entry point Retail Intelligence độc lập.
- `forecast_dashboard.py` và `predict_backup.py` là bản dashboard/logic backup không được entry point hiện tại import.
- File `.pyc`, `__pycache__`, file backup, CSV trùng lặp, các ZIP kết quả lồng nhau.
- Bản sao đầy đủ repository DATATHON chứa notebooks, reports/LaTeX và source EDA khác; phần raw data cần thiết vẫn được giữ tại `ml_revenue_forecast/data/raw/`.

## Chuẩn hóa
- `requirements.txt` bỏ `pyodbc` và `sentence-transformers`; giữ các thư viện phục vụ ứng dụng BI/nghiên cứu.
- Đường dẫn máy cá nhân trong metadata/audit được thay bằng đường dẫn tương đối.
- Cập nhật mô tả package từ PHUKIEN STORE sang Retail Intelligence.

## Lưu ý
Không xóa hoặc sửa file trên máy người dùng. Hãy giải nén bản sạch vào thư mục mới, kiểm thử, rồi mới quyết định dùng làm bản nộp.
