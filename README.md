# RETAIL INTELLIGENCE – Business Intelligence & Machine Learning

Ứng dụng BI độc lập cho bộ dữ liệu mô phỏng DATATHON 2026 – thương mại điện tử thời trang tại Việt Nam.

## 1. Phạm vi

Ứng dụng gồm các phân hệ:

1. **Tổng quan BI:** phân tích chuỗi doanh thu tổng hợp từ `sales.csv`.
2. **Dự báo doanh thu:** dự báo 7 hoặc 30 ngày bằng SVR deployment model.
3. **Đánh giá mô hình:** trình bày kết quả DT, SVR, ANN và baseline đã đánh giá.
4. **Gợi ý mua kèm:** Market Basket Analysis / Association Rules từ `orders.csv`, `order_items.csv`, `products.csv`.
5. **Phân tích sản phẩm:** hiệu quả bán hàng và snapshot tồn kho từ các bảng giao dịch, danh mục và tồn kho.
6. **Dữ liệu & phạm vi:** giải thích nguồn dữ liệu và giới hạn diễn giải.

Đây là ứng dụng phân tích độc lập. Không cần website bán hàng, SQL Server, `pyodbc`, Semantic Search hay RFM.

## 2. Phân biệt các nguồn dữ liệu

- `sales.csv` là nguồn target chính cho bài toán dự báo doanh thu.
- `orders.csv`, `order_items.csv`, `products.csv` được dùng riêng cho Market Basket Analysis và Product Analytics.
- `inventory.csv` dùng để xem snapshot tồn kho; snapshot cuối có ngày 2022-12-31, không phải tồn kho hiện tại.
- Không cộng hoặc ép doanh thu tái dựng từ giao dịch khớp với `Revenue` trong `sales.csv`.
- DATATHON 2026 là dữ liệu mô phỏng, không đại diện doanh thu hay hành vi thực tế của một nhà bán lẻ cụ thể.

Nguồn dataset tham khảo:
- https://github.com/NgTHung/DATATHON-2026-r1
- https://www.kaggle.com/competitions/datathon-2026-round-1

## 3. Yêu cầu môi trường

- Python 3.12 được khuyến nghị, dùng môi trường ảo riêng.
- Model deployment được đóng gói bằng scikit-learn `1.9.1`; cần dùng đúng phiên bản này khi nạp `svr_deployment.joblib`.

### Cài đặt trên Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Chạy ứng dụng

Tại thư mục gốc `RETAIL_INTELLIGENCE_BI`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\retail_bi_app.py --server.port 8502
```

Mở `http://localhost:8502` trên trình duyệt.

## 5. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest ml_revenue_forecast.test_forecast -v
.\.venv\Scripts\python.exe -m unittest ml_revenue_forecast.test_market_basket -v
.\.venv\Scripts\python.exe -m unittest ml_revenue_forecast.test_product_analytics -v
.\.venv\Scripts\python.exe -m unittest ml_revenue_forecast.test_data_update -v
```

Các test dự báo cần scikit-learn đúng phiên bản nêu trên vì phải nạp model artifact.

## 6. Cập nhật dữ liệu qua giao diện

Người quản lý chọn **Cập nhật dữ liệu** ở thanh điều hướng, tải lên một hoặc nhiều file CSV, xem trước và chọn cách nhập:

- **Cập nhật / gộp dữ liệu mới:** cập nhật theo khóa `Date`, `order_id`, `product_id` hoặc `snapshot_date + product_id`. Riêng `order_items.csv` được nối thêm vì schema hiện tại không có mã dòng hàng duy nhất.
- **Thay thế toàn bộ:** thay thế file hiện có bằng file CSV vừa tải lên.

Tên file nên bắt đầu bằng `sales`, `orders`, `order_items`, `products` hoặc `inventory`. Các cột bắt buộc phải giữ nguyên như schema hiện tại. Ứng dụng kiểm tra kiểu dữ liệu, khóa trùng và liên kết đơn hàng/sản phẩm trước khi ghi. Mỗi lần nhập đều tạo bản sao lưu trong `ml_revenue_forecast/data/backups/`.

Khi `sales.csv` thay đổi, ứng dụng tự chạy lại tiền xử lý, tạo các đặc trưng và huấn luyện lại SVR deployment model. Các chỉ số Test/backtesting đã báo cáo trước đó vẫn là benchmark của thí nghiệm ban đầu; không tự động tính lại sau mỗi lần nhập. Sau cập nhật, các cache BI được làm mới.

Lưu ý: file được lưu trên máy/chủ đang chạy Streamlit. Với dữ liệu giao dịch mới, nên nhập đồng bộ `orders.csv`, `order_items.csv` và `products.csv` khi có mã đơn hàng hoặc sản phẩm mới. Không nhập lặp cùng một file `order_items.csv` ở chế độ gộp vì các dòng hàng sẽ được nối thêm.

## 7. Tái lập nghiên cứu (tùy chọn)

Các script được giữ lại để có thể tái lập quy trình:

```powershell
.\.venv\Scripts\python.exe .\ml_revenue_forecast\kiem_tra_datathon.py
.\.venv\Scripts\python.exe .\ml_revenue_forecast\phan_tich_eda_sales.py
.\.venv\Scripts\python.exe .\ml_revenue_forecast\preprocessing.py
.\.venv\Scripts\python.exe .\ml_revenue_forecast\train_models.py
.\.venv\Scripts\python.exe .\ml_revenue_forecast\train_deployment_model.py
.\.venv\Scripts\python.exe .\ml_revenue_forecast\evaluate_recursive_forecast.py
```

Lưu ý: các lệnh huấn luyện có thể ghi lại file trong `processed/`, `artifacts/` và `model_results/`. Không chạy lại nếu mục tiêu chỉ là demo ứng dụng đang dùng artifact đã có.

## 8. Cấu trúc chính

```text
RETAIL_INTELLIGENCE_BI/
├── retail_bi_app.py
├── requirements.txt
├── README.md
├── DATA_SOURCE.md
├── CLEANUP_MANIFEST.md
└── ml_revenue_forecast/
    ├── bi_overview.py
    ├── bi_forecast_page.py
    ├── bi_market_basket_page.py
    ├── bi_product_analytics_page.py
    ├── bi_data_update_page.py
    ├── data_update.py
    ├── predict.py
    ├── market_basket.py
    ├── product_analytics.py
    ├── preprocessing.py
    ├── train_models.py
    ├── train_deployment_model.py
    ├── evaluate_recursive_forecast.py
    ├── data/raw/
    ├── artifacts/
    ├── processed/
    ├── model_results/
    ├── audit/
    ├── eda/
    ├── forecasts/
    └── results/
```

## 9. Lưu ý về model

- `artifacts/best_model.joblib` phục vụ đánh giá/backtesting holdout theo quy trình đã thực hiện.
- `artifacts/svr_deployment.joblib` trong bộ source ban đầu được fit trên toàn bộ 3.805 quan sát đến 31/12/2022. Khi nhập `sales.csv` mới qua giao diện, artifact này được tạo lại theo dữ liệu sau cập nhật.
- Không dùng deployment model để tính lại hoặc công bố chỉ số holdout Test.
- Với bộ dữ liệu gốc, forecast bắt đầu từ 01/01/2023; sau khi nhập dữ liệu mới, ngày bắt đầu forecast được tính từ ngày cuối hiện có. Không mô tả dữ liệu mô phỏng là doanh thu thực tế của một cửa hàng.
