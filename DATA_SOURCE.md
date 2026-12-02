# Nguồn dữ liệu và phạm vi sử dụng

Bộ dữ liệu sử dụng là DATATHON 2026 Round 1, mô phỏng thương mại điện tử thời trang tại Việt Nam. Tham khảo nguồn phát hành tại:

- GitHub: https://github.com/NgTHung/DATATHON-2026-r1
- Kaggle: https://www.kaggle.com/competitions/datathon-2026-round-1

Các lớp dữ liệu gồm analytical, master, operational và transaction. Những bảng được ứng dụng BI sử dụng trực tiếp gồm `sales.csv`, `orders.csv`, `order_items.csv`, `products.csv`, `inventory.csv`. Các bảng DATATHON còn lại được giữ trong thư mục raw để bảo toàn bộ dữ liệu đã kiểm tra và hỗ trợ tái lập các bước audit/đối chiếu.

` sales.csv ` là target doanh thu tổng hợp cho forecast. Doanh thu hàng hóa tái dựng từ `order_items.csv` phục vụ phân tích sản phẩm, không thay thế hoặc được xem là đã hòa giải hoàn toàn với Revenue trong `sales.csv`.
