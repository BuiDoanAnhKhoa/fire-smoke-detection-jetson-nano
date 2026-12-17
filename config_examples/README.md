# Giải thích các file cấu hình dữ liệu YAML (`config_examples/`)

File `.yaml` là file văn bản cấu hình giúp YOLO biết **thư mục dữ liệu nằm ở đâu** và **tên các lớp cần nhận diện** (`0: fire`, `1: smoke`). Các file trong thư mục này là bản mẫu để tham khảo khi huấn luyện lại.

## 1. Hai cách chia dữ liệu trong dự án

- **`data.yaml` (cách chia thư mục gốc):** Trỏ trực tiếp vào 3 thư mục `train/images`, `val/images`, `test/images` ban đầu của bộ dữ liệu.
- **`data_grouped.yaml` (cách chia đã gom nhóm — dùng cho mô hình cuối cùng):** Thay vì lấy theo thư mục cũ, YOLO đọc danh sách ảnh từ 3 file `splits/train.txt`, `splits/val.txt`, `splits/test.txt`. Các khung hình gần giống nhau đã được gom vào chung một nhóm để tránh tình trạng cùng một cảnh quay vừa nằm ở tập huấn luyện vừa nằm ở tập kiểm tra (3.900 ảnh train / 1.300 val / 1.300 test).

## 2. Khi nào cần dùng file nào?

- **Chỉ chạy nhận diện thử (`predict_fire.py` hoặc `predict_jetson.py`):** **Không cần** dùng bất kỳ file `.yaml` nào ở đây vì `models/best.pt` đã lưu sẵn tên lớp.
- **Huấn luyện lại trên máy có bộ dữ liệu HomeFire:** Chạy `python support/group_homefire.py`, script sẽ tự sinh `HomeFire/data_grouped.yaml` với đường dẫn đúng theo máy của bạn.
- *Lưu ý:* File `results/args.yaml` là file lưu **tham số huấn luyện** (batch size, learning rate, số epoch...), khác với file khai báo dữ liệu ở đây.
