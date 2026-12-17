# Trọng số mô hình (`models/`)

Thư mục này chứa trọng số đã huấn luyện để bạn có thể chạy nhận diện ngay sau khi tải repo về.

- **`best.pt` (5,95 MiB):** Trọng số YOLOv8n đã huấn luyện xong trên bộ dữ liệu HomeFire cho 2 lớp (`0: fire`, `1: smoke`), chọn tại **epoch 72**. Bạn chỉ cần file này để chạy thử trên máy tính mà không cần tải dữ liệu.
  - Mã kiểm tra SHA-256:
    ```text
    736629455959a482400e68fdd93d7149f2a2b65b2dfb432f9c26598108b18a1c
    ```
- **`yolov8n.pt` (chỉ cần khi huấn luyện lại):** Trọng số tiền huấn luyện trên COCO, không đưa vào Git để giữ repo nhẹ. Xem link tải chính thức và mã SHA-256 trong [SOURCE.md](SOURCE.md).
- **`best-416.onnx` và `best-416.engine`:** Được tạo cục bộ khi triển khai xuống Jetson Nano (xem hướng dẫn tại [../README.md](../README.md) và [../docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md)).
