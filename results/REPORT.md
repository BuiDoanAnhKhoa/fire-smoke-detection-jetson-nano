# Báo cáo kết quả huấn luyện và đánh giá YOLOv8n (`results/`)

Tài liệu này tổng hợp kết quả từ phiên huấn luyện hoàn chỉnh trên bộ dữ liệu HomeFire. Các chỉnh sửa gọn mã nguồn về sau không làm thay đổi trọng số `models/best.pt` hay các chỉ số dưới đây.

## 1. Thông tin mô hình đã chọn

- **Mô hình:** YOLOv8n (khởi tạo từ trọng số COCO), nhận diện 2 lớp `0: fire` và `1: smoke`.
- **File trọng số:** [models/best.pt](../models/best.pt) (`5,95 MiB`, `3.011.238` tham số).
- **Checkpoint tốt nhất:** **Epoch 72** (chọn theo `mAP@50–95` trên tập validation); huấn luyện tự dừng tại **epoch 112** (`patience = 40`), tổng thời gian **3 giờ 7 phút 50 giây**.
- **Cấu hình chính:** GPU GTX 1650 SUPER (4 GB VRAM), ảnh `640 × 640`, `batch = 8`, `FP32 (amp = False)`, `AdamW`, `lr0 = 0,001`, `seed = 42`.

## 2. Kết quả định lượng của `best.pt` (%)

| Tập dữ liệu | Lớp đối tượng | Precision | Recall | F1-score | mAP@50 | mAP@50–95 |
|---|---|---:|---:|---:|---:|---:|
| Validation | Lửa (`fire`) | 84,40 | 86,29 | 85,34 | 89,84 | 57,30 |
| Validation | Khói (`smoke`) | 86,11 | 68,75 | 76,46 | 76,75 | 44,54 |
| Validation | **Trung bình 2 lớp** | **85,26** | **77,52** | **80,90** | **83,29** | **50,92** |
| Test | Lửa (`fire`) | 90,66 | 87,87 | 89,24 | 91,31 | 58,06 |
| Test | Khói (`smoke`) | 86,60 | 67,69 | 75,99 | 78,66 | 46,16 |
| Test | **Trung bình 2 lớp** | **88,63** | **77,78** | **82,62** | **84,98** | **52,11** |

![So sánh chỉ số trên tập validation và test](best_model_metrics.png)

![Diễn biến huấn luyện và điểm chọn epoch 72](best_checkpoint_selection.png)

## 3. Phân bố dữ liệu và hạn chế ghi nhận

| Tập dữ liệu | Số ảnh | Hộp lửa (`fire`) | Hộp khói (`smoke`) |
|---|---:|---:|---:|
| Train | 3.900 | 2.910 | 1.964 |
| Validation | 1.300 | 912 | 656 |
| Test | 1.300 | 1.016 | 520 |

- **Điểm mạnh:** Chỉ số trên tập validation và tập test bám sát nhau, cho thấy mô hình không bị quá khớp; lớp lửa đạt `AP@50 = 91,31%`.
- **Hạn chế:** Recall của lớp khói (`67,69%`) thấp hơn lớp lửa do khói mỏng dễ hòa lẫn nền sáng — đây là lý do hệ thống kết hợp thêm cảm biến khí/khói MQ-2 trên phân hệ ESP32.

## 4. Tệp minh chứng đi kèm

- [Ma trận nhầm lẫn trên tập test](evaluation_test/confusion_matrix.png)
- [Đường cong Precision–Recall](evaluation_test/BoxPR_curve.png)
- [Ảnh dự đoán trên tập test](evaluation_test/val_batch0_pred.jpg) và [nhãn thật tương ứng](evaluation_test/val_batch0_labels.jpg)
- [Biểu đồ huấn luyện tổng hợp](results.png) và [bảng chỉ số từng epoch (CSV)](results.csv)
- [Số liệu gốc tập test (JSON)](metrics_test.json) và [tập validation (JSON)](metrics_val.json)
- [Cấu hình huấn luyện đã lưu](args.yaml) và [môi trường phần mềm](environment.json)

Mã kiểm tra SHA-256 của `models/best.pt`:
```text
736629455959a482400e68fdd93d7149f2a2b65b2dfb432f9c26598108b18a1c
```
