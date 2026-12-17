# Từ dữ liệu HomeFire đến camera Jetson Nano

| Giai đoạn | Đọc file / hàm nào? | Đầu vào → đầu ra |
|---|---|---|
| Kiểm tra dữ liệu | `support/audit_homefire.py`, hàm `audit` | Ảnh + nhãn YOLO → báo cáo lỗi và ảnh kiểm tra |
| Tạo danh sách ảnh | `support/group_homefire.py`, hàm `main` | Nhóm các ảnh gần giống nhau rồi phân cả nhóm vào train, val hoặc test → ba danh sách ảnh và `HomeFire/data_grouped.yaml` |
| Fine-tune | `train_local.py`, đọc `train` rồi `evaluate_checkpoint` | Khởi tạo từ `models/yolov8n.pt` của COCO, học hai lớp HomeFire. Ultralytics chọn checkpoint theo validation rồi script dùng checkpoint đó đánh giá val và test |
| Đọc kết quả gốc | `results/args.yaml`, `results/REPORT.md`, `support/history/original_scripts/train_local.py` | Cấu hình, số liệu và mã nguồn lưu từ lần huấn luyện |
| Predict trên PC | `predict_fire.py`, hàm `main` | `models/best.pt` + ảnh, video hoặc webcam → Ultralytics xử lý từng khung |
| Xuất ONNX trên PC | Lệnh Ultralytics bên dưới | Checkpoint đã fine-tune → mạng và trọng số ở định dạng ONNX |
| Build trên Nano | `trtexec` | TensorRT đọc ONNX, thử các cách chạy trên GPU của Nano, lưu engine |
| Predict trên Nano | `predict_jetson.py`, đọc `main` → `run_detection` | Ảnh hoặc camera IMX219 → `preprocess` → `infer` → `draw` → ảnh có khung |

## Huấn luyện và tái lập kết quả

Từ thư mục gốc của repo, chạy `python support/audit_homefire.py`, `python support/group_homefire.py`, rồi `python train_local.py --name homefire_v2` trên máy có PyTorch CUDA. Script lưu checkpoint mới vào thư mục thí nghiệm riêng, ví dụ `results/experiments/homefire_v2/weights/best.pt`. File `models/best.pt` là bản đã chọn của thí nghiệm tháng 10. Chạy predict hoặc refactor code Python không làm thay đổi trọng số đã học.

Trong workspace PBL5, dữ liệu gốc nằm ở thư mục HomeFire cạnh repo; trọng số COCO nằm trong PBL5_from_training/models. Các đường dẫn cục bộ trong repo đưa script tới hai nguồn này. Máy khác cần chuẩn bị chúng theo README. Các danh sách ảnh được tạo lại từ dữ liệu hiện có. Không có ba danh sách gốc đã lưu từ lần train để đối chiếu từng ảnh.

## Xuất và build khi thay mô hình

Lệnh tương đương trên PC (cần gói ONNX trong môi trường Ultralytics). Ultralytics ghi `best.onnx` cạnh checkpoint; trong dự án bản xuất được đặt tên `models/best-416.onnx`. Chỉ chạy trong thư mục làm việc thích hợp khi muốn tạo bản xuất mới.

```bash
yolo export model=models/best.pt format=onnx device=cpu imgsz=416 batch=1 opset=12 dynamic=False simplify=False nms=False half=False
```

Trên Nano, sau khi chép ONNX sang thư mục triển khai, lệnh đã dùng để tạo engine là:

```bash
cd ~/pbl5-ai
/usr/src/tensorrt/bin/trtexec --onnx=best-416.onnx --saveEngine=best-416.engine --fp16 --workspace=128 --buildOnly
```

Log ngày 20/11/2026 ghi `PASSED` trên TensorRT 8.2.1 và khoảng 476 giây để build. Lần đó camera đã thu 30 khung qua Argus và engine nhận `fire 0.86` trên `test_10.jpg`. Đây là hai phép thử riêng. Bản ghi này chưa có kết quả tốc độ camera + YOLO liên tục.

## Đọc code và demo

Trong `run_detection`, lần theo **đọc ảnh → chuẩn hóa → infer → vẽ → hiển thị**. Hàm `preprocess` thu nhỏ đúng tỉ lệ, thêm viền và chuyển màu BGR sang RGB. Hàm `open_engine` nạp mạng và chuẩn bị bộ nhớ GPU một lần. Hàm `infer` bên trong chép tensor lên GPU, gọi TensorRT rồi lấy kết quả về. Hàm `detect_boxes` chọn lớp có điểm cao nhất, bỏ điểm ≤ 0,25, đổi tọa độ về ảnh gốc rồi dùng NMS riêng cho lửa và khói. Hàm `draw` ghi tên lớp, điểm và khung lên ảnh.

Trên Nano, mở Terminal trong desktop Jetson qua VNC để xem cửa sổ trực tiếp. Có thể thử ảnh tĩnh qua SSH.

```bash
cd ~/pbl5-ai
/usr/bin/python3 predict_jetson.py --image test_10.jpg --output fire-result.jpg
/usr/bin/python3 predict_jetson.py --image test_1.jpg --output smoke-result.jpg
/usr/bin/python3 predict_jetson.py --show --output camera-result.jpg
```

Bấm **q** trong cửa sổ để dừng. Qua SSH, bỏ `--show` để chạy không màn hình và dùng **Ctrl+C** để dừng. Khi thử một bản sửa, chép script với tên `predict_jetson_candidate.py` và dùng tên đó trong ba lệnh trên. Dùng tên ảnh kết quả riêng để so sánh với bản đang chạy trước khi thay thế.

## Đối chiếu bản refactor ngày 17/12/2026

Trên PC, dùng cùng ONNX và cùng bốn ảnh, hai bản script cho tensor đầu vào và ảnh có khung giống nhau từng pixel. Tọa độ dưới đây là hai góc của khung đã vẽ, tính bằng pixel trên ảnh gốc.

| Ảnh | Kết quả trước và sau |
|---|---|
| test_10.jpg | fire 0.86, từ (726, 3) tới (873, 287) |
| test_1.jpg | smoke 0.71, từ (579, 91) tới (833, 483) |
| test_1005.jpg | fire 0.64 và smoke 0.67 |
| test_1118.jpg | Không có dự đoán vượt ngưỡng |

Trên hai ảnh đầu, khi đưa cùng tensor 416 × 416 vào PyTorch và ONNX, sai lệch lớn nhất dưới 0,001 pixel cho tọa độ và 0,000002 cho điểm lớp. Với CLI desktop mặc định 640, ảnh JPEG lưu cho test_10 cũng khớp từng byte trước và sau refactor.

Trên Nano ngày 17/12, bản refactor (`predict_jetson.py`) chạy cùng engine `best-416.engine` cho `fire 0.86` (`test_10.jpg`) và `smoke 0.71` (`test_1.jpg`), khớp từng byte với bản trước refactor. Sau khi kiểm tra lại cáp CSI IMX219-160 và chạy kiểm thử camera trực tiếp:

- **Độ trễ trung bình 1 khung hình (100 lần đo sau warmup):** tiền xử lý `8,53 ms` · suy luận TensorRT FP16 GPU `23,68 ms` · hậu xử lý + NMS `0,76 ms` · tổng `32,98 ms`.
- **Tốc độ camera thực tế (`1280 × 720`):** `28,71 FPS` (headless, 200 khung liên tục) và `22,0 FPS` (bật `--show` qua VNC, bền vững 12.390 khung ~9 phút, nhiệt độ CPU/GPU ~35°C).
- **Tích hợp Web Dashboard (`web-dashboard/`):** Jetson Nano đẩy trạng thái lửa/khói + độ tin cậy lên Firebase Realtime Database (`/ai_camera/latest`) qua `firebase_sync.py` và phát luồng video nhẹ (480×270, 8 FPS) qua `mjpeg_stream.py`, hiển thị song song với dữ liệu cảm biến ESP32 (`/sensor_logs/latest`):

```bash
cd ~/pbl5-ai
/usr/bin/python3 predict_jetson.py --firebase-config firebase_jetson.json --stream-port 8080 --output camera-result.jpg
```
