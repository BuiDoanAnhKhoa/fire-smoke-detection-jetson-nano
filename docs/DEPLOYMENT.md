# Hướng dẫn triển khai từ dữ liệu HomeFire đến Jetson Nano 2GB

Tài liệu này tóm tắt luồng mã nguồn theo từng bước và cách chuyển đổi, chạy thực tế trên Jetson Nano 2GB.

## 1. Đọc nhanh luồng code

| Giai đoạn | File chính | Vai trò |
|---|---|---|
| Kiểm tra dữ liệu | `support/audit_homefire.py` | Quét toàn bộ ảnh và nhãn YOLO để phát hiện file lỗi hoặc ảnh trùng |
| Gom nhóm & chia tập | `support/group_homefire.py` | Gom ảnh giống nhau vào cùng nhóm, chia 60/20/20 và tạo `HomeFire/data_grouped.yaml` |
| Huấn luyện | `train_local.py` | Tinh chỉnh YOLOv8n từ trọng số COCO, chọn `best.pt` theo validation rồi đánh giá tập test |
| Chạy thử trên PC | `predict_fire.py` | Nhận diện trên ảnh, video hoặc webcam bằng `models/best.pt` |
| Chạy trên Jetson Nano | `predict_jetson.py` | Đọc camera CSI IMX219-160 (hoặc ảnh), chạy TensorRT FP16 và vẽ khung |
| Đồng bộ Web | `firebase_sync.py`, `mjpeg_stream.py` | Đẩy trạng thái lên Firebase (`/ai_camera/latest`) và phát video nhẹ sang Web |

---

## 2. Xuất ONNX và biên dịch TensorRT FP16

**Bước 1 — Xuất file ONNX (chạy 1 lần trên máy tính):**
```bash
yolo export model=models/best.pt format=onnx device=cpu imgsz=416 batch=1 opset=12 dynamic=False simplify=False nms=False half=False
```
Đổi tên file đầu ra thành `best-416.onnx` rồi chép sang thư mục làm việc trên Jetson Nano (ví dụ `~/pbl5-ai/`).

**Bước 2 — Biên dịch sang TensorRT FP16 (chạy 1 lần trên Jetson Nano):**
```bash
cd ~/pbl5-ai
/usr/src/tensorrt/bin/trtexec --onnx=best-416.onnx --saveEngine=best-416.engine --fp16 --buildOnly
```
Sau bước này, các lần chạy về sau chỉ cần nạp trực tiếp `best-416.engine` vào GPU.

---

## 3. Các lệnh chạy thực tế trên Jetson Nano

```bash
cd ~/pbl5-ai

# 1. Thử trên ảnh mẫu (kiểm tra nhanh không cần camera)
/usr/bin/python3 predict_jetson.py --image test_10.jpg --output fire-result.jpg
/usr/bin/python3 predict_jetson.py --image test_1.jpg --output smoke-result.jpg

# 2. Chạy camera CSI ngầm (chỉ xử lý AI, nhẹ nhất ~28,7 FPS)
/usr/bin/python3 predict_jetson.py --output camera-result.jpg

# 3. Chạy camera CSI + mở cửa sổ xem trực tiếp (qua màn hình hoặc TigerVNC, ~22,0 FPS)
/usr/bin/python3 predict_jetson.py --show --output camera-result.jpg

# 4. Chạy camera CSI + đẩy cảnh báo Firebase + phát video sang Web Dashboard (~24,5 FPS)
/usr/bin/python3 predict_jetson.py --firebase-config firebase_jetson.json --stream-port 8080 --output camera-result.jpg
```

Nhấn phím **q** trong cửa sổ xem hoặc **Ctrl+C** trong terminal để dừng chương trình.

---

## 4. Kết quả đối chiếu và đo hiệu năng trên Jetson Nano 2GB

- **Đối chiếu độ chính xác sau khi chuyển sang TensorRT FP16:** Chạy cùng 4 ảnh kiểm thử cho kết quả nhất quán hoàn toàn giữa PC (`best.pt`) và Jetson Nano (`best-416.engine`): `test_10.jpg` → `fire 0.86`, `test_1.jpg` → `smoke 0.71`, `test_1005.jpg` → `fire 0.64` và `smoke 0.67`, `test_1118.jpg` → không báo giả.
- **Độ trễ trung bình 1 khung hình (đo 100 lượt sau khởi động nóng):**
  - Tiền xử lý (`416 × 416`): `8,53 ms`
  - Suy luận GPU (TensorRT FP16): `23,68 ms`
  - Hậu xử lý & lọc khung trùng NMS: `0,76 ms`
  - **Tổng thời gian xử lý AI:** `32,98 ms` (~30,3 FPS lý thuyết)
- **Tốc độ camera IMX219-160 (`1280 × 720`) đo thực tế:**
  - Chạy ngầm không mở cửa sổ: **28,71 FPS** (200 khung liên tục).
  - Chạy AI + gửi Firebase + phát video LAN (`480 × 270`, 8 FPS): **~24,5 FPS** (AI).
  - Chạy kèm cửa sổ xem trực tiếp qua TigerVNC: **22,0 FPS** ổn định qua 12.390 khung (~9 phút), RAM ~1,6 / 1,9 GiB, nhiệt độ CPU 35,0 °C / GPU 34,5 °C.
