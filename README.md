# Hệ Thống Phát Hiện Lửa & Khói — YOLOv8n trên Jetson Nano (PBL5)

Dự án thị giác máy tính thuộc đồ án **PBL5 — Hệ thống báo cháy thông minh** (Khoa Điện tử - Trí tuệ nhân tạo, Trường Đại học Bách khoa – Đại học Đà Nẵng).

Hệ thống dùng mô hình **YOLOv8n** tinh chỉnh trên bộ dữ liệu HomeFire để phát hiện **lửa (`fire`)** và **khói (`smoke`)**, tối ưu chạy trực tiếp trên **NVIDIA Jetson Nano 2GB** (camera CSI IMX219-160) bằng **TensorRT FP16**, sau đó đẩy trạng thái lên **Firebase Realtime Database** và phát video lên **Web Dashboard** tích hợp cùng phân hệ cảm biến **ESP32**.

<p align="center">
  <img src="pictures/hardware-jetsonNano-camera-IMX219-160.jpeg" alt="Phần cứng Jetson Nano 2GB và camera IMX219-160" width="420">
</p>

---

## 1. Kết quả chính

- **Độ chính xác trên tập kiểm tra độc lập (1.300 ảnh HomeFire, checkpoint `models/best.pt`):**

| Lớp đối tượng | Precision | Recall | F1-score | AP@50 | AP@50–95 |
|---|---:|---:|---:|---:|---:|
| Lửa (`fire`) | 90,66% | 87,87% | 89,24% | 91,31% | 58,06% |
| Khói (`smoke`) | 86,60% | 67,69% | 75,99% | 78,66% | 46,16% |
| **Trung bình 2 lớp** | **88,63%** | **77,78%** | **82,62%** | **84,98%** | **52,11%** |

- **Hiệu năng đo thực tế trên Jetson Nano 2GB (TensorRT 8.2 FP16, đầu vào `416 × 416`, camera `1280 × 720`):**
  - Độ trễ trung bình 1 khung hình: **32,98 ms** (tiền xử lý `8,53 ms`, suy luận GPU `23,68 ms`, lọc khung NMS `0,76 ms`).
  - Chạy ngầm không mở màn hình: **28,71 FPS**.
  - Chạy AI + đẩy Firebase + phát video sang Web Dashboard: **~24,5 FPS** (AI) / **8 FPS** (video trên Web).
  - Chạy AI + mở cửa sổ xem trực tiếp qua TigerVNC: **22,0 FPS** ổn định liên tục ~9 phút (12.390 khung), nhiệt độ CPU/GPU ~35 °C.

---

## 2. Cấu trúc thư mục

```text
├── models/best.pt                # Trọng số YOLOv8n đã huấn luyện (dùng chạy thử ngay)
├── predict_fire.py               # Chạy nhận diện ảnh, video hoặc webcam trên máy tính
├── train_local.py                # Huấn luyện và đánh giá lại mô hình trên GPU máy tính
├── predict_jetson.py             # Chạy nhận diện TensorRT trên Jetson Nano (camera CSI / ảnh)
├── firebase_sync.py              # Gửi trạng thái AI (/ai_camera/latest) lên Firebase
├── mjpeg_stream.py               # Phát luồng video nhẹ (MJPEG) từ Jetson Nano sang Web
├── firebase_jetson.example.json  # File mẫu cấu hình Firebase cho Jetson Nano
├── web-dashboard/                # Giao diện Web giám sát chung ESP32 + Jetson Nano AI
├── support/                      # Công cụ kiểm tra dữ liệu, gom nhóm ảnh và tính chỉ số
├── results/                      # Biểu đồ, bảng số liệu và ảnh kết quả kiểm tra
└── docs/DEPLOYMENT.md            # Hướng dẫn chi tiết triển khai trên Jetson Nano
```

---

## 3. Hướng dẫn chạy nhanh sau khi clone về

### Bước 0: Tải mã nguồn về máy

```bash
git clone https://github.com/BuiDoanAnhKhoa/fire-smoke-detection-jetson-nano.git
cd fire-smoke-detection-jetson-nano
```

---

### Cách 1: Chạy thử ngay trên máy tính (không cần Jetson Nano hay bộ dữ liệu)

Trọng số `models/best.pt` đã có sẵn trong repo. Yêu cầu **Python 3.10**.

**1. Cài môi trường:**
```bash
python3 -m venv .venv
source .venv/bin/activate          # Trên Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**2. Chạy nhận diện trên ảnh, video hoặc webcam:**
```bash
# Chạy trên ảnh hoặc video của bạn (kết quả lưu vào thư mục results/predictions/)
python predict_fire.py --source duong_dan_anh.jpg --save
python predict_fire.py --source duong_dan_video.mp4 --save

# Chạy trực tiếp bằng webcam máy tính (nhấn phím q để thoát)
python predict_fire.py --source 0 --show
```

---

### Cách 2: Chạy trên Jetson Nano 2GB (camera CSI + đồng bộ Web)

**1. Xuất file ONNX (chạy 1 lần trên máy tính):**
```bash
yolo export model=models/best.pt format=onnx imgsz=416 opset=12 simplify=True
# Đổi tên thành best-416.onnx rồi chép sang Jetson Nano
```

**2. Biên dịch sang TensorRT FP16 (chạy 1 lần trên Jetson Nano):**
```bash
/usr/src/tensorrt/bin/trtexec --onnx=best-416.onnx --saveEngine=best-416.engine --fp16
```

**3. Cấu hình Firebase (tùy chọn, nếu muốn đẩy cảnh báo lên Web):**
- Tạo file `firebase_jetson.json` dựa theo file mẫu `firebase_jetson.example.json` và điền `apiKey`, `databaseURL`, `email`, `password` của dự án Firebase.

**4. Chạy camera CSI thời gian thực trên Jetson Nano** *(mặc định dùng camera CSI, thêm `--image duong_dan.jpg` nếu muốn thử trên ảnh tĩnh)*:
```bash
# Chế độ 1: Chạy ngầm nhẹ nhất (chỉ xử lý AI, không mở màn hình)
python3 predict_jetson.py --engine best-416.engine

# Chế độ 2: Chạy AI + đẩy cảnh báo lên Firebase + phát video sang Web (cổng 8080)
python3 predict_jetson.py --engine best-416.engine \
  --firebase-config firebase_jetson.json --stream-port 8080

# Chế độ 3: Chạy AI + mở cửa sổ xem trực tiếp (dùng màn hình hoặc TigerVNC)
python3 predict_jetson.py --engine best-416.engine --show
```

*(Xem thêm chi tiết kiểm tra camera CSI và xử lý lỗi tại [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).)*

---

### Cách 3: Mở giao diện Web Dashboard (xem cả ESP32 và Camera AI)

1. Sao chép file mẫu cấu hình Web và điền thông tin dự án Firebase của bạn:
   ```bash
   cp web-dashboard/firebase-config.example.js web-dashboard/firebase-config.js
   ```
2. Chạy máy chủ Web cục bộ:
   ```bash
   cd web-dashboard
   python3 -m http.server 8000
   ```
3. Mở trình duyệt vào địa chỉ `http://127.0.0.1:8000`, đăng nhập bằng tài khoản Firebase và nhập địa chỉ luồng video của Jetson Nano (ví dụ `http://<IP-Jetson>:8080/video`).

---

## 4. Huấn luyện lại mô hình (tùy chọn)

Nếu muốn tự huấn luyện lại từ đầu (cần máy tính có GPU NVIDIA):
1. Đặt bộ dữ liệu vào thư mục `HomeFire/` (gồm các thư mục con `train`, `val`, `test`) và tải trọng số gốc `yolov8n.pt` vào `models/yolov8n.pt` (xem nguồn tại `models/SOURCE.md`).
2. Chạy lần lượt 3 lệnh:
   ```bash
   python support/audit_homefire.py      # Kiểm tra lỗi ảnh và nhãn
   python support/group_homefire.py      # Gom nhóm cảnh giống nhau và chia tập 60/20/20
   python train_local.py --name homefire # Huấn luyện YOLOv8n và đánh giá trên tập test
   ```

---

## Ghi chú bảo mật

Các file chứa khóa bí mật (`firebase_jetson.json` và `web-dashboard/firebase-config.js`) đã được đưa vào `.gitignore` để không bao giờ bị đẩy lên GitHub.
