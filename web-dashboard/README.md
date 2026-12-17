# Web Dashboard tích hợp PBL5 · ESP32 + Jetson Nano AI

Trang web thuần HTML/JS hiển thị đồng thời:
- **Khối AI Camera (Jetson Nano 2GB · YOLOv8n):** đọc nhánh `/ai_camera/latest` trên Firebase (trạng thái lửa/khói, độ tin cậy, FPS, trạng thái Online/Offline).
- **Khối Hệ thống nhúng (ESP32):** giữ nguyên 100% logic đọc `/sensor_logs/latest` và gửi lệnh `/commands` từ dự án của nhóm.

## Cách chạy nhanh (trên laptop)

1. Chép file `firebase-config.js` thật của nhóm vào ngay thư mục này (cùng cấp với `index.html`).
2. Mở terminal tại thư mục `web-dashboard` và chạy:
   ```bash
   python3 -m http.server 8000 --bind 127.0.0.1
   ```
3. Mở trình duyệt truy cập: `http://127.0.0.1:8000/`
4. Đăng nhập bằng tài khoản Firebase của nhóm.

## Chạy phía Jetson Nano để đẩy dữ liệu AI lên web

1. Tạo file `~/pbl5-ai/firebase_jetson.json` trên Jetson Nano theo mẫu `fire-smoke-detection-jetson-nano/firebase_jetson.example.json`.
2. Trên Jetson Nano, chạy:
   ```bash
   cd ~/pbl5-ai
   /usr/bin/python3 predict_jetson.py --firebase-config firebase_jetson.json --output camera-result.jpg
   ```
   *(Thêm `--show` nếu muốn mở kèm cửa sổ xem trên TigerVNC.)*
