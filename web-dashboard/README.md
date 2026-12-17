# Web Dashboard giám sát PBL5 (ESP32 + Jetson Nano AI)

Giao diện web viết bằng HTML/CSS/JavaScript thuần, hiển thị đồng thời hai phân hệ qua Firebase Realtime Database:

- **Khối AI Camera (Jetson Nano 2GB · YOLOv8n):** đọc nhánh `/ai_camera/latest` (trạng thái lửa/khói, độ tin cậy, FPS, Online/Offline) và xem luồng video trực tiếp qua mạng LAN.
- **Khối Hệ thống nhúng (ESP32):** đọc nhánh `/sensor_logs/latest` (nhiệt độ, độ ẩm, khí MQ-2, cảm biến lửa, servo, trạng thái còi/bơm) và gửi lệnh điều khiển qua `/commands`.

## 1. Mở Web Dashboard trên máy tính

1. Tạo file cấu hình thật từ file mẫu rồi điền thông tin dự án Firebase của bạn:
   ```bash
   cp firebase-config.example.js firebase-config.js
   ```
2. Mở terminal tại thư mục `web-dashboard/` và khởi chạy máy chủ cục bộ:
   ```bash
   python3 -m http.server 8000 --bind 127.0.0.1
   ```
3. Mở trình duyệt tại `http://127.0.0.1:8000/` và đăng nhập bằng tài khoản Firebase.
4. Nhập địa chỉ luồng video của Jetson Nano (ví dụ `http://192.168.1.5:8080/video`) vào ô Video LAN trên giao diện.

## 2. Chạy phía Jetson Nano để gửi dữ liệu và video lên Web

1. Trên Jetson Nano, tạo file `firebase_jetson.json` dựa theo `../firebase_jetson.example.json`.
2. Chạy lệnh:
   ```bash
   python3 predict_jetson.py --engine best-416.engine \
     --firebase-config firebase_jetson.json --stream-port 8080
   ```
   *(Thêm `--show` nếu muốn mở thêm cửa sổ xem trực tiếp trên desktop/TigerVNC.)*
