# Helmet Lab · Nhận diện mũ bảo hộ

Demo dùng YOLOv8 để phát hiện **có mũ** và **không mũ** trên ảnh hoặc video. Ứng dụng chạy suy luận ngay trong trình duyệt bằng ONNX Runtime Web, trên CPU với WebAssembly một luồng. Ảnh và video người dùng chọn được xử lý trên thiết bị.

## Chạy demo

Cài Python 3 và dùng trình duyệt hỗ trợ WebAssembly. Trình duyệt cần kết nối Internet để tải ONNX Runtime Web từ jsDelivr.

```bash
git clone https://github.com/DavidNA-VN/Demo-ML-Project.git
cd Demo-ML-Project
python start.py
```

Script mở trình duyệt tại [http://localhost:8765](http://localhost:8765). Để thử trên điện thoại cùng mạng Wi-Fi, mở địa chỉ **Wi-Fi** in trong terminal.

1. Bấm **Ảnh mẫu** hoặc **Chọn ảnh / video**. Repo có sẵn `Demo-1.mp4` và `Demo-2.mp4` để thử.
2. Chọn model và chỉnh ngưỡng **Confidence** nếu cần. Giá trị mặc định là 0,25.
3. Bấm **Nhận diện** để xem kết quả, hoặc **Benchmark cả 6 model** để so sánh hiệu năng.

## Các model

| Biến thể | Đầu vào 416 × 416 | Đầu vào 512 × 512 |
| --- | --- | --- |
| M0 · YOLOv8n | `m0-416.onnx` | `m0-512.onnx` |
| M3 · Slim | `m3-416.onnx` | `m3-512.onnx` |
| M5 · P34Lite | `m5-416.onnx` | `m5-512.onnx` |

Cả sáu model dùng ONNX FP32 và nằm cùng cấp với `index.html`. Hai lớp đầu ra là `helmet` và `head`, tương ứng với **Có mũ** và **Không mũ** trên giao diện.

## Benchmark

- Chạy 5 vòng, luân phiên thứ tự các model. Mỗi model trong mỗi vòng có 20 lượt làm nóng và 100 lượt đo, tổng cộng 3.000 lượt đo khi chạy đủ.
- Với video, các model dùng cùng 100 mốc thời gian. Giữ tab mở trong lúc chạy.
- **ONNX ms** là trung vị thời gian suy luận. **Tổng ms** là trung vị thời gian từ tiền xử lý đến hết NMS, không tính thời gian tải model, đọc video và vẽ. **FPS** được tính bằng 1.000 chia cho thời gian tổng trung bình mỗi frame.
- **mAP50–95** và **Recall head** lấy từ kết quả validation PyTorch. Các số đo thời gian được ghi trên thiết bị đang chạy demo.
- Dùng **CSV tổng hợp** để lấy thống kê theo model và theo vòng, hoặc **CSV từng frame** để lấy số đo chi tiết.

## Tệp chính

| Tệp | Nội dung |
| --- | --- |
| `index.html`, `app.js` | Giao diện, suy luận ONNX và benchmark |
| `start.py` | Máy chủ HTTP cục bộ |
| `sample.png`, `Demo-1.mp4`, `Demo-2.mp4` | Ảnh và video dùng thử |
| `verification.json` | Kích thước tensor và số liệu kiểm tra đầu ra của các model ONNX |
