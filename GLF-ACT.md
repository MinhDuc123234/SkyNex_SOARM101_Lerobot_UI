# GLF-ACT hoạt động thế nào

GLF-ACT là bộ điều khiển gắp–thả **lập trình sẵn** cho simulator SkyNex. Tên có chữ ACT nhưng nó không phải mạng ACT:
nó nhìn camera Top bằng YOLO, tính toạ độ, rồi điều khiển tay bằng động học (FK/IK).

Cách bấm chạy nằm trong [README.md](README.md#3-chạy-glf-act).

## Một vòng gắp–thả

1. **Về tư thế nghỉ** để tay không che camera.
2. **Nhìn camera Top.** Một model YOLO tìm khung (bbox) của bóng, một model YOLO tìm vùng (segmentation) của lỗ.
3. **Tính toạ độ** của bóng và lỗ từ vị trí trên ảnh. Độ cao của khay là số đã biết, vì một camera không đo được độ cao.
4. **Kiểm tra bóng nào đã xong.** Bóng được coi là đã đặt khi khung của nó nằm đè lên vùng lỗ ít nhất 50%.
5. **Gắp một bóng chưa xong** và đặt vào một lỗ còn trống. Kẹp trượt thì quay lại bước 1 và nhìn lại.
6. Lặp lại đến khi mọi bóng đều nằm trên lỗ, rồi về tư thế nghỉ và dừng.

Vì nhìn lại sau mỗi bóng, nó vẫn gắp đúng khi bóng hoặc khay bị dời giữa chừng.

## Khi nào dừng

| Trường hợp | Kết quả |
|---|---|
| Đủ bóng trong lỗ | Dừng ở tư thế nghỉ, chờ bấm **Reset & chạy lại** |
| Hết thời gian chạy | Đặt bóng đang cầm xuống (nếu có), về tư thế nghỉ |
| Một bóng gắp hỏng 3 lần, bóng đổ, ngoài tầm với, hoặc camera không thấy lỗ/bóng | Dừng và báo lý do |

## File liên quan

| File | Vai trò |
|---|---|
| `models/builtin/pick_place_sim.pt` | File mô tả để GLF-ACT hiện trong thư viện; không chứa trọng số mạng |
| `models/builtin/yolo/lamp.pt`, `hole.pt` | Model YOLO nhận diện bóng và lỗ |
| `sim_auto_leader.py` | Vòng lặp điều khiển |
| `sim_top_vision.py` | Đổi từ ảnh sang toạ độ, kiểm tra bóng đè lên lỗ |
| `sim_yolo_vision.py` | Nạp và chạy YOLO |
| `stimulate/stimulate/pick_place.py` | Chuyển động gắp và đặt |

Muốn dùng model YOLO khác: bấm **Model YOLO** khi simulator đang mở rồi chọn file `.pt`. File bạn chọn được lưu ở
`%LOCALAPPDATA%\SkyNex\TopYOLO` và được ưu tiên hơn file đi kèm; xoá file ở đó để dùng lại bản đi kèm.

## Giới hạn

- Chỉ chạy trong mô phỏng, chưa thử trên robot thật.
- YOLO được train cho loại bóng, khay và góc camera Top của cảnh này.
- Nếu cả 4 bóng đã nằm trong lỗ ngay khi mở simulator, nó không thấy lỗ nào và báo lỗi. Bấm **Reset & chạy lại**.
- Khi **thu dataset**, tay ảo lấy toạ độ trực tiếp từ simulator, không dùng YOLO.
