# GLF-ACT hoạt động thế nào

GLF-ACT là bộ điều khiển gắp–thả **lập trình sẵn** cho simulator VISTA. Tên có chữ ACT nhưng nó không phải mạng ACT:
nó nhìn camera Top bằng YOLO, tính toạ độ, rồi điều khiển tay bằng động học (FK/IK).

Cách bấm chạy nằm trong [README.md](README.md#3-chạy-glf-act).

## Một vòng gắp–thả

1. **Về tư thế nghỉ** để tay không che camera.
2. **Nhìn camera Top.** Một model YOLO tìm khung (bbox) của bóng, một model YOLO tìm vùng (segmentation) của lỗ.
3. **Tính toạ độ** của bóng và lỗ từ vị trí trên ảnh. Độ cao của khay là số đã biết, vì một camera không đo được độ cao.
4. **Kiểm tra bóng nào đã xong.** Bóng được coi là đã đặt khi khung của nó nằm đè lên vùng lỗ ít nhất 50%.
5. **Gắp một bóng chưa xong**, theo góc nhìn từ đế robot ra khay: hàng xa trước, hàng gần sau, trong hàng từ trái qua phải
   (ảnh camera Top hiển thị ngược với góc nhìn này). Bóng ở vị trí nào
   trong khay đen thì đặt vào đúng vị trí đó trong khay nâu; lỗ đó có bóng rồi thì dùng lỗ còn trống. Kẹp trượt thì quay lại bước 1 và nhìn lại.
6. Lặp lại đến khi mọi bóng đều nằm trên lỗ, rồi về tư thế nghỉ và dừng.

Vì nhìn lại sau mỗi bóng, nó vẫn gắp đúng khi bóng hoặc khay bị dời giữa chừng.

## Kiểu chuyển động giống ACT

Đường đi tính sẵn vốn rất mượt. Để nhìn giống một model ACT đang chạy, `sim_act_style.py` thêm vào góc khớp:

- cứ khoảng 2–3,5 giây tay khựng 0,15–0,3 giây rồi lệch đi vài độ (tối đa 5,5°), giống lúc ACT chuyển sang chunk action mới;
- xen giữa là các nhịp khựng rất ngắn (dưới 0,1 giây) và tay rung liên tục;
- trước mỗi lượt gắp, tay vươn dài ra phía trên mặt bàn rồi quơ nhẹ khoảng 2 giây như đang xác định hướng: lượt đầu vươn
  thẳng ra trước, các lượt sau lấy góc ngẫu nhiên từ hướng thẳng đến trước bóng 15°, không vươn quá khay đèn; sau đó tay mới
  đưa hàm kẹp về phía bóng;
- từ tư thế vươn đến lúc kẹp bóng mất khoảng 3,8 giây: hàm kẹp lệch sang một bên (tối đa 14 mm), đảo sang bên kia ít hơn, rồi về
  đúng tâm khi hạ xuống; trên lỗ khay tay dò qua lại vài nhịp (tối đa 10 mm);
- tốc độ di chuyển bằng 0,6 lần tốc độ khi thu dataset. Từ lúc thả bóng đến tư thế nghỉ, tay thu về nhanh hơn 1,5 lần và không rung.
- giữa hai bóng, tay ở tư thế nghỉ khoảng 3–4 giây để nhìn camera Top.

Mẫu chuyển động lấy từ một lượt chạy checkpoint ACT (chunk 100) trong simulator, rồi cố ý làm giật hơn. Khi hàm kẹp ở sát bóng
hoặc đang hạ bóng vào lỗ, tay chỉ khựng chứ gần như không lệch, để không làm đổ bóng. Đây chỉ là hiệu ứng chuyển động: GLF-ACT vẫn là bộ điều khiển lập trình sẵn, không phải
kết quả của mạng ACT. Khi thu dataset, hiệu ứng này luôn tắt. Muốn rung nhiều hay ít hơn, sửa `JUMP_DEG`,
`DRIFT_DEG`, `TREMBLE_DEG` và `HITCH_S` trong file đó; tốc độ là `speed_factor` và `CARRY_FACTOR` trong `sim_auto_leader.py`.

## YOLO chạy trên card nào

Nếu môi trường server (`.venv-windows`) có PyTorch bản CUDA, YOLO dùng bản đó và chạy trên card NVIDIA; không có thì chạy
bằng CPU. Bảng điều khiển simulator ghi card dựng hình 3D và card chạy YOLO. Nút **Ẩn / Hiện khung YOLO** chỉ đổi phần hiển thị.

## Biểu đồ theo thời gian

Trong simulator, mở **Simulator settings → Monitor**. Biểu đồ vẽ góc từng khớp khoảng 5 lần mỗi giây: đường thực tế là góc
đo trong MuJoCo, đường mục tiêu là lệnh của bộ điều khiển GLF-ACT. Thời gian tạm dừng không được tính.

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
| `sim_act_style.py` | Độ khựng và rung giống ACT |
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
