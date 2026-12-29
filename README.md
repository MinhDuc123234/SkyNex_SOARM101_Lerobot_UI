# SkyNex · SO-101 + LeRobot trong mô phỏng

SkyNex là giao diện web chạy trên máy Windows để làm việc với tay robot SO-101 **ảo** trong MuJoCo:

- **chạy model** gắp–thả: GLF-ACT có sẵn trong bộ mã nguồn, hoặc model LeRobot (ACT, ...) bạn tự train;
- **thu dataset** tự động trong mô phỏng, xem lại, gộp, dọn và upload lên Hugging Face.

Không cần robot thật. Giao diện có tiếng Việt và tiếng Anh.

| Bạn muốn | Xem |
|---|---|
| Cài lần đầu | [1. Cài đặt](#1-cài-đặt) |
| Chạy thử robot ngay | [3. Chạy GLF-ACT](#3-chạy-glf-act) |
| Chạy model của mình | [4. Chạy model ACT tự train](#4-chạy-model-act-tự-train) |
| Lấy bản mới | [7. Cập nhật](#7-cập-nhật) |

---

## 1. Cài đặt

| Cần có | Ghi chú |
|---|---|
| Windows 10/11, 64-bit | |
| Khoảng 15 GB trống | Python, PyTorch, MuJoCo, LeRobot |
| Internet khi cài | Tải vài GB thư viện |
| Card NVIDIA (nên có) | Không có vẫn chạy được, nhưng chậm hơn |

1. Tải mã nguồn về, chọn **một** trong hai cách:
   - Có [Git](https://git-scm.com):
     ```bat
     git clone https://github.com/MinhDuc123234/SkyNex_SOARM101_Lerobot_UI.git SkyNex
     ```
   - Không có Git: trên trang GitHub bấm **Code → Download ZIP** rồi giải nén.

   Nên đặt ở đường dẫn ngắn, không dấu, ví dụ `D:\SkyNex`.
2. Bấm đúp **`Cai_dat_SkyNex.cmd`** và đợi. File này tự cài Python 3.12, thư viện của server và của simulator.
   Máy có card NVIDIA thì cài PyTorch bản CUDA, không có thì cài bản CPU.
3. Thấy chữ **Xong** là hoàn tất.

Nếu cài lỗi giữa chừng (mất mạng, đầy ổ đĩa), chạy lại `Cai_dat_SkyNex.cmd`: các phần đã xong được bỏ qua.

## 2. Mở SkyNex

1. Bấm đúp **`Mo_SkyNex_Windows.cmd`**.
2. Trình duyệt tự mở `http://127.0.0.1:8766`. Nếu không, tự gõ địa chỉ đó.
3. Giữ cửa sổ đen mở trong lúc dùng. Đóng cửa sổ đó là tắt SkyNex.

Nút 🤗 ở góc phải trên dùng để đăng nhập Hugging Face. Chỉ cần đăng nhập khi muốn upload dataset.

## 3. Chạy GLF-ACT

GLF-ACT có sẵn trong thư viện, không phải tải thêm. Nó nhìn camera Top, tìm bóng halogen và lỗ trên khay bằng YOLO,
rồi gắp lần lượt 4 bóng từ khay đen sang khay nâu.

1. Ở trang chính, tìm thẻ **glf-act** → bấm **Chuẩn bị mô phỏng**.
2. Đặt **Thời gian chạy (giây)**. Nên để 300: gắp đủ 4 bóng thường mất 160–230 giây tuỳ máy.
3. Bấm **Mở sim & chạy model**. Simulator hiện ngay trong trang web; lần đầu mất khoảng 10–30 giây để nạp.
4. Sau mỗi bóng, tay về tư thế nghỉ để nhìn lại vị trí mới nhất. Đủ 4 bóng thì tay về tư thế nghỉ, dừng và báo
   **Đã đặt hết bóng vào lỗ**.
5. Bấm **Reset & chạy lại** để đưa cảnh về ban đầu và gắp lại từ đầu.

Nếu hết giờ khi chưa gắp xong, tay đặt bóng đang cầm xuống (nếu có) rồi về tư thế nghỉ.

Cách hoạt động chi tiết: [GLF-ACT.md](GLF-ACT.md).

### Nút và phím khi đang chạy

Dùng chung cho GLF-ACT và model tự train.

| Phím | Nút | Tác dụng |
|---|---|---|
| **Space** | Tạm dừng / Chạy | Tạm dừng, bấm lần nữa để chạy tiếp |
| **R** | Reset cảnh | Đưa khay và bóng về chỗ cũ. Trong lúc chạy, chỉ bấm được khi **đang tạm dừng** |
| | Dừng & về nghỉ | Kết thúc lượt chạy, đưa tay về tư thế nghỉ |
| | Reset & chạy lại | Sau khi lượt chạy kết thúc: reset cảnh rồi chạy lại với cùng thiết lập |
| | YOLO: Bật / Tắt | Hiện hoặc ẩn khung nhận diện trên hình camera Top |

- Khung phía trên các nút hiện thời gian nạp model và thời gian chạy còn lại. Lúc nạp và lúc tạm dừng không bị tính giờ.
- Trong cảnh 3D: chuột phải để xoay góc nhìn, lăn chuột để phóng to. Khi model không chạy, kéo bóng hoặc khay bằng chuột trái.
- Bấm **Trang chính** ở menu trái để về thư viện model.

## 4. Chạy model ACT tự train

SkyNex chạy checkpoint LeRobot có đủ các file `config.json`, `model.safetensors`, `policy_preprocessor.json`
và `policy_postprocessor.json`, thường nằm trong thư mục `pretrained_model`.

1. Chép checkpoint vào máy. Nếu model ở trên Hugging Face, mở cửa sổ lệnh trong thư mục SkyNex rồi chạy:
   ```bat
   .venv-windows\Scripts\hf.exe download ten_tai_khoan/ten_model --local-dir D:\Models\ten_model
   ```
2. Trang chính → **Thư viện model mô phỏng** → **Chọn thư mục** → chọn thư mục vừa tải.
   SkyNex tìm các checkpoint bên trong; chọn một cái rồi bấm **Thêm vào thư viện mô phỏng**.
3. Trên thẻ model, bấm **Kiểm tra file model** để chắc chắn file không thiếu, rồi bấm **Chuẩn bị mô phỏng**.
4. Kiểm tra camera của từng đầu vào (Top / Side / Opposite). SkyNex tự gán theo tên; sai thì chọn lại.
5. Đặt **Thời gian chạy** (1–3600 giây) → **Mở sim & chạy model**.

Các mục còn lại trong bảng chuẩn bị:

| Mục | Ý nghĩa |
|---|---|
| Bố trí cảnh | Vị trí khay và bóng lúc bắt đầu |
| Card đồ họa cho simulator | Card dùng để vẽ cảnh 3D và camera |
| Gốc góc khớp của dataset | Để *Gốc chuẩn (0°)*, trừ khi dataset được thu bằng tay Leader với gốc riêng của máy này |
| Cài đặt khác | CPU/GPU, FPS, số bước action, hệ số làm mượt |

Model tự train đi theo đúng những gì nó học, không tự về tư thế nghỉ sau mỗi bóng như GLF-ACT.
Biểu đồ so sánh góc khớp model yêu cầu và góc khớp thật nằm ở tab **Monitor** bên dưới simulator.

## 5. Thu dataset trong mô phỏng

Trang chính → **Thu thập dữ liệu** → tab **Thu dữ liệu**. Tay ảo tự gắp–thả theo toạ độ cảnh, bạn chỉ cần bấm ghi.

1. **Vị trí vật trong cảnh 3D** (không bắt buộc): chọn bố trí đã lưu, hoặc đặt tên rồi bấm **Mở 3D để sắp xếp vật**,
   kéo bóng và khay bằng chuột trái, bấm **Lưu bố trí** rồi **Về SkyNex**.
2. **Thiết lập dataset**: tạo dataset mới hoặc ghi tiếp dataset có sẵn; điền mô tả task, số episode, FPS (thường 30),
   thời gian mỗi episode và thời gian chuẩn bị.
3. Bấm **Mở simulator**. Trên thanh nổi, bấm **Bắt đầu ghi**. Các episode sau tự tiếp tục cho đến đủ số lượng.

| Nút trên thanh nổi | Phím | Tác dụng |
|---|---|---|
| Bắt đầu ghi | Space | Ghi episode đầu tiên |
| Lưu episode | → | Lưu episode đang ghi |
| Ghi lại | ← | Bỏ episode vừa ghi và ghi lại |
| Tạm dừng | P | Tạm dừng ghi |
| Kết thúc | Esc | Kết thúc phiên và lưu dataset |

Nếu tay gắp trượt, SkyNex tạm dừng ghi thay vì lưu episode hỏng. Xem lại cảnh rồi bấm **Ghi lại**.

## 6. Xem lại và upload dataset

**Thu thập dữ liệu** → tab **Dataset & Upload** → chọn dataset bên trái:

- **Xem trước**: xem video từng episode, tick các episode lỗi rồi tạo dataset mới không có chúng. Dataset gốc giữ nguyên.
- **Thu tiếp**: ghi thêm episode vào dataset này.
- **Gộp dataset**: gộp các dataset cùng FPS và cùng camera thành một dataset mới.
- **Upload lên Hugging Face**: kiểm tra tên repo rồi upload. Bị ngắt giữa chừng thì lần sau làm tiếp từ chỗ dừng.
  Cần đăng nhập 🤗 bằng token có quyền *Write* (huggingface.co → Settings → Access Tokens).

## 7. Cập nhật

1. Đóng simulator và cửa sổ SkyNex.
2. Bấm đúp **`Cap_nhat_SkyNex.cmd`**.

File này tự xem trên GitHub có bản mới không, tải về đúng thư mục đang dùng và cài thêm thư viện nếu cần.
Không phải `git clone` lại; dùng được cho cả bản tải bằng Git và bản tải ZIP.

- Model, dataset, calibration, bố trí cảnh và cài đặt của bạn **không bị đụng tới**.
- Nếu bạn đã sửa file chương trình: với bản Git, SkyNex hỏi trước rồi cất vào `git stash`;
  với bản ZIP, file cũ được chép vào thư mục `cap_nhat_sao_luu`.
- Cập nhật xong, mở lại SkyNex rồi bấm **Ctrl+F5** trong trình duyệt.

> Thư mục tải về trước khi có file `Cap_nhat_SkyNex.cmd`: chạy `git pull` một lần (hoặc tải ZIP mới), từ đó về sau dùng file này.

## 8. Khi gặp lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| Thiếu `VCRUNTIME140.dll` / `MSVCP140.dll` | Cài *Microsoft Visual C++ Redistributable 2015–2022 (x64)* |
| “Khong tim thay moi truong Python” | Chưa cài xong: chạy lại `Cai_dat_SkyNex.cmd` |
| “Cổng 8766 đang được sử dụng” | SkyNex đang mở ở cửa sổ khác; dùng cửa sổ đó hoặc đóng nó đi |
| Có card NVIDIA mà lúc cài báo `CUDA: False` | Cập nhật driver NVIDIA |
| Simulator chậm | Chọn GPU rời ở mục *Card đồ họa cho simulator*; đóng bớt chương trình khác |
| GLF-ACT báo không thấy bóng hoặc lỗ | Bấm **Reset & chạy lại** để đưa vật về chỗ ban đầu; bóng và khay phải nằm trong hình camera Top |
| GLF-ACT báo chưa nạp model YOLO | Kiểm tra hai file `lamp.pt`, `hole.pt` trong `models\builtin\yolo`; thiếu thì tải lại mã nguồn |
| Giao diện vẫn như bản cũ sau khi cập nhật | Đóng hẳn SkyNex, mở lại rồi bấm Ctrl+F5 |

Nhật ký lỗi nằm trong `studio_data_windows`: `simulator_launch.log` (simulator) và `inference_worker.log` (model).

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `Cai_dat_SkyNex.cmd`, `Mo_SkyNex_Windows.cmd`, `Cap_nhat_SkyNex.cmd` | Cài đặt, mở, cập nhật |
| `Dong_goi_SkyNex.cmd` | Đóng gói cả môi trường Python để mang sang máy không có mạng, xem [HUONG_DAN_CHUYEN_MAY.md](HUONG_DAN_CHUYEN_MAY.md) |
| `models/builtin/` | GLF-ACT và hai model YOLO đi kèm |
| `studio_server.py`, `*.html`, `*.js` | Server và giao diện web |
| `sim_*.py`, `collect_*.py`, `stimulate/` | Simulator MuJoCo, GLF-ACT, thu dữ liệu |
| `inference_worker.py`, `policy_runtime.py`, `rollout_bridge.py` | Chạy model LeRobot |
| `tests/` | Kiểm thử: `.venv-windows\Scripts\python.exe -m unittest discover` |
| `studio_data_windows/` | Dữ liệu riêng của từng máy, không đưa lên GitHub |

Hai model YOLO được train bằng [Ultralytics](https://ultralytics.com/license) (giấy phép AGPL-3.0).
