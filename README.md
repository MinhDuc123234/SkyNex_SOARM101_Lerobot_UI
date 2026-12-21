# SkyNex · SO-101 + LeRobot

SkyNex là giao diện web chạy trên máy Windows để làm việc với tay robot SO-101 qua LeRobot:

- thu dữ liệu (dataset) bằng tay **Leader** thật điều khiển một tay **Follower ảo** trong simulator MuJoCo (hoặc robot thật);
- xem lại, gộp, dọn và upload dataset lên Hugging Face;
- chạy model, chia làm hai loại: model cho **robot thật** và model cho **mô phỏng (sim)**.

Tài liệu này hướng dẫn **thu thập dữ liệu trong sim** từ đầu đến khi upload.
Muốn chuyển SkyNex sang máy khác, xem [HUONG_DAN_CHUYEN_MAY.md](HUONG_DAN_CHUYEN_MAY.md).

---

## 1. Chuẩn bị

| Cần có | Ghi chú |
|---|---|
| Máy Windows 10/11, 64-bit | Có card NVIDIA thì sim chạy mượt hơn nhiều |
| Thư mục SkyNex đầy đủ | Lấy từ gói `SkyNex_mang_di_*.zip` (có sẵn Python và thư viện) hoặc tự cài, xem [mục 8](#8-cài-từ-mã-nguồn-github) |
| Tay Leader SO-101 + cáp USB | Có thể thử trước không cần tay, xem [mục 3.4](#34-chưa-có-tay-leader) |
| Tài khoản Hugging Face | Chỉ cần khi upload dataset |

## 2. Mở SkyNex

1. Cắm tay Leader vào USB.
2. Bấm đúp **`Mo_SkyNex_Windows.cmd`**.
   - Lần đầu trên máy mới, cửa sổ đen sẽ tự sửa đường dẫn Python, chép calibration đi kèm rồi mới mở server.
3. Trình duyệt tự mở `http://127.0.0.1:8766`. Giữ cửa sổ đen mở suốt lúc làm việc; đóng nó là tắt SkyNex.
4. Góc **phải trên cùng** có nút 🤗:
   - **Đăng nhập Hugging Face** (chấm xám): bấm vào, dán token có quyền *Write* (tạo ở huggingface.co → Settings → Access Tokens), bấm Đăng nhập.
   - Đã đăng nhập thì nút hiện tên tài khoản (chấm xanh); bấm vào để xem hoặc đăng xuất.

> Nếu báo “Cổng 8766 đang được sử dụng”: SkyNex đang mở ở cửa sổ khác. Dùng cửa sổ đó, hoặc đóng nó rồi mở lại.

## 3. Calibration tay Leader (tay mới, hoặc tay 3D lệch)

Sim đọc calibration của LeRobot theo **Leader id**. Mỗi tay Leader cần calibrate **một lần**. File được lưu tại
`%HF_LEROBOT_HOME%\calibration\teleoperators\so_leader\<Leader id>.json`, mặc định
`C:\Users\<bạn>\.cache\huggingface\lerobot\...`. Calibration trong trang robot thật của SkyNex là file riêng,
không thay cho bước này.

### 3.1 Kết nối Leader trong sim

1. Mở sim như [mục 4](#4-mở-phiên-thu-trong-skynex) (có thể mở trước, chưa cần ghi).
2. Cửa sổ simulator có các tab bên phải. Vào tab **1 Leader**.
3. **Serial port**: chọn cổng COM của Leader. Không thấy cổng thì bấm **Refresh**. Có thể xem cổng trong Device Manager → Ports.
4. **Leader id**: tên file calibration, ví dụ `my_leader`. Mỗi tay dùng một tên riêng và giữ nguyên tên đó cho các lần sau.
5. Bấm **Connect**. Dòng trạng thái báo đã kết nối và tay 3D bắt đầu đi theo tay Leader.

### 3.2 Calibrate (tay mới, hoặc báo chưa calibrate)

Bấm **Calibrate ...**, cửa sổ *Calibrate leader arm* hiện ra:

1. **Bước 1/2:** đưa **mọi khớp** của Leader về **giữa** tầm quay: cánh tay gập hình chữ L, gripper mở một nửa, cổ tay thẳng. Giữ yên rồi bấm **Set middle position**.
2. **Bước 2/2:** lần lượt xoay **từng khớp** (trừ wrist roll) **chậm** hết tầm về **cả hai phía**. Bảng hiện min / max đã ghi. Khi khớp nào cũng đã chạy hết tầm, bấm **Finish**.
3. Hiện *Calibration saved* là xong, đóng cửa sổ. Nếu báo lỗi “did not move”, khớp đó chưa được xoay: làm lại.
   Khi lỗi, calibration cũ được giữ nguyên.

### 3.3 Khớp tư thế tay 3D với tay thật

Nếu tay 3D cong, lệch hoặc ngược chiều so với tay Leader:

1. Đặt tay Leader ở **tư thế nghỉ** (rest pose, gập gọn như lúc cất).
2. Tab **3 Mapping** → bấm **Match rest poses** → **Apply + save**.
3. Khớp nào chạy ngược chiều thì tích **invert** ở khớp đó → **Apply + save**.
   **Identity** đưa về mặc định.

Mapping được lưu trong `stimulate\stimulate\collect_ui_settings.json` và dùng lại cho các lần sau.

### 3.4 Chưa có tay Leader

Ở ô Serial port gõ `fake` rồi Connect. Một “Leader giả” sẽ tự chuyển động để thử toàn bộ giao diện.
Dữ liệu ghi kiểu này chỉ để thử, không dùng để train.

## 4. Mở phiên thu trong SkyNex

Trang chính → **Collect Data** → tab **Thu dữ liệu**.

**01 · Chọn chế độ thu thập:** chọn **Simulator** (Leader thật hoặc giả → Follower ảo).

**02 · Vị trí vật trong cảnh 3D** (không bắt buộc):
- **Bố trí dùng khi thu dữ liệu**: chọn một bố trí đã lưu (vị trí khay và đèn), hoặc để mặc định.
  Hình nhìn từ trên xuống cho thấy vị trí.
- Muốn tạo bố trí mới: gõ **Tên bố trí để lưu** → **Mở 3D để sắp xếp vật**. Trong 3D:
  - giữ chuột trái trên đèn hoặc khay rồi kéo để di chuyển; chuột phải để xoay góc nhìn;
  - **💾 Lưu bố trí**: lưu lại;
  - **Đèn về khay đen** / **Đèn về lúc mở**: xếp lại đèn;
  - **← Về SkyNex**: quay lại; nếu chưa lưu, sim sẽ hỏi.
- **Làm mới** / **Xoá**: cập nhật danh sách / xoá bố trí đang chọn.

**03 · Thiết lập dataset:**
- **Tạo dataset mới**: đặt **Tên dataset**, ví dụ `halogen_sim_01`.
  **Dùng dataset có sẵn**: chọn dataset trong máy để ghi **tiếp** vào cuối.
- **Mô tả task**: câu mô tả việc cần làm, ví dụ *“Pick the lamp and place it in the brown tray”*. Câu này được ghi vào dataset và dùng khi train.
- **Số episode**, **FPS** (thường 30), **Thời gian mỗi episode (giây)**, **Thời gian chuẩn bị (giây)** (khoảng nghỉ giữa hai episode để xếp lại cảnh).
- **Card đồ họa cho simulator**: chọn *GPU rời (NVIDIA)* nếu có (nhanh); *CPU · đồ họa tích hợp* để tiết kiệm pin.
- **Thư mục lưu local**: để trống thì lưu vào thư mục LeRobot mặc định.

**04 · Mở phiên thu:** bấm **Mở simulator**. Sau vài giây, cửa sổ MuJoCo mở cùng một **thanh công cụ SkyNex** luôn nằm trên cùng.
Kết nối Leader như [mục 3.1](#31-kết-nối-leader-trong-sim) nếu chưa kết nối.

## 5. Ghi dữ liệu trong sim

### Thanh công cụ, hàng 1: ghi episode

| Nút | Phím | Tác dụng |
|---|---|---|
| **● Bắt đầu ghi** | Space | Bắt đầu phiên, ghi episode đầu tiên |
| **Lưu episode** | → | Lưu episode đang ghi, sang bước chuẩn bị |
| **▶ Tiếp tục ghi** | | Sau khi lưu: bắt đầu episode tiếp theo (đếm ngược theo *Thời gian chuẩn bị*) |
| **Ghi lại** | ← | Bỏ episode vừa ghi và ghi lại |
| **Reset cảnh** | | Đưa **mọi** đèn về khay đen, ở chỗ khay đen đang đặt. Các lần reset sau cũng về khay đen |
| **Tạm dừng / Tiếp tục** | P | Dừng hoặc tiếp tục ghi |
| **Kết thúc** | Esc | Kết thúc phiên, ghi xong dataset |
| **← Về SkyNex** | | Kết thúc (nếu đang thu), lưu, đóng sim và quay về **đúng tab SkyNex đang mở** |
| **Upload HF** | | Mở trang dataset trong SkyNex để xem lại và xác nhận upload |

Thanh trạng thái cho biết đang ở đâu, ví dụ *Đang ghi episode 3/20* hoặc *Xong episode 3/20 · bấm “Tiếp tục ghi” hoặc “Ghi lại”*.

### Thanh công cụ, hàng 2: Vị trí vật

Giữa hai episode (lúc **chưa ghi** hoặc **đang chuẩn bị**) có thể kéo đèn và khay bằng chuột trái để đổi vị trí cho episode sau:

| Nút | Tác dụng |
|---|---|
| **📌 Giữ vị trí này** | Ghim vị trí hiện tại của đèn. Các lần reset sau sẽ đưa đèn về đúng chỗ này. Không ghim được khi có đèn đang lơ lửng hoặc đang rơi |
| **↺ Bố trí lúc mở** | Đưa khay đen, khay nâu và đèn về đúng vị trí lúc mở sim |
| **💾 Lưu bố trí…** | Lưu vị trí hiện tại thành một bố trí có tên, chọn lại được ở mục 02 cho lần thu sau |

### Một vòng thu điển hình

1. Bấm **● Bắt đầu ghi**. Đợi đếm ngược, rồi dùng tay Leader điều khiển tay ảo gắp đèn và đặt vào khay nâu.
   Khi gắp được, dưới sàn hiện vùng chiếu xuống khay để đặt cho đúng.
2. Làm xong: bấm **Lưu episode** (→). Làm hỏng: bấm **Ghi lại** (←).
3. Lúc chuẩn bị, đèn tự về khay đen (hoặc về chỗ đã ghim). Muốn đổi vị trí thì kéo vật rồi bấm 📌.
4. Bấm **▶ Tiếp tục ghi** cho episode sau. Lặp lại đến đủ số episode.
5. Bấm **Kết thúc** (Esc) hoặc **← Về SkyNex**. Đợi chữ *Đã kết thúc · lưu N episode*.

Mẹo:
- Thao tác đều tay. Episode nên có đủ ba pha: tiếp cận → gắp → đặt rồi rút tay ra.
- Đổi vị trí vật thường xuyên để model không học thuộc một chỗ.
- Sim chạy chậm thì chọn GPU rời ở mục 03, hoặc đóng bớt chương trình khác.

## 6. Xem lại, thu tiếp và upload

Collect Data → tab **Dataset & Upload**, chọn dataset ở danh sách:

- **Xem trước**: xem video từng episode, đánh dấu và xoá episode hỏng.
- **● Thu tiếp**: quay về tab Thu dữ liệu, chọn sẵn dataset này để ghi thêm episode.
- **Gộp dataset**: gộp nhiều dataset cùng cấu trúc thành một.
- **Upload lên Hugging Face →** (nút trên đầu): xem lại tên repo và tài khoản rồi **xác nhận** upload.
  Upload bị ngắt giữa chừng thì lần sau sẽ chạy tiếp. Phải đăng nhập 🤗 ở góc phải trên trước.

## 7. Chạy model

Trang chính → khu vực model có hai tab:

- **Model robot thật**: model chạy trên tay Follower thật (cần kết nối robot, camera và calibration robot).
- **Model mô phỏng (sim)**: bấm **Chạy trong sim** → chọn camera ảo cho từng vai (head / side / wrist), bố trí cảnh và card đồ họa → **Mở sim & chạy model**.
  SkyNex tự mở simulator và model điều khiển tay ảo.
  - Giữa các lần chạy có thể kéo vật trong 3D. **Reset cảnh** và **📌 Giữ vị trí này** dùng như lúc thu.

Khi thêm hoặc tải model, chọn loại *Robot thật* hoặc *Mô phỏng*. SkyNex tự đoán loại theo camera của model.
Nếu đoán sai, đổi bằng nút **Chuyển sang model …** trên thẻ model.

## 8. Cài từ mã nguồn GitHub

Repo này **không** chứa môi trường Python, model hay dataset, vì chúng quá nặng.
Cách dễ nhất là dùng gói zip tạo bằng `Dong_goi_SkyNex.cmd`, xem [HUONG_DAN_CHUYEN_MAY.md](HUONG_DAN_CHUYEN_MAY.md).
Nếu tự cài từ repo, cần Python 3.12 64-bit và [uv](https://docs.astral.sh/uv/) hoặc pip:

```bat
rem Server SkyNex
py -3.12 -m venv .venv-windows
.venv-windows\Scripts\python -m pip install -r requirements-portable.txt

rem Simulator
py -3.12 -m venv stimulate\stimulate\venv
stimulate\stimulate\venv\Scripts\python -m pip install -r stimulate\requirements-sim.txt
```

Sau đó bấm đúp `Mo_SkyNex_Windows.cmd`.
Simulator dùng `runtime\python312\python.exe` nếu có, nếu không thì dùng Python 3.12 do uv cài.
Torch bản GPU cần cài theo hướng dẫn ở pytorch.org cho đúng phiên bản CUDA.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `studio_server.py`, `*.html`, `*.js` | Server và giao diện web SkyNex |
| `collect_*.py`, `sim_*.py` | Mở simulator, thanh công cụ SkyNex, bố trí cảnh, cầu nối chạy model trong sim |
| `stimulate/stimulate/` | Cảnh MuJoCo SO-101 (`collect_ui.py`, `pick_place*.py`, mô hình `so101/`) |
| `inference_worker.py`, `policy_runtime.py`, `rollout_bridge.py` | Chạy model LeRobot (robot thật và sim) |
| `studio_data_windows/` | Dữ liệu của máy: thư viện model, calibration, bố trí cảnh (không đưa lên GitHub) |
| `portable_setup.py`, `pack_skynex.py`, `Dong_goi_SkyNex.cmd` | Đóng gói và tự sửa đường dẫn khi chuyển máy |
