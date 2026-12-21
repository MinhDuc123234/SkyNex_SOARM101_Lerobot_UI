# SkyNex · SO-101 + LeRobot

SkyNex là giao diện web chạy trên máy Windows để làm việc với tay robot SO-101 qua LeRobot:

- thu dữ liệu (dataset) bằng tay **Leader** thật điều khiển một tay **Follower ảo** trong simulator MuJoCo (hoặc robot thật);
- xem lại, gộp, dọn và upload dataset lên Hugging Face;
- chạy model, chia làm hai loại: model cho **robot thật** và model cho **mô phỏng (sim)**.

Tài liệu này hướng dẫn **cài đặt** và **thu thập dữ liệu trong sim** từ đầu đến khi upload.
Muốn chuyển SkyNex sang máy khác, xem [HUONG_DAN_CHUYEN_MAY.md](HUONG_DAN_CHUYEN_MAY.md).

---

## 1. Cài đặt

| Cần có | Ghi chú |
|---|---|
| Máy Windows 10/11, 64-bit | Có card NVIDIA thì sim chạy mượt hơn nhiều |
| ~15 GB trống trên ổ đĩa | Python, PyTorch, MuJoCo, LeRobot |
| Mạng Internet (chỉ lần cài đầu) | Tải khoảng 4–5 GB thư viện |
| Tay Leader SO-101 + cáp USB | Có thể thử trước không cần tay, xem [mục 3.4](#34-chưa-có-tay-leader) |
| Tài khoản Hugging Face | Chỉ cần khi upload dataset |

Có hai cách. Chọn **một** trong hai.

### Cách A: tải mã nguồn từ GitHub rồi cài tự động

1. Tải mã nguồn về:
   - có Git: `git clone https://github.com/MinhDuc123234/SkyNex_SOARM101_Lerobot_UI.git SkyNex`
   - không có Git: trên GitHub bấm **Code → Download ZIP**, rồi giải nén.

   Nên đặt ở đường dẫn ngắn, không dấu, ví dụ `D:\SkyNex`.
2. Bấm đúp **`Cai_dat_SkyNex.cmd`**. Script làm lần lượt:

   | Bước | Việc |
   |---|---|
   | 1 | Cài [uv](https://docs.astral.sh/uv/) (trình quản lý Python) nếu máy chưa có |
   | 2 | Tải Python 3.12 và chép một bản vào `runtime\python312` |
   | 3–4 | Tạo môi trường server `.venv-windows`: LeRobot 0.7.0, PyTorch 2.13 bản CUDA 13.0 |
   | 5 | Tạo môi trường simulator 3D `stimulate\stimulate\venv`: MuJoCo 3.17, LeRobot 0.7.1, PyTorch bản CPU |
   | 6 | Kiểm tra: in ra `server OK` và `simulator OK` |

   - Máy **không có card NVIDIA**: mở cửa sổ lệnh trong thư mục SkyNex rồi chạy `Cai_dat_SkyNex.cmd cpu`
     để tải PyTorch bản CPU, nhẹ hơn nhiều.
   - Cài lỗi giữa chừng (mất mạng, hết dung lượng): chạy lại. Các bước đã xong sẽ được bỏ qua.
3. Thấy dòng **Xong** là cài đặt hoàn tất. Mở SkyNex theo [mục 2](#2-mở-skynex).

### Cách B: dùng gói zip mang từ máy khác

Gói `SkyNex_mang_di_*.zip` tạo bằng `Dong_goi_SkyNex.cmd` đã có sẵn Python, đủ thư viện, cảnh 3D, calibration và bố trí cảnh.
Chỉ cần giải nén rồi bấm đúp `Mo_SkyNex_Windows.cmd`, không phải cài gì.
Xem [HUONG_DAN_CHUYEN_MAY.md](HUONG_DAN_CHUYEN_MAY.md).

### Nếu gặp lỗi khi cài hoặc mở

| Hiện tượng | Cách xử lý |
|---|---|
| Thiếu `VCRUNTIME140.dll` / `MSVCP140.dll` | Cài *Microsoft Visual C++ Redistributable 2015–2022 (x64)* |
| `server OK` nhưng báo `CUDA: False` | Máy chưa có driver NVIDIA đủ mới cho CUDA 13.0: cập nhật driver. Vẫn chạy được bằng CPU |
| Mở simulator báo “Không tìm thấy thành phần simulator” | Bước 5 chưa xong: chạy lại `Cai_dat_SkyNex.cmd` |
| Sim rất chậm | Collect Data → mục 03 → chọn *GPU rời (NVIDIA)*; cập nhật driver card đồ họa |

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
- **Số episode**, **FPS** (thường 30).
- **Thời gian mỗi episode (giây)**: episode tự dừng đúng sau chừng ấy giây.
  Thời gian tính theo đồng hồ thật, kể cả khi máy chậm; khi đó frame được lặp lại để video vẫn đúng tốc độ.
- **Thời gian chuẩn bị (giây)**: đếm ngược sau khi bấm **▶ Tiếp tục ghi**, trước khi episode sau bắt đầu.
  Video được encode ngay trong lúc ghi, nên lưu episode chỉ mất khoảng nửa giây và không cộng dồn vào thời gian chờ.
- **Card đồ họa cho simulator**: chọn *GPU rời (NVIDIA)* nếu có (nhanh); *CPU · đồ họa tích hợp* để tiết kiệm pin.
- **Thư mục lưu local**: để trống thì lưu vào thư mục LeRobot mặc định.

**04 · Mở phiên thu:** bấm **Mở simulator**. Sau vài giây, cửa sổ MuJoCo mở cùng một **thanh công cụ SkyNex** luôn nằm trên cùng.
Kết nối Leader như [mục 3.1](#31-kết-nối-leader-trong-sim) nếu chưa kết nối.

## 5. Ghi dữ liệu trong sim

### Thanh công cụ, hàng 1: ghi episode

| Nút | Phím | Tác dụng |
|---|---|---|
| **● Bắt đầu ghi** | Space | Bắt đầu phiên, ghi **ngay** episode đầu tiên |
| **Lưu episode** | → | Lưu episode đang ghi, sang bước chuẩn bị |
| **▶ Tiếp tục ghi** | | Xếp lại đèn rồi đếm ngược đúng *Thời gian chuẩn bị*, sau đó ghi episode tiếp theo |
| **Ghi lại** | ← | Bỏ episode vừa ghi và ghi lại |
| **Reset cảnh** | | Đưa **mọi** đèn về khay đen, ở chỗ khay đen đang đặt, và bỏ ghim. Các lần reset sau cũng về khay đen |
| **Tạm dừng / Tiếp tục** | P | Dừng hoặc tiếp tục ghi |
| **Kết thúc** | Esc | Kết thúc phiên, ghi xong dataset |
| **← Về SkyNex** | | Kết thúc (nếu đang thu), lưu, đóng sim và quay về **đúng tab SkyNex đang mở** |
| **Upload HF** | | Mở trang dataset trong SkyNex để xem lại và xác nhận upload |

Thanh trạng thái cho biết đang ở đâu, ví dụ *Đang ghi episode 3/20* hoặc *Xong episode 3/20 · bấm “Tiếp tục ghi” hoặc “Ghi lại”*.

### Thanh công cụ, hàng 2: Vị trí vật

Giữa hai episode (lúc **chưa ghi** hoặc **đang chuẩn bị**) có thể kéo đèn và khay bằng chuột trái để đổi vị trí:

- **Đèn vừa kéo giữ nguyên cho episode kế tiếp.** Khi bấm “Tiếp tục ghi”, chỉ những đèn bạn **không** kéo mới được xếp lại.
  Sang episode sau nữa, đèn đó lại về chỗ reset (khay đen hoặc chỗ đã ghim).
- Muốn giữ một vị trí cho **mọi** episode sau thì bấm **📌**.
- Kéo **khay đen** sang chỗ khác: đèn nằm trong khay đi theo khay, đèn bên ngoài đứng yên. Chỗ ghim nằm trong khay cũng đi theo khay.
- Cuối hàng 2 luôn hiện **“Reset về: …”**: *khay đen* hoặc *📌 tên chỗ ghim*, kèm các đèn vừa kéo đang được giữ.

| Nút | Tác dụng |
|---|---|
| **📌 Giữ vị trí này** | Ghim vị trí hiện tại của mọi đèn. Từ đây mọi lần reset đưa đèn về đúng chỗ này, kể cả khi dời khay. Bấm ngay sau khi thả đèn cũng được: nút tự đợi đèn nằm yên rồi mới ghim. Không ghim được đèn đang bị gripper gắp |
| **↺ Bố trí lúc mở** | Đưa khay đen, khay nâu và đèn về đúng vị trí lúc mở sim |
| **💾 Lưu bố trí…** | Ghim **và** lưu thành một bố trí có tên, chọn lại được ở mục 02 cho lần thu sau. Chỗ ghim bằng 📌 chỉ có hiệu lực đến khi đóng sim |

### Một vòng thu điển hình

1. Cầm sẵn tay Leader, bấm **● Bắt đầu ghi** (hoặc Space). Episode đầu bắt đầu ngay. Dùng tay Leader điều khiển tay ảo gắp đèn và đặt vào khay nâu.
   Khi gắp được, dưới sàn hiện vùng chiếu xuống khay để đặt cho đúng.
2. Làm xong: bấm **Lưu episode** (→). Làm hỏng: bấm **Ghi lại** (←).
3. Muốn episode sau đặt đèn ở chỗ khác thì kéo đèn tới đó. Muốn giữ chỗ đó lâu dài thì bấm 📌.
4. Bấm **▶ Tiếp tục ghi**: đèn chưa kéo về chỗ reset, đếm ngược *Thời gian chuẩn bị*, rồi ghi episode sau.
   Lặp lại đến đủ số episode.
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

## 8. Cài thủ công (khi không dùng được `Cai_dat_SkyNex.cmd`)

Các lệnh tương đương với script, chạy trong thư mục SkyNex. Cần đã cài [uv](https://docs.astral.sh/uv/):

```bat
uv python install 3.12
rem chép thư mục Python 3.12 của uv (lệnh "uv python find 3.12" cho biết đường dẫn) vào runtime\python312

rem Server SkyNex
uv venv .venv-windows --python runtime\python312\python.exe
uv pip install --python .venv-windows\Scripts\python.exe torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-windows\Scripts\python.exe -r requirements-portable.txt

rem Simulator 3D
uv venv stimulate\stimulate\venv --python runtime\python312\python.exe
uv pip install --python stimulate\stimulate\venv\Scripts\python.exe torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python stimulate\stimulate\venv\Scripts\python.exe -r stimulate\requirements-sim.txt
```

Máy không có NVIDIA thì thay `cu130` bằng `cpu` ở lệnh torch của server.
Simulator chạy bằng `runtime\python312\python.exe` với thư viện trong `stimulate\stimulate\venv`.
Nếu không có `runtime\python312`, simulator dùng Python 3.12 do uv cài.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `studio_server.py`, `*.html`, `*.js` | Server và giao diện web SkyNex |
| `collect_*.py`, `sim_*.py` | Mở simulator, thanh công cụ SkyNex, bố trí cảnh, cầu nối chạy model trong sim |
| `stimulate/stimulate/` | Cảnh MuJoCo SO-101 (`collect_ui.py`, `pick_place*.py`, mô hình `so101/`) |
| `inference_worker.py`, `policy_runtime.py`, `rollout_bridge.py` | Chạy model LeRobot (robot thật và sim) |
| `studio_data_windows/` | Dữ liệu của máy: thư viện model, calibration, bố trí cảnh (không đưa lên GitHub) |
| `Cai_dat_SkyNex.cmd`, `requirements-portable.txt`, `stimulate/requirements-sim.txt` | Cài môi trường từ mã nguồn |
| `Mo_SkyNex_Windows.cmd` | Mở SkyNex |
| `portable_setup.py`, `pack_skynex.py`, `Dong_goi_SkyNex.cmd` | Đóng gói và tự sửa đường dẫn khi chuyển máy |
