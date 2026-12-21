# Chuyển SkyNex sang máy Windows khác

Có hai cách:

- **Tải từ GitHub rồi cài:** bấm đúp `Cai_dat_SkyNex.cmd`, xem [README.md](README.md) mục 1, cách A.
  Cần mạng; không mang theo được model, dataset, calibration hay bố trí cảnh của máy cũ.
- **Gói mang đi (dưới đây):** chứa đủ để chạy mà **không cần cài gì thêm**: mã nguồn, simulator 3D (cảnh MuJoCo
  cùng môi trường Python của nó), môi trường Python của server, một bản Python 3.12, cài đặt, calibration và bố trí cảnh.

## Trên máy đang dùng: đóng gói

1. Tắt SkyNex và simulator nếu đang mở.
2. Bấm đúp **`Dong_goi_SkyNex.cmd`**. Script hỏi:
   - **Kèm model trong thư viện?** Mặc định *Có*. Chỉ kèm các model nằm trong `studio_data_windows\models` mà thư viện đang dùng.
   - **Kèm dataset LeRobot trong máy?** Mặc định *Không*, vì có thể nặng hàng chục GB.
     Dataset đã upload lên Hugging Face thì không cần kèm.
   - **Nén thành 1 file .zip?** Chọn *Không* để chép ra một thư mục, ví dụ thẳng vào ổ USB.
3. Kết quả là `SkyNex_mang_di_<ngày>.zip`, nằm cạnh thư mục SkyNex.
   Muốn đặt chỗ khác hoặc không bị hỏi:
   `Dong_goi_SkyNex.cmd --dest E:\ --models --yes`.
   Chỉ xem sẽ đóng gói những gì: `Dong_goi_SkyNex.cmd --dry-run`.

Gói luôn có:

| Phần | Ghi chú |
|---|---|
| Mã nguồn, giao diện, `studio_assets` | |
| `stimulate\` | Cảnh 3D và môi trường Python của simulator (MuJoCo, LeRobot) |
| `.venv-windows\` | Môi trường Python của server (LeRobot, PyTorch) |
| `runtime\python312\` | Bản Python 3.12 mà cả hai môi trường dựa vào |
| `studio_data_windows\` | Thư viện model, cổng COM, calibration robot thật, **bố trí cảnh** đã lưu |
| `portable_extras\lerobot_calibration\` | Calibration Leader/Follower của LeRobot (sim dùng file này theo Leader id) |

Gói không bao giờ có: `studio_data\` (bản WSL cũ), `stimulate.zip`, `__pycache__`, log, file `.bak`.
Token Hugging Face không nằm trong gói; trên máy mới cần đăng nhập lại.

## Trên máy mới

1. Giải nén vào nơi tuỳ ý, ví dụ `D:\SkyNex`. Không cần đặt đúng ổ hay đường dẫn như máy cũ.
   Nên tránh đường dẫn quá dài.
2. Bấm đúp **`SkyNex\Mo_SkyNex_Windows.cmd`**. Lần đầu, `portable_setup.py` sẽ:
   - trỏ hai môi trường Python sang `runtime\python312`, vì máy mới không có Python ở đường dẫn của máy cũ;
   - sửa các đường dẫn đã lưu, như model trong thư viện, khi thư mục hoặc tên người dùng khác máy cũ;
   - chép calibration (và dataset nếu có kèm) vào thư mục LeRobot của máy mới. File đã có trên máy mới thì không bị ghi đè.
3. Đăng nhập Hugging Face bằng nút 🤗 ở góc phải trên.
4. Cắm Leader và chọn lại cổng COM; máy mới thường đánh số cổng khác.
   Trong sim: tab **1 Leader** → chọn cổng → nhập đúng **Leader id** cũ → **Connect**.
5. Robot thật: kiểm tra lại cổng Follower, camera và calibration trong SkyNex.

## Nếu gặp lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| Báo thiếu `VCRUNTIME140.dll` / `MSVCP140.dll` | Cài *Microsoft Visual C++ Redistributable 2015–2022 (x64)* |
| Sim rất chậm | Collect Data → mục 03 → chọn *GPU rời (NVIDIA)*; cập nhật driver NVIDIA |
| Model không chạy được trên GPU | Driver NVIDIA quá cũ so với bản CUDA đi kèm PyTorch: cập nhật driver, hoặc chạy bằng CPU |
| Model trong thư viện báo không tìm thấy | Lúc đóng gói chưa kèm model: tải lại từ Hugging Face trong SkyNex |
| Tay 3D lệch so với tay thật | Calibrate lại hoặc *Match rest poses*, xem [README.md](README.md) mục 3 |

Bản Windows này mới được kiểm tra trên máy phát triển.
Lần đầu chạy trên máy khác, nên thử sim, camera và robot thật trước khi thu dữ liệu nhiều.
