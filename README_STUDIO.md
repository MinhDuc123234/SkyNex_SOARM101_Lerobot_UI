# SkyNex trên Windows

SkyNex là ứng dụng web cục bộ để quản lý model, thiết lập camera và vận hành
robot SO-101 thông qua LeRobot. Bản hiện tại chạy trực tiếp bằng Python trên
Windows, nhận cổng COM theo nhận dạng thiết bị USB.

## Mở trên máy hiện tại

Nhấp đúp `Mo_SkyNex_Windows.cmd` hoặc chạy lệnh này trong PowerShell tại thư mục
dự án. Giao diện mở tại `http://127.0.0.1:8766`; nhấn Ctrl+C trong cửa sổ chạy
để dừng. `.venv-windows` là môi trường đã chuẩn bị cho máy hiện tại.

## Dữ liệu và model

Ứng dụng lưu thư viện, cấu hình cổng và hồ sơ calibration trong
`studio_data_windows`. Model import được tham chiếu tại vị trí hiện tại; xóa
khỏi thư viện không xóa file. Model tải qua ứng dụng nằm trong thư mục dữ liệu.
File calibration chỉ dùng cho đúng tay robot và cần đối chiếu dữ liệu motor.

Camera được chọn từ trình duyệt. Các thẻ camera trong màn chuẩn bị hiển thị tên
đầu vào của checkpoint; người dùng chọn thiết bị tương ứng cho từng thẻ. Các model yêu cầu định dạng khác,
file thiếu hoặc thư viện không tương thích có thể không chạy được. Kiểm tra file
cơ bản không chứng minh model chạy đúng hay an toàn trên robot.

## Tình trạng kiểm tra

Môi trường trên máy này đã nhận GPU NVIDIA. Các kiểm thử phần mềm dùng robot và
camera giả lập; chưa xác nhận các chức năng trên robot thật hoặc đánh giá chạy
model ở bản Windows. Chưa có bộ cài để phân phối cho máy khác. Xem
`HUONG_DAN_CHUYEN_MAY.md` trước khi chuyển sang máy mới.

Các bài kiểm thử được lưu trong `tests`. Từ thư mục dự án, có thể chạy kiểm thử
Python bằng `.venv-windows\Scripts\python.exe -m unittest discover`.
