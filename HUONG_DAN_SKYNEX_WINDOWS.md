# SkyNex chạy trực tiếp trên Windows — bản thử nghiệm

Chạy `Mo_SkyNex_Windows.cmd` trong thư mục dự án. Ứng dụng mở tại
`http://127.0.0.1:8766`. Đóng ứng dụng bằng Ctrl+C trong cửa sổ chạy.
Phiên bản này dùng `.venv-windows`. Đây là môi trường
đã cài trên máy hiện tại, chưa phải bộ cài để phân phối cho máy khác.

Ứng dụng dùng danh sách model, hồ sơ calibration và cổng trong
`studio_data_windows`. Model được tham chiếu ở vị trí lưu hiện tại, không sao
chép weights. Xóa model khỏi thư viện chỉ xóa tham chiếu, không xóa file model.
Không xóa `studio_data` nếu vẫn cần model đang nằm ở vị trí đó.

Các file calibration được sao chép từ hồ sơ của cùng robot; vẫn phải kiểm tra
khớp với dữ liệu trên motor khi robot được kết nối. Bản Windows sẽ tìm cổng COM
trực tiếp theo nhận dạng USB. Chưa kiểm thử với robot thật hoặc chạy model trên
Windows. Giữ sẵn cách dừng robot và xác nhận đúng camera, đơn vị khớp trước khi
thử phần cứng.

Môi trường Windows hiện tại dùng Python 3.12, LeRobot 0.7, rustypot 1.13.1,
PyTorch 2.13 CUDA 13.0 và torchvision 0.28.
Đã kiểm tra GPU được PyTorch nhận diện, chưa đánh giá inference hay tốc độ.
