"""Vietnamese texts of the simulator window.

The simulator (collect_ui.py, collect_toolbar_entry.py, sim_yolo_vision.py) is written in English. When SkyNex opens it
with SKYNEX_LANGUAGE=vi, install() translates every text on its way to Tk, so the simulator code itself stays unchanged.
Code that reads a text back (cget, StringVar.get) still gets the English original: the web panel translates it itself.
"""
import re

EXACT = {
    # window and tabs
    'SO-101 sim  -  teleoperation data collection': 'SkyNex · Thu dữ liệu trong mô phỏng SO-101',
    '1  Leader': '1  Leader', '2  Record': '2  Ghi', '3  Mapping': '3  Ánh xạ', '4  Scene': '4  Cảnh', 'Log': 'Nhật ký',
    # leader tab
    'Serial port': 'Cổng serial', 'Refresh': 'Làm mới', 'Leader id': 'Leader id', 'Connect': 'Kết nối',
    'Disconnect': 'Ngắt kết nối', 'Calibrate ...': 'Hiệu chuẩn…', 'not connected': 'chưa kết nối',
    'connecting ...': 'đang kết nối…',
    'type  fake  as port for a scripted demo leader (no hardware)':
        'gõ  fake  ở ô cổng để dùng Leader giả (không cần phần cứng)',
    'joint': 'khớp', 'leader': 'leader', 'sim target': 'mục tiêu', 'sim now': 'hiện tại',
    'deg (gripper: 0..100 leader, deg of the sim jaw)': 'độ (tay gắp: leader 0..100, sim theo độ mở ngàm)',
    'calibrated, streaming': 'đã hiệu chuẩn, đang nhận dữ liệu', 'no data (check cable)': 'không có dữ liệu (kiểm tra cáp)',
    'NOT calibrated - click Calibrate ...': 'CHƯA hiệu chuẩn - bấm Hiệu chuẩn…',
    'Virtual leader · scene coordinates': 'Leader giả lập · theo tọa độ cảnh',
    'Virtual leader · top camera': 'Leader giả lập · theo camera Top',
    # record tab
    'Dataset repo id': 'Tên dataset', 'Local folder': 'Thư mục lưu', 'Task': 'Mô tả task', 'episodes': 'số episode',
    'episode s': 'giây/episode', 'reset s': 'giây chuẩn bị',
    'put the lamps back into the black tray during the reset period': 'đưa đèn về khay đen trong lúc chuẩn bị',
    'push to the Hugging Face hub when the session ends': 'upload lên Hugging Face khi kết thúc phiên',
    'Start session  (Space)': 'Bắt đầu phiên  (Space)', 'Save && next  (Right)': 'Lưu && tiếp  (→)',
    'Re-record  (Left)': 'Ghi lại  (←)', 'Pause  (P)': 'Tạm dừng  (P)', 'Resume  (P)': 'Tiếp tục  (P)',
    'Stop session  (Esc)': 'Kết thúc phiên  (Esc)',
    # mapping tab
    'sim joint = sign x leader + offset.  Identity is right for the so101_new_calib URDF with a LeRobot-calibrated '
    'leader.  If the sim arm moves the wrong way or is shifted, fix it here (gripper offset is in %).':
        'khớp sim = chiều x leader + độ lệch.  Mặc định đúng với URDF so101_new_calib và Leader đã hiệu chuẩn bằng '
        'LeRobot.  Nếu tay sim chạy ngược hoặc bị lệch thì sửa ở đây (độ lệch tay gắp tính theo %).',
    'invert': 'đảo chiều', 'Apply + save': 'Áp dụng + lưu', 'Match rest poses': 'Khớp tư thế nghỉ', 'Identity': 'Mặc định',
    "'Match rest poses': put the LEADER in the pose the sim arm has at start (rest / folded) and click it - the "
    'arm joint offsets are set so both agree.':
        "'Khớp tư thế nghỉ': đặt LEADER giống tư thế lúc mở của tay sim (gập gọn) rồi bấm - độ lệch các khớp được tính để "
        'hai tay trùng nhau.',
    # scene tab
    'View': 'Hiển thị', 'working range (floor rings)': 'tầm với (vòng trên sàn)', 'collision shapes': 'khối va chạm',
    'contact points': 'điểm tiếp xúc', 'pinch site': 'điểm kẹp', 'Reset camera': 'Đặt lại góc nhìn',
    '(these only change the 3D window, not the recorded cameras)': '(chỉ đổi cửa sổ 3D, không đổi camera được ghi)',
    'Tray centres (m)': 'Tâm khay (m)', 'black (left)': 'đen (trái)', 'brown (right)': 'nâu (phải)', 'Apply': 'Áp dụng',
    'Put lamps back in the black tray': 'Đưa đèn về khay đen', 'Rebuild scene (hard reset)': 'Dựng lại cảnh từ đầu',
    'Tip: drag lamps / trays with the mouse between episodes (not while recording) to get varied demos.  '
    'The recorded cameras stay where they were created - rebuild the scene after moving the trays a lot.':
        'Mẹo: giữa các episode (không phải lúc đang ghi), kéo đèn / khay bằng chuột để dữ liệu đa dạng hơn.  '
        'Camera được ghi đứng yên tại chỗ lúc tạo - dời khay nhiều thì nên dựng lại cảnh.',
    # calibration dialog
    'Calibrate leader arm': 'Hiệu chuẩn tay Leader', 'Preparing ...': 'Đang chuẩn bị…', 'position': 'vị trí',
    'Set middle position': 'Đặt vị trí giữa', 'Finish': 'Kết thúc', 'Close': 'Đóng', 'Cancel': 'Huỷ',
    "Step 1 / 2\n\nMove every joint of the LEADER to the middle of its range of motion (arm bent in an 'L', "
    'gripper half open, wrist straight), hold it there, then click the button.':
        'Bước 1 / 2\n\nĐưa mọi khớp của LEADER về giữa tầm quay (tay gập hình chữ L, tay gắp mở một nửa, cổ tay thẳng), '
        'giữ yên rồi bấm nút.',
    'Step 2 / 2\n\nMove every joint (except wrist roll) slowly through its ENTIRE range of motion, one after the '
    "other, up to both ends.  The table shows the recorded minimum / maximum.  Click 'Finish' when all joints "
    'have been moved.':
        'Bước 2 / 2\n\nLần lượt xoay chậm từng khớp (trừ wrist roll) HẾT tầm về cả hai phía.  Bảng hiện min / max đã ghi.  '
        "Khi mọi khớp đã chạy hết tầm, bấm 'Kết thúc'.",
    'Calibration saved.  You can close this window.': 'Đã lưu hiệu chuẩn.  Có thể đóng cửa sổ này.',
    # banner over the 3D view
    'saving ...': 'đang lưu…', 'no leader connected  -  Leader tab': 'chưa kết nối Leader  -  xem tab Leader',
    'teleoperation (not recording)   -   Space = start session': 'đang điều khiển (chưa ghi)   -   Space = bắt đầu phiên',
    # closing
    'Stop session': 'Kết thúc phiên', 'Quit': 'Thoát',
    'A recording session is running.\n\nSave the unfinished episode and quit?\n\nYes = save   No = discard it   Cancel = stay':
        'Đang có phiên thu.\n\nLưu episode dở dang rồi thoát?\n\nYes = lưu   No = bỏ   Cancel = ở lại',
    # gripper camera
    'Gripper camera · preview': 'Camera ngàm · chỉ xem', 'No lamp detected': 'Không thấy đèn',
    # YOLO
    'YOLO - Top   |   Lamp / Hole': 'YOLO - Top   |   Đèn / Hốc', 'YOLO on Top': 'Bật YOLO trên camera Top',
    'Top camera | Preview only': 'Camera Top | chỉ để xem', 'Load / change .pt': 'Nạp / đổi file .pt', 'Not loaded': 'Chưa nạp',
    'Loading...': 'Đang nạp…', 'Load failed': 'Nạp lỗi', 'Halogen': 'Đèn', 'Hole': 'Hốc',
    'Top camera is not available.': 'Chưa có hình camera Top.', 'Choose YOLO .pt model': 'Chọn model YOLO .pt',
    'Rotate 180°': 'Xoay 180°',
    # toolbars
    'SkyNex · Collect': 'SkyNex · Thu dữ liệu', 'SkyNex · Scene setup': 'SkyNex · Bố trí cảnh',
    'Drag lamps or trays with the left mouse button · right-drag to rotate the view\n'
    'Place trays before lamps. Recording is disabled in this mode.':
        'Giữ chuột trái trên đèn hoặc khay rồi kéo để di chuyển · chuột phải xoay góc nhìn\n'
        'Nên đặt khay trước rồi mới đặt đèn. Không ghi dữ liệu ở chế độ này.',
    'Save layout': 'Lưu bố trí', 'Save layout…': 'Lưu bố trí…', 'Lamps to black tray': 'Đèn về khay đen',
    'Reset lamps': 'Đèn về lúc mở', '← Back to SkyNex': '← Về SkyNex',
    'All lamps returned to the black tray': 'Mọi đèn đã về khay đen',
    'Lamps returned to the black tray': 'Đèn đã về khay đen',
    'Lamps returned to their opening positions': 'Đèn đã về vị trí lúc mở',
    'Unsaved changes · click Save layout': 'Có thay đổi chưa lưu · bấm Lưu bố trí', 'No changes': 'Chưa có thay đổi',
    'Run model in simulation': 'Chạy model trong mô phỏng', '▶ Select / run model': '▶ Chọn / chạy model',
    '⏸ Pause': '⏸ Tạm dừng', '▶ Resume': '▶ Tiếp tục', '⌂ Return to rest': '⌂ Về tư thế nghỉ', 'Reset scene': 'Reset cảnh',
    '📌 Pin positions': '📌 Giữ vị trí này', '↺ Restore opening layout': '↺ Bố trí lúc mở',
    'Run the model in SkyNex. Drag lamps or trays between runs.':
        'Chạy model trong SkyNex. Giữa các lần chạy có thể kéo đèn / khay.',
    'The model is controlling the arm. Closing the simulator will stop the run.\n\nClose anyway?':
        'Model đang điều khiển tay robot. Đóng simulator sẽ dừng phiên chạy.\n\nVẫn đóng?',
    'Trays and lamps restored to their opening positions': 'Khay và đèn đã về như lúc mở simulator',
    '📌 Pinned · scene reset returns lamps here': '📌 Đã ghim · reset cảnh sẽ đưa đèn về đây',
    'Model paused · arm holding position': 'Model tạm dừng · tay giữ nguyên vị trí',
    'Stopping and returning to rest': 'Đang dừng và về tư thế nghỉ',
    'SkyNex connected · loading model / waiting for camera…': 'Đã kết nối SkyNex · đang nạp model / chờ hình camera…',
    'Waiting for SkyNex to start the model': 'Đang chờ SkyNex chạy model',
    '● Start recording': '● Bắt đầu ghi', 'Save episode': 'Lưu episode', '▶ Continue recording': '▶ Tiếp tục ghi',
    'Redo': 'Ghi lại', 'Pause': 'Tạm dừng', 'Resume': 'Tiếp tục', 'Object positions:': 'Vị trí vật:',
    'Virtual leader · automated pick and place': 'Leader giả lập · tự động gắp và đặt',
    'Automatic pick and place stopped · check scene and log': 'Gắp tự động đã dừng · kiểm tra cảnh và nhật ký',
    'Ready to record': 'Sẵn sàng ghi', 'Leader not connected': 'Chưa kết nối Leader', 'Saving dataset…': 'Đang lưu dataset…',
    'Dataset save failed · check simulator log': 'Lưu dataset bị lỗi · xem nhật ký simulator',
    'Dataset save failed. Check the simulator log before closing.':
        'Lưu dataset bị lỗi. Hãy xem nhật ký simulator trước khi đóng.',
    'SkyNex opened · confirm upload in browser': 'Đã mở SkyNex · xác nhận upload trong trình duyệt',
    'Select Continue recording to resume': 'Bấm Tiếp tục ghi để ghi tiếp',
    'Moved lamps remain for the next episode · select Pin positions to keep them, or Reset scene to return them to the black tray':
        'Đèn vừa dời giữ nguyên cho episode sau · bấm Giữ vị trí này để giữ lâu dài, hoặc Reset cảnh để về khay đen',
    'Moved lamps remain for the first episode · select Pin positions to keep them':
        'Đèn vừa dời giữ nguyên cho episode đầu · bấm Giữ vị trí này để giữ lâu dài',
    '📌 Pinned · future episodes start with the lamps here (use Reset scene to unpin)':
        '📌 Đã ghim · các episode sau bắt đầu với đèn ở đây (Reset cảnh để bỏ ghim)',
    'Pin lamp positions for future resets.': 'Ghim vị trí đèn cho các lần reset sau.',
    'Restore both trays and lamps to their opening positions': 'Đưa hai khay và đèn về vị trí lúc mở simulator',
    'Save current positions as a named layout': 'Lưu vị trí hiện tại thành một bố trí có tên', 'Layout name:': 'Tên bố trí:',
    # GLF-ACT window
    'Ready': 'Sẵn sàng',
    'All lamps are in the holes': 'Đã đặt hết bóng vào lỗ', 'Run time is over': 'Đã hết thời gian chạy',
    'Reset & rerun': 'Reset & chạy lại',
    'Scene restored · the model is still paused': 'Cảnh đã về ban đầu · model vẫn đang tạm dừng',
    'Paused': 'Đã tạm dừng',
    'Picking and placing': 'Đang gắp và đặt',
    'Returning to rest': 'Đang về tư thế nghỉ',
    'Returning to rest before reset...': 'Đang về tư thế nghỉ trước khi reset…',
    'Trays and lamps restored': 'Khay và đèn đã về vị trí ban đầu',
    'Could not reach rest pose; scene not reset': 'Không về được tư thế nghỉ; chưa reset cảnh',
    'Incomplete · check scene': 'Chưa hoàn tất · kiểm tra cảnh',
    'Load the Halogen and Hole YOLO models (YOLO · Top) first': 'Hãy nạp model YOLO Halogen và Hole (YOLO · Top) trước',
    'Loading YOLO models...': 'Đang nạp model YOLO…',
    'Take the lamp out of the gripper first': 'Hãy lấy bóng ra khỏi tay gắp trước',
    'No image from the top camera': 'Không có hình từ camera Top',
    'YOLO did not answer': 'YOLO không phản hồi',
    'The top camera sees no hole': 'Camera Top không thấy hole nào',
    'The top camera sees no lamp': 'Camera Top không thấy bóng halogen nào',
    'There is no free hole left': 'Không còn hole trống',
    'Overview': 'Tổng quan',
    'Record': 'Ghi',
    'Mapping': 'Ánh xạ',
    'Scene': 'Cảnh',
    'Robot overview': 'Tổng quan robot',
    'Live joint positions and scene settings': 'Vị trí khớp trực tiếp và cài đặt cảnh',
    'CONTROLLER': 'BỘ ĐIỀU KHIỂN',
    'JOINT TELEMETRY': 'DỮ LIỆU KHỚP',
    'Joint': 'Khớp',
    'Target': 'Mục tiêu',
    'Actual': 'Thực tế',
    'Joint angles in degrees  •  gripper leader: 0–100': 'Góc khớp tính bằng độ  •  tay gắp của leader: 0–100',
    'SkyNex | Pick & Place Simulator': 'SkyNex | Simulator gắp và đặt',
    'SIM CONTROL': 'ĐIỀU KHIỂN SIM',
    '▶  Run': '▶  Chạy',
    '⏸  Pause': '⏸  Tạm dừng',
    '↺  Reset scene': '↺  Reset cảnh',
    'Return to rest': 'Về tư thế nghỉ',
    'Back to SkyNex': 'Về SkyNex',
    'pinned (unsaved)': 'đã ghim (chưa lưu)', 'pinned positions': 'vị trí đã ghim', 'black tray': 'khay đen',
    'in hole': 'đúng hốc', 'near': 'gần đúng', 'not over hole': 'chưa ở trên hốc',
}

# {a}, {b}… are the changing parts; they are looked up in EXACT / TEMPLATES too. {n} is a number.
TEMPLATES = (
    ('Lamp {a}: move closer', 'Đèn {a}: đưa ngàm lại gần hơn'),
    ('Lamp {a}: gripper width unavailable', 'Đèn {a}: không đo được độ mở ngàm'),
    ('Lamp {a}: open the gripper', 'Đèn {a}: mở ngàm rộng hơn'),
    ('Lamp {a}: centered, close gently', 'Đèn {a}: đã vào giữa, kẹp nhẹ lại'),
    ('Lamp {a} is held or moving · release it and try again', 'Đèn {a} đang bị gắp hoặc chưa nằm yên · thả xuống rồi thử lại'),
    ('Lamp {a}: {b}', 'Đèn {a}: {b}'),
    ('Right {n}mm', 'Phải {n}mm'), ('Left {n}mm', 'Trái {n}mm'), ('Up {n}mm', 'Lên {n}mm'), ('Down {n}mm', 'Xuống {n}mm'),
    ('Forward {n}mm', 'Tiến {n}mm'), ('Back {n}mm', 'Lùi {n}mm'),
    ('lamp {a} fell off the table or is too far away', 'đèn {a} đã rơi khỏi bàn hoặc ra quá xa'),
    ('place lamp: hole offset {a} mm · tilt {b}° · height {c} mm  ->  {d}', 'đặt đèn: lệch hốc {a} mm · nghiêng {b}° · cao {c} mm  ->  {d}'),
    ('loop {a} Hz  (physics {b} ms, cams {c} ms, 3D view {d} ms){e}', 'vòng lặp {a} Hz  (vật lý {b} ms, camera {c} ms, 3D {d} ms){e}'),
    ('REC  episode {a}', 'GHI  episode {a}'),
    ('PAUSED  episode {a} s recorded   (P = resume)', 'TẠM DỪNG  episode {a} s đã ghi   (P = tiếp tục)'),
    ('RESET - reposition the scene   {a} s   (Space = skip, Left = discard last episode)',
     'CHUẨN BỊ - sắp lại cảnh   {a} s   (Space = bỏ qua, ← = bỏ episode vừa ghi)'),
    ('session finished: {a}', 'đã kết thúc phiên: {a}'),
    ('{a} episode(s) saved this session, {b} in the dataset', 'lưu {a} episode trong phiên này, dataset có {b}'),
    ('saved this session: {a}      next episode index: {b}', 'đã lưu trong phiên: {a}      episode tiếp theo số: {b}'),
    ('{a} fps  -  cameras: {b}  -  mp4 video', '{a} fps  -  camera: {b}  -  video mp4'),
    ('{a} fps  -  cameras: {b}  -  png images', '{a} fps  -  camera: {b}  -  ảnh png'),
    ('connect failed: {a}', 'kết nối lỗi: {a}'),
    ('Calibration failed:\n{a}\n\nThe previous calibration was restored.', 'Hiệu chuẩn lỗi:\n{a}\n\nĐã khôi phục hiệu chuẩn cũ.'),
    ('Save the unfinished episode ({a} s) before stopping?\n\nYes = save it     No = discard it     Cancel = keep recording',
     'Lưu episode dở dang ({a} s) trước khi kết thúc?\n\nYes = lưu     No = bỏ     Cancel = ghi tiếp'),
    ('Scene setup: {a}', 'Bố trí cảnh: {a}'),
    ('Layout "{a}" has unsaved changes.\n\nYes = save · No = discard · Cancel = stay',
     'Bố trí "{a}" chưa được lưu.\n\nYes = lưu · No = bỏ thay đổi · Cancel = ở lại'),
    ('Could not save layout: {a}', 'Không lưu được bố trí: {a}'),
    ('Saved "{a}" at {b} · select this layout in SkyNex when collecting data',
     'Đã lưu "{a}" lúc {b} · chọn bố trí này trong SkyNex khi thu dữ liệu'),
    ('Saved layout "{a}" · future episodes reset to these positions', 'Đã lưu bố trí "{a}" · các episode sau reset về vị trí này'),
    ('{a} · unsaved', '{a} · chưa lưu'),
    ('Saved {a}', 'Đã lưu {a}'),
    ('Waiting for lamp {a} to settle before pinning…', 'Đợi đèn {a} nằm yên rồi ghim…'),
    ('Could not pin positions: {a}', 'Không giữ được vị trí: {a}'),
    ('Could not send command: {a}', 'Không gửi được lệnh: {a}'),
    ('Reset failed: {a}', 'Reset bị lỗi: {a}'),
    ('Model error: {a}', 'Model gặp lỗi: {a}'),
    ('● Model {a} controlling · {b} commands/sec', '● Model {a} đang điều khiển · {b} lệnh/giây'),
    ('● Recording episode {a} · {b} frame', '● Đang ghi episode {a} · {b} frame'),
    ('Paused · episode {a}', 'Tạm dừng · episode {a}'),
    ('Preparing · episode {a} starts in {b} s', 'Chuẩn bị · episode {a} bắt đầu sau {b} s'),
    ('Finished episode {a} · select Continue recording or Redo', 'Xong episode {a} · bấm Tiếp tục ghi hoặc Ghi lại'),
    ('Finished · saved {a} episodes · ready to upload', 'Đã kết thúc · lưu {a} episode · có thể upload'),
    ('Reset to: {a} · keep moved lamps ({b})', 'Reset về: {a} · giữ đèn vừa dời ({b})'),
    ('Reset to: {a}', 'Reset về: {a}'), ('📌 {a}', '📌 {a}'),
    ('Testing {a}...', 'Đang thử {a}…'), ('Top camera | Loaded {a}', 'Camera Top | đã nạp {a}'),
    ('The top camera sees only {a} of {b} lamps', 'Camera Top chỉ thấy {a}/{b} bóng'),
    ('{a} lamp(s) could not be placed', '{a} bóng không đặt được'),
)


def _compile(source, target):
    parts = re.split(r'\{(\w)\}', source)
    pattern = ''.join((r'(?P<n>[\d.+-]+)' if p == 'n' else f'(?P<{p}>.*?)') if i % 2 else re.escape(p) for i, p in enumerate(parts))
    return re.compile(pattern + r'\Z', re.S if '\n' in source else 0), re.split(r'\{(\w)\}', target)


_PATTERNS = [_compile(*pair) for pair in TEMPLATES]


def translate(text):
    """Vietnamese version of a simulator text; unknown texts come back unchanged."""
    if not isinstance(text, str) or not text.strip():
        return text
    if text in EXACT:
        return EXACT[text]
    for pattern, target in _PATTERNS:
        match = pattern.match(text)
        if match:
            return ''.join(translate(match[p]) if i % 2 else p for i, p in enumerate(target))
    if '\n' in text:
        return '\n'.join(map(translate, text.split('\n')))
    if ' · ' in text:
        return ' · '.join(map(translate, text.split(' · ')))
    return text


def install():
    """Translate texts where they enter Tk: widget options, canvas items, variables, titles and dialogs."""
    import tkinter as tk
    from tkinter import commondialog, ttk

    options, cget = tk.Misc._options, tk.Misc.cget

    def translated_options(self, cnf, kw=None):
        merged = tk._cnfmerge((cnf, kw)) if kw else tk._cnfmerge(cnf)
        text = merged.get('text')
        if isinstance(text, str):
            shown = translate(text)
            if shown != text:
                merged = {**merged, 'text': shown}
            self._english_text = (shown, text)
        return options(self, merged)

    def english_cget(self, key):
        value = cget(self, key)
        shown, text = getattr(self, '_english_text', (None, None))
        return text if key == 'text' and shown is not None and str(value) == shown else value

    tk.Misc._options = translated_options
    tk.Misc.cget = tk.Misc.__getitem__ = english_cget

    var_set, var_get = tk.StringVar.set, tk.StringVar.get

    def set_translated(self, value):
        shown = translate(value)
        self._english_value = (shown, value)
        var_set(self, shown)

    def get_english(self):
        value = var_get(self)
        shown, text = getattr(self, '_english_value', (None, None))
        return text if value == shown and isinstance(text, str) else value

    tk.StringVar.set = tk.StringVar.initialize = set_translated
    tk.StringVar.get = get_english

    wm_title = tk.Wm.wm_title
    tk.Wm.wm_title = tk.Wm.title = lambda self, string=None: wm_title(self, translate(string))

    def with_text(method):
        def call(self, target, option=None, **kw):
            if 'text' in kw:
                kw['text'] = translate(kw['text'])
            return method(self, target, option, **kw)
        return call

    ttk.Treeview.heading = with_text(ttk.Treeview.heading)
    ttk.Notebook.tab = with_text(ttk.Notebook.tab)
    add = ttk.Notebook.add

    def add_translated(self, child, **kw):
        if 'text' in kw:
            kw['text'] = translate(kw['text'])
        return add(self, child, **kw)

    ttk.Notebook.add = add_translated

    show = commondialog.Dialog.show

    def show_translated(self, **kw):
        for key in ('title', 'message'):
            if key in self.options:
                self.options[key] = translate(self.options[key])
        return show(self, **kw)

    commondialog.Dialog.show = show_translated
