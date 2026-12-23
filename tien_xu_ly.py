"""
tien_xu_ly.py - Tiền xử lý ảnh chân dung (6 bước), sau đó lưu kết quả.

- 6 bước (Báo cáo 1, Phần 1, mục 2):
  + B1 đọc, kiểm tra quy cách -> B2 ảnh xám -> B3 độ nét
  + B4 phát hiện mặt + 68 điểm mốc (dlib) -> B5 căn chỉnh theo 2 mắt (xoay + co giãn + tịnh tiến)
  + B6 lọc nền
- Tự code (xu_ly_anh.py): ảnh xám, Laplace, căn chỉnh + nội suy song tuyến tính, tô đa giác.
- Dùng thư viện: OpenCV chỉ để đọc/ghi tệp ảnh; dlib cho B4 (bản chất ghi ở docstring).
- Chạy:  python tien_xu_ly.py
"""
import os
import csv
import shutil
import numpy as np
import cv2
import dlib

import xu_ly_anh as XL

# Ngưỡng độ nét (phương sai Laplace). Chọn sau khi xem các ảnh có độ nét thấp nhất
# trong bộ dữ liệu: ảnh kém nét nhất có độ nét 23,7 mà vẫn rõ mắt, mũi, miệng, lông mày.
NGUONG_NET = 20.0

# Điểm SVM của bộ dò mặt: >= 0 là "có mặt". Khi không cửa sổ nào đạt 0, lấy cửa sổ điểm cao
# nhất trong khoảng (-1, 0) - tức còn nằm trong lề của SVM (|w.x + b| < 1), vì quy cách dữ
# liệu bảo đảm mỗi ảnh có đúng 1 khuôn mặt. Các ảnh này được đánh dấu trong log để soát bằng mắt.
NGUONG_MAT_YEU = -1.0

# Kiểm tra điểm mốc có đáng tin không: dò 68 điểm 2 lần, trên ảnh gốc và trên ảnh kéo giãn
# dọc HE_SO_KEO lần, rồi đo độ lệch trung bình giữa hai kết quả (tính theo khoảng cách hai mắt).
# Điểm mốc bám đúng mắt, mũi, miệng thì hai lần cho cùng vị trí (lệch khoảng 0,02);
# điểm mốc đặt sai thì hai lần cho hai kết quả khác hẳn nhau -> loại ảnh.
HE_SO_KEO = 1.25           # mặt dài thêm 1/4: đủ để điểm mốc đặt sai lộ rõ, bộ dò vẫn nhận ra mặt ở cả 1005 ảnh
NGUONG_LECH_MOC = 0.08     # phân bố cột lech_moc: 94% ảnh < 0,04 (trung vị 0,02); từ 0,08 trở lên điểm mốc sai thấy rõ bằng mắt

COT_NHAT_KY = ["dat", "ly_do", "do_net", "so_mat", "diem_mat", "lech_moc", "ti_le_khung", "lech_tam",
           "goc_nghieng", "he_so", "ti_le_mat", "thieu"]

_bo_do_mat = None           # bộ dò mặt dlib, nạp một lần khi cần (xem tim_diem_moc)
_bo_do_diem_moc = None          # bộ dò 68 điểm mốc dlib


def danh_so_anh(thu_muc_nguon):
    """
    - File: tien_xu_ly.py. Dùng để: chép ảnh gốc vào data/anh256 và đánh số thống nhất.
    - Dựa trên: sắp xếp tên tệp, đặt mã man_0001.. và lưu bảng đối chiếu data/ten_goc.csv.
    - Ứng dụng: tạo khóa chính ma_anh cho CSDL mà vẫn giữ nguyên ảnh gốc.
    - Cách khác: đặt tên theo mã băm nội dung.
    """
    os.makedirs(XL.THU_MUC_ANH_GOC, exist_ok=True)
    ds_tep = sorted((f for f in os.listdir(thu_muc_nguon) if f.lower().endswith(".jpg")), key=str.lower)
    with open(os.path.join(XL.THU_MUC_GOC, "data", "ten_goc.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ma_anh", "ten_goc"])
        for i, ten_tep in enumerate(ds_tep, start=1):
            ma = f"man_{i:04d}"
            shutil.copyfile(os.path.join(thu_muc_nguon, ten_tep), os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            w.writerow([ma, ten_tep])
    return len(ds_tep)




def thu_nho_khoi(anh, k):
    """
    - File: tien_xu_ly.py. Dùng để: thu nhỏ ảnh k lần (k nguyên).
    - Dựa trên: lấy trung bình từng khối k x k điểm ảnh (bỏ phần lẻ không chia hết).
    - Ứng dụng: giảm kích thước trước khi dò mặt và chuẩn hóa về 256 x 256, ít răng cưa.
    - Cách khác: lấy mẫu bỏ bớt điểm 1/k (nhanh nhưng răng cưa).
    """
    if k <= 1:
        return anh.astype(np.float64)
    h, w = anh.shape[0] // k * k, anh.shape[1] // k * k
    # reshape thành (h/k, k, w/k, k, kênh) rồi lấy trung bình theo 2 trục k -> mỗi khối k x k thành 1 điểm
    return anh[:h, :w].astype(np.float64).reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))




def lam_vuong(tep, tep_ra):
    """
    - File: tien_xu_ly.py. Dùng để: đưa ảnh truy vấn JPG chưa đúng 256 x 256 về 256 x 256.
    - Dựa trên: dò 1 mặt bằng dlib, cắt vuông cạnh 2x khung mặt rồi thu nhỏ về 256 x 256.
    - Ứng dụng: chuẩn hóa ảnh tải lên từ nút "Upload ảnh" trên giao diện.
    - Cách khác: cắt vuông chính giữa ảnh (chuan_hoa_anh.py).
    """
    if not la_jpg(tep):
        return False, "khong phai JPG"
    rgb = doc_rgb(tep)
    if rgb is None or rgb.ndim != 3:
        return False, "khong doc duoc"
    h, w = rgb.shape[:2]
    # 1. dò mặt trên bản thu nhỏ (cạnh dài <= 640) cho nhanh
    k_do = max(1, int(np.ceil(max(h, w) / 640)))
    nho = thu_nho_khoi(rgb, k_do)
    so_mat, khung, _, _ = tim_diem_moc(np.round(XL.chuyen_xam(nho)).astype(np.uint8))
    if so_mat != 1:
        return False, "so khuon mat khac 1"
    # 2. hình vuông tâm là tâm khung mặt, cạnh a = 2 x cạnh khung mặt; chạm mép thì dịch vào trong
    l, t, r, b = [x * k_do for x in khung]
    a = int(min(2 * max(r - l, b - t), h, w))
    x0 = int(np.clip(round((l + r) / 2 - a / 2), 0, w - a))
    y0 = int(np.clip(round((t + b) / 2 - a / 2), 0, h - a))
    # 3. thu nhỏ khối k x k, phần lẻ còn lại dùng nội suy song tuyến tính
    vuong = thu_nho_khoi(rgb[y0:y0 + a, x0:x0 + a], max(1, a // XL.CANH_ANH))
    n = vuong.shape[0]
    toa_do = np.minimum((np.arange(XL.CANH_ANH) + 0.5) * n / XL.CANH_ANH - 0.5, n - 1.001).clip(0)
    ys, xs = np.meshgrid(toa_do, toa_do, indexing="ij")
    ra = np.clip(np.round(XL.noi_suy_song_tuyen(vuong, xs, ys)), 0, 255).astype(np.uint8)
    # 4. ghi JPG (OpenCV cần thứ tự kênh B, G, R)
    ok, bo_dem = cv2.imencode(".jpg", ra[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    bo_dem.tofile(tep_ra)
    return True, ""




# ---------------------------------------------------------------- B1
def la_jpg(tep):
    """
    - File: tien_xu_ly.py. Dùng để: kiểm tra tệp có đúng định dạng JPEG không (B1).
    - Dựa trên: đối chiếu 3 byte đầu tệp với chữ ký JPEG (FF D8 FF).
    - Ứng dụng: phát hiện ảnh đổi đuôi giả thành .jpg trước khi đọc.
    - Cách khác: chỉ kiểm tra phần mở rộng tên tệp.
    """
    try:
        with open(tep, "rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False




def doc_rgb(tep):
    """
    - File: tien_xu_ly.py. Dùng để: đọc tệp ảnh thành ma trận RGB H x W x 3 (B1).
    - Dựa trên: np.fromfile + cv2.imdecode (hỗ trợ đường dẫn tiếng Việt) và đảo BGR -> RGB.
    - Ứng dụng: cung cấp ma trận chuẩn cho các bước xử lý sau; lỗi trả về None.
    - Cách khác: dùng thư viện Pillow.
    """
    try:
        du_lieu = np.fromfile(tep, dtype=np.uint8)
        bgr = cv2.imdecode(du_lieu, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if bgr is None:
        return None
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return bgr                      # trả về để bước kiểm tra báo "sai số kênh"
    return bgr[:, :, ::-1].copy()       # B, G, R -> R, G, B




# ---------------------------------------------------------------- B4
def tim_diem_moc(xam_u8):
    """
    - File: tien_xu_ly.py. Dùng để: tìm khuôn mặt và 68 điểm mốc bằng dlib (B4).
    - Dựa trên: bộ dò mặt HOG + SVM tuyến tính và hồi quy cây ERT 68 điểm mốc.
    - Ứng dụng: trả về (số mặt, khung mặt, 68 điểm mốc, điểm SVM).
    - Cách khác: bộ dò CNN hoặc MediaPipe (nặng hơn).
    """
    global _bo_do_mat, _bo_do_diem_moc
    if _bo_do_mat is None:               # nạp mô hình một lần, các lần sau dùng lại
        _bo_do_mat = dlib.get_frontal_face_detector()
        _bo_do_diem_moc = dlib.shape_predictor(XL.TEP_MO_HINH)
    # 1 = phóng ảnh lên 2 lần trước khi dò; trả về mọi cửa sổ có điểm >= NGUONG_MAT_YEU
    khung, diem, _ = _bo_do_mat.run(xam_u8, 1, NGUONG_MAT_YEU)
    manh = [i for i, d in enumerate(diem) if d >= 0]          # cửa sổ chắc chắn có mặt (điểm >= 0)
    if len(manh) >= 2 or len(khung) == 0:
        return len(manh), None, None, None
    i = manh[0] if manh else int(np.argmax(diem))             # không có cửa sổ mạnh: lấy cửa sổ điểm cao nhất
    r = khung[i]
    hinh_moc = _bo_do_diem_moc(xam_u8, r)
    moc = np.array([[hinh_moc.part(k).x, hinh_moc.part(k).y] for k in range(68)], dtype=np.float64)
    return 1, (r.left(), r.top(), r.right(), r.bottom()), moc, float(diem[i])




def lech_diem_moc(xam, moc):
    """
    - File: tien_xu_ly.py. Dùng để: đo độ ổn định của 68 điểm mốc (B4).
    - Dựa trên: dò lại trên ảnh kéo giãn dọc 1,25 lần rồi tính độ lệch trung bình theo khoảng cách mắt.
    - Ứng dụng: loại ảnh có độ lệch >= 0,08 (hoặc không dò được mặt lần 2).
    - Cách khác: chỉ dựa vào điểm số SVM của bộ dò mặt.
    """
    cao = int(round(XL.CANH_ANH * HE_SO_KEO))
    ys, xs = np.mgrid[0:cao, 0:XL.CANH_ANH].astype(np.float64)
    keo = XL.noi_suy_song_tuyen(xam, xs, np.minimum(ys / HE_SO_KEO, XL.CANH_ANH - 1.001))    # bản tạm kéo giãn dọc
    so_mat, _, q, _ = tim_diem_moc(np.round(keo).astype(np.uint8))
    if so_mat != 1:
        return 1.0
    q[:, 1] /= HE_SO_KEO                                       # đưa tung độ về ảnh gốc
    d_mat = XL.khoang_cach_diem(*XL.tam_hai_mat(moc))
    return float(np.mean(np.sqrt(((moc - q) ** 2).sum(axis=1))) / d_mat)




# ---------------------------------------------------------------- B6
def mat_na_khuon_mat(moc):
    """
    - File: tien_xu_ly.py. Dùng để: tạo mặt nạ khuôn mặt để lọc nền (B6).
    - Dựa trên: đa giác nối viền hàm (0–16) với lông mày (26–17) dịch lên 0,6 lần khoảng cách mắt.
    - Ứng dụng: giữ vùng mặt và trán, loại hậu cảnh trước khi trích đặc trưng màu.
    - Cách khác: tách nền bằng GrabCut hoặc học sâu.
    """
    trai, phai = XL.tam_hai_mat(moc)
    d_mat = XL.khoang_cach_diem(trai, phai)
    tran = moc[26:16:-1].copy()         # điểm 26, 25, ..., 17
    tran[:, 1] -= 0.6 * d_mat           # dịch lên trên (y giảm)
    return XL.mat_na_da_giac(np.vstack([moc[0:17], tran]))




# ---------------------------------------------------------------- xử lý 1 ảnh (6 bước B1 -> B6)
def b1_doc_va_kiem_tra(tep):
    """
    - File: tien_xu_ly.py. Dùng để: đọc ảnh và kiểm tra quy cách JPG 256 x 256 x 3 (B1).
    - Dựa trên: la_jpg kiểm tra header JPEG, doc_rgb giải nén rồi kiểm tra shape (256, 256, 3).
    - Ứng dụng: loại sớm tệp hỏng, sai định dạng hoặc sai kích thước.
    - Cách khác: bỏ qua kiểm tra đầu vào (dễ lỗi ở các bước sau).
    """
    if not la_jpg(tep):
        return None, "khong phai JPG"
    rgb = doc_rgb(tep)
    if rgb is None:
        return None, "khong doc duoc"
    if rgb.shape != (XL.CANH_ANH, XL.CANH_ANH, 3):
        return None, "sai kich thuoc/so kenh"
    return rgb, ""




def b2_chuyen_xam(rgb):
    """
    - File: tien_xu_ly.py. Dùng để: chuyển ảnh RGB sang ảnh xám mức sáng (B2).
    - Dựa trên: xu_ly_anh.chuyen_xam (Y = 0,299*R + 0,587*G + 0,114*B).
    - Ứng dụng: đầu vào cho bước đo độ nét (B3) và dò mặt, điểm mốc (B4).
    - Cách khác: trung bình cộng 3 kênh (sai cảm nhận độ sáng).
    """
    return XL.chuyen_xam(rgb)




def b3_kiem_tra_do_net(xam):
    """
    - File: tien_xu_ly.py. Dùng để: đo và kiểm tra độ nét của ảnh xám (B3).
    - Dựa trên: phương sai Laplace (xu_ly_anh.phuong_sai_laplace), đạt khi >= NGUONG_NET (20).
    - Ứng dụng: loại ảnh mờ trước khi dò mặt và trích đặc trưng.
    - Cách khác: dùng biên Sobel hoặc năng lượng tần số cao.
    """
    do_net = XL.phuong_sai_laplace(xam)
    return do_net, ("" if do_net >= NGUONG_NET else "anh mo")




def b4_phat_hien_mat_va_moc(xam):
    """
    - File: tien_xu_ly.py. Dùng để: phát hiện 1 khuôn mặt và kiểm tra độ ổn định 68 điểm mốc (B4).
    - Dựa trên: tim_diem_moc (dlib HOG+SVM, ERT) và lech_diem_moc (< NGUONG_LECH_MOC = 0,08).
    - Ứng dụng: trả về khung mặt, 68 điểm mốc và số liệu nhật ký (tỉ lệ khung, lệch tâm).
    - Cách khác: bộ dò CNN hoặc MediaPipe.
    """
    so_mat, khung, moc, diem = tim_diem_moc(np.round(xam).astype(np.uint8))
    thong_tin = {"so_mat": so_mat}
    if so_mat != 1:
        return None, None, thong_tin, "so khuon mat khac 1"

    l, t, r, b = khung
    lm = lech_diem_moc(xam, moc)
    thong_tin.update(diem_mat=diem, lech_moc=lm)
    if lm >= NGUONG_LECH_MOC:
        return None, None, thong_tin, "diem moc khong on dinh"

    thong_tin["ti_le_khung"] = (r - l) * (b - t) / float(XL.CANH_ANH * XL.CANH_ANH)     # diện tích khung mặt / diện tích ảnh
    thong_tin["lech_tam"] = XL.khoang_cach_diem(((l + r) / 2.0, (t + b) / 2.0), (XL.TAM_ANH, XL.TAM_ANH))
    return khung, moc, thong_tin, ""




def b5_can_chinh(rgb, moc):
    """
    - File: tien_xu_ly.py. Dùng để: xoay, co giãn và dịch khuôn mặt theo hai tâm mắt (B5).
    - Dựa trên: góc nghiêng theta và hệ số s = D_MAT / khoảng cách 2 mắt, đưa về (MAT_X, MAT_Y).
    - Ứng dụng: đưa mọi khuôn mặt về cùng hướng, cỡ và vị trí để so khớp công bằng.
    - Cách khác: biến đổi affine 3 điểm bằng OpenCV.
    """
    trai, phai = XL.tam_hai_mat(moc)
    theta = np.arctan2(phai[1] - trai[1], phai[0] - trai[0])  # góc nghiêng đường nối hai mắt
    s = XL.D_MAT / XL.khoang_cach_diem(trai, phai)            # hệ số co giãn
    m = (trai + phai) / 2.0                                   # trung điểm hai mắt
    goc_nghieng = float(np.degrees(theta))
    co_du_lieu = XL.can_chinh_anh(np.ones((XL.CANH_ANH, XL.CANH_ANH)), theta, s, m, nen=0.0) > 0.5   # vùng có dữ liệu thật
    rgb_cc = np.clip(np.round(XL.can_chinh_anh(rgb, theta, s, m)), 0, 255).astype(np.uint8)
    moc_cc = np.round(XL.can_chinh_diem(moc, theta, s, m), 3)        # điểm mốc đi theo cùng công thức
    xam_cc = np.round(XL.chuyen_xam(rgb_cc)).astype(np.uint8)        # ảnh xám của ảnh đã căn chỉnh
    return rgb_cc, xam_cc, moc_cc, co_du_lieu, goc_nghieng, s




def b6_loc_nen(rgb, moc, co_du_lieu):
    """
    - File: tien_xu_ly.py. Dùng để: tách nền ngoài khuôn mặt, gán nền trắng (B6).
    - Dựa trên: mặt nạ mat_na_khuon_mat(moc) giao với vùng có dữ liệu thật (co_du_lieu).
    - Ứng dụng: loại bỏ hậu cảnh và phần rìa trống sau xoay để không làm sai đặc trưng màu.
    - Cách khác: tách nền bằng GrabCut hoặc mô hình phân đoạn học sâu.
    """
    mat = mat_na_khuon_mat(moc)
    giu_lai = mat & co_du_lieu
    ti_le_mat = float(mat.mean())
    thieu = float((mat & ~co_du_lieu).sum() / max(mat.sum(), 1))
    rgb_loc = rgb.copy()
    rgb_loc[~giu_lai] = 255
    return rgb_loc, giu_lai, ti_le_mat, thieu




def xu_ly_mot_anh(tep, giu_trung_gian=False):
    """
    - File: tien_xu_ly.py. Dùng để: điều phối đủ 6 bước B1 -> B6 cho một ảnh.
    - Dựa trên: gọi lần lượt b1_doc_va_kiem_tra -> b6_loc_nen; không đạt B1, B3, B4 thì dừng.
      + giu_trung_gian=True: giữ ảnh từng bước để giao diện hiển thị, không đổi kết quả.
    - Ứng dụng: dùng chung cho ảnh nạp CSDL, ảnh truy vấn và ảnh biến đổi khi đánh giá.
    - Cách khác: viết gộp cả 6 bước trong một hàm (khó đọc hơn).
    """
    kq = {"dat": False, "ly_do": ""}
    kq.update({c: "" for c in COT_NHAT_KY[2:]})

    # B1 - đọc và kiểm tra quy cách (JPG, 256 x 256, 3 kênh)
    rgb, ly_do = b1_doc_va_kiem_tra(tep)
    if ly_do:
        kq["ly_do"] = ly_do
        return kq

    # B2 - ảnh xám
    xam = b2_chuyen_xam(rgb)

    # B3 - độ nét
    kq["do_net"], ly_do = b3_kiem_tra_do_net(xam)
    if ly_do:
        kq["ly_do"] = ly_do
        return kq

    # B4 - khuôn mặt và 68 điểm mốc
    khung, moc, thong_tin_b4, ly_do = b4_phat_hien_mat_va_moc(xam)
    kq.update(thong_tin_b4)
    if ly_do:
        kq["ly_do"] = ly_do
        return kq

    # B5 - căn chỉnh theo hai mắt
    rgb_tho, xam_tho, moc_tho = rgb, xam, moc
    rgb, xam, moc, co_du_lieu, kq["goc_nghieng"], kq["he_so"] = b5_can_chinh(rgb, moc)

    # B6 - lọc nền
    rgb_loc, giu_lai, kq["ti_le_mat"], kq["thieu"] = b6_loc_nen(rgb, moc, co_du_lieu)
    if giu_trung_gian:
        kq["trung_gian"] = dict(rgb_tho=rgb_tho, xam_tho=xam_tho, khung=khung,
                                moc_tho=moc_tho, rgb_can_chinh=rgb, mat_na=giu_lai)

    kq.update(dat=True, rgb=rgb_loc, xam=xam, moc=moc)
    return kq




# ---------------------------------------------------------------- chạy cả bộ
def chay():
    """
    - File: tien_xu_ly.py. Dùng để: tiền xử lý toàn bộ ảnh trong data/anh256.
    - Dựa trên: gọi xu_ly_mot_anh cho từng ảnh, lưu ảnh đã căn chỉnh, diem_moc.csv và nhat_ky.csv.
    - Ứng dụng: chạy một lần khi dựng dữ liệu (đạt 1005/1005 ảnh).
    - Cách khác: tính đặc trưng trực tiếp mà không lưu ảnh trung gian.
    """
    shutil.rmtree(XL.THU_MUC_TIEN_XU_LY, ignore_errors=True)     # xóa kết quả lần chạy trước để không sót ảnh đã bị loại
    os.makedirs(XL.THU_MUC_DA_CAN_CHINH)
    ds_tep = sorted(f for f in os.listdir(XL.THU_MUC_ANH_GOC) if f.lower().endswith(".jpg"))
    so_dat = 0
    with open(XL.TEP_DIEM_MOC, "w", newline="") as f_moc, open(XL.TEP_NHAT_KY, "w", newline="") as f_nk:
        ghi_moc, ghi_nk = csv.writer(f_moc), csv.writer(f_nk)
        ghi_moc.writerow(["ma_anh"] + [f"{c}{i}" for i in range(68) for c in "xy"])
        ghi_nk.writerow(["ma_anh"] + COT_NHAT_KY)
        for ten_tep in ds_tep:
            ma = os.path.splitext(ten_tep)[0]
            kq = xu_ly_mot_anh(os.path.join(XL.THU_MUC_ANH_GOC, ten_tep))
            ghi_nk.writerow([ma] + [int(kq[c]) if c == "dat" else kq[c] for c in COT_NHAT_KY])
            if not kq["dat"]:
                continue
            so_dat += 1
            cv2.imwrite(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), kq["rgb"][:, :, ::-1])
            ghi_moc.writerow([ma] + [f"{v:.3f}" for v in kq["moc"].ravel()])
    print(f"Tien xu ly xong: {so_dat}/{len(ds_tep)} anh dat.")
    return so_dat


if __name__ == "__main__":
    chay()
