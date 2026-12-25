import os
import csv
import shutil
import numpy as np
import cv2
import dlib

import xu_ly_anh as XL

NGUONG_NET = 20.0

NGUONG_MAT_YEU = -1.0

HE_SO_KEO = 1.25
NGUONG_LECH_MOC = 0.08

COT_NHAT_KY = ["dat", "ly_do", "do_net", "so_mat", "diem_mat", "lech_moc", "ti_le_khung", "lech_tam",
           "goc_nghieng", "he_so", "ti_le_mat", "thieu"]

_bo_do_mat = None
_bo_do_diem_moc = None


def danh_so_anh(thu_muc_nguon):
    # lấy các tệp .jpg, xếp theo tên (không phân biệt hoa thường) để thứ tự luôn cố định
    os.makedirs(XL.THU_MUC_ANH_GOC, exist_ok=True)
    ds_tep = sorted((f for f in os.listdir(thu_muc_nguon) if f.lower().endswith(".jpg")), key=str.lower)
    # ten_goc.csv ghi lại mã mới ứng với tên tệp gốc nào
    with open(os.path.join(XL.THU_MUC_GOC, "data", "ten_goc.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ma_anh", "ten_goc"])
        for i, ten_tep in enumerate(ds_tep, start=1):
            # mã gồm 4 chữ số: man_0001, man_0002, ...
            ma = f"man_{i:04d}"
            shutil.copyfile(os.path.join(thu_muc_nguon, ten_tep), os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            w.writerow([ma, ten_tep])
    return len(ds_tep)




def thu_nho_khoi(anh, k):
    # không cần thu nhỏ, chỉ đổi sang số thực
    if k <= 1:
        return anh.astype(np.float64)
    # bỏ phần lẻ ở mép để chiều cao, chiều rộng chia hết cho k
    h, w = anh.shape[0] // k * k, anh.shape[1] // k * k
    # reshape thành (h/k, k, w/k, k, kênh) rồi lấy trung bình theo 2 trục k -> mỗi khối k x k thành 1 điểm
    return anh[:h, :w].astype(np.float64).reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))




def lam_vuong(tep, tep_ra):
    # kiểm tra đúng JPG và đọc được ảnh màu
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
    # chỉ nhận ảnh có đúng một khuôn mặt
    if so_mat != 1:
        return False, "so khuon mat khac 1"
    # 2. hình vuông tâm là tâm khung mặt, cạnh a = 2 x cạnh khung mặt; chạm mép thì dịch vào trong
    l, t, r, b = [x * k_do for x in khung]
    # a không vượt quá cạnh ngắn của ảnh
    a = int(min(2 * max(r - l, b - t), h, w))
    x0 = int(np.clip(round((l + r) / 2 - a / 2), 0, w - a))
    y0 = int(np.clip(round((t + b) / 2 - a / 2), 0, h - a))
    # 3. thu nhỏ khối k x k, phần lẻ còn lại dùng nội suy song tuyến tính
    vuong = thu_nho_khoi(rgb[y0:y0 + a, x0:x0 + a], max(1, a // XL.CANH_ANH))
    n = vuong.shape[0]
    toa_do = np.minimum((np.arange(XL.CANH_ANH) + 0.5) * n / XL.CANH_ANH - 0.5, n - 1.001).clip(0)
    # lấy màu tại lưới 256 x 256 điểm, làm tròn và kẹp về 0..255
    ys, xs = np.meshgrid(toa_do, toa_do, indexing="ij")
    ra = np.clip(np.round(XL.noi_suy_song_tuyen(vuong, xs, ys)), 0, 255).astype(np.uint8)
    # 4. ghi JPG (OpenCV cần thứ tự kênh B, G, R)
    ok, bo_dem = cv2.imencode(".jpg", ra[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    bo_dem.tofile(tep_ra)
    return True, ""




def la_jpg(tep):
    try:
        # nhận dạng bằng 3 byte đầu của tệp JPG (FF D8 FF), không dựa vào đuôi tên tệp
        with open(tep, "rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False




def doc_rgb(tep):
    try:
        # đọc byte thô rồi giải mã, để mở được cả đường dẫn có dấu tiếng Việt
        du_lieu = np.fromfile(tep, dtype=np.uint8)
        bgr = cv2.imdecode(du_lieu, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    # giải mã không được: tệp hỏng
    if bgr is None:
        return None
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return bgr                      # trả về để bước kiểm tra báo "sai số kênh"
    return bgr[:, :, ::-1].copy()       # B, G, R -> R, G, B




def tim_diem_moc(xam_u8):
    global _bo_do_mat, _bo_do_diem_moc
    if _bo_do_mat is None:               # nạp mô hình một lần, các lần sau dùng lại
        _bo_do_mat = dlib.get_frontal_face_detector()
        _bo_do_diem_moc = dlib.shape_predictor(XL.TEP_MO_HINH)
    # 1 = phóng ảnh lên 2 lần trước khi dò; trả về mọi cửa sổ có điểm >= NGUONG_MAT_YEU
    khung, diem, _ = _bo_do_mat.run(xam_u8, 1, NGUONG_MAT_YEU)
    manh = [i for i, d in enumerate(diem) if d >= 0]          # cửa sổ chắc chắn có mặt (điểm >= 0)
    # từ 2 mặt trở lên, hoặc không thấy mặt nào: trả về số mặt, không dò điểm mốc
    if len(manh) >= 2 or len(khung) == 0:
        return len(manh), None, None, None
    i = manh[0] if manh else int(np.argmax(diem))             # không có cửa sổ mạnh: lấy cửa sổ điểm cao nhất
    # dò 68 điểm mốc bên trong khung mặt đã chọn
    r = khung[i]
    hinh_moc = _bo_do_diem_moc(xam_u8, r)
    # đổi sang ma trận 68 hàng x 2 cột (x, y)
    moc = np.array([[hinh_moc.part(k).x, hinh_moc.part(k).y] for k in range(68)], dtype=np.float64)
    # trả về: số mặt, khung (trái, trên, phải, dưới), điểm mốc, điểm tin cậy của khung
    return 1, (r.left(), r.top(), r.right(), r.bottom()), moc, float(diem[i])




def lech_diem_moc(xam, moc):
    # chiều cao ảnh sau khi kéo giãn dọc HE_SO_KEO lần
    cao = int(round(XL.CANH_ANH * HE_SO_KEO))
    ys, xs = np.mgrid[0:cao, 0:XL.CANH_ANH].astype(np.float64)
    keo = XL.noi_suy_song_tuyen(xam, xs, np.minimum(ys / HE_SO_KEO, XL.CANH_ANH - 1.001))    # bản tạm kéo giãn dọc
    # dò lại điểm mốc trên ảnh đã kéo giãn
    so_mat, _, q, _ = tim_diem_moc(np.round(keo).astype(np.uint8))
    # lần hai không thấy đúng một mặt: coi như lệch rất lớn để ảnh bị loại
    if so_mat != 1:
        return 1.0
    q[:, 1] /= HE_SO_KEO                                       # đưa tung độ về ảnh gốc
    # độ lệch = khoảng cách trung bình giữa hai lần dò, chia cho khoảng cách hai mắt
    d_mat = XL.khoang_cach_diem(*XL.tam_hai_mat(moc))
    return float(np.mean(np.sqrt(((moc - q) ** 2).sum(axis=1))) / d_mat)




def mat_na_khuon_mat(moc):
    # khoảng cách hai mắt làm đơn vị đo, để độ nới trán tỉ lệ với cỡ mặt
    trai, phai = XL.tam_hai_mat(moc)
    d_mat = XL.khoang_cach_diem(trai, phai)
    # lấy 10 điểm lông mày theo chiều ngược lại để nối tiếp đường viền hàm
    tran = moc[26:16:-1].copy()         # điểm 26, 25, ..., 17
    tran[:, 1] -= 0.6 * d_mat           # dịch lên trên (y giảm)
    # đa giác khép kín: viền hàm (điểm 0 - 16) nối với đường trán
    return XL.mat_na_da_giac(np.vstack([moc[0:17], tran]))




def b1_doc_va_kiem_tra(tep):
    # trả về (ảnh, lý do); lý do rỗng nghĩa là đạt
    if not la_jpg(tep):
        return None, "khong phai JPG"
    rgb = doc_rgb(tep)
    if rgb is None:
        return None, "khong doc duoc"
    # phải đúng 256 x 256 và 3 kênh màu
    if rgb.shape != (XL.CANH_ANH, XL.CANH_ANH, 3):
        return None, "sai kich thuoc/so kenh"
    return rgb, ""




def b2_chuyen_xam(rgb):
    # Y = 0,299 R + 0,587 G + 0,114 B
    return XL.chuyen_xam(rgb)




def b3_kiem_tra_do_net(xam):
    # phương sai Laplace càng lớn thì ảnh càng nhiều biên rõ, tức càng nét
    do_net = XL.phuong_sai_laplace(xam)
    # dưới ngưỡng NGUONG_NET thì báo ảnh mờ
    return do_net, ("" if do_net >= NGUONG_NET else "anh mo")




def b4_phat_hien_mat_va_moc(xam):
    # dò khuôn mặt và 68 điểm mốc trên ảnh xám
    so_mat, khung, moc, diem = tim_diem_moc(np.round(xam).astype(np.uint8))
    thong_tin = {"so_mat": so_mat}
    # không đúng một khuôn mặt thì loại
    if so_mat != 1:
        return None, None, thong_tin, "so khuon mat khac 1"

    l, t, r, b = khung
    # dò lần hai trên ảnh kéo giãn để kiểm tra điểm mốc có ổn định không
    lm = lech_diem_moc(xam, moc)
    thong_tin.update(diem_mat=diem, lech_moc=lm)
    if lm >= NGUONG_LECH_MOC:
        return None, None, thong_tin, "diem moc khong on dinh"

    thong_tin["ti_le_khung"] = (r - l) * (b - t) / float(XL.CANH_ANH * XL.CANH_ANH)     # diện tích khung mặt / diện tích ảnh
    # khoảng cách từ tâm khung mặt đến tâm ảnh (pixel)
    thong_tin["lech_tam"] = XL.khoang_cach_diem(((l + r) / 2.0, (t + b) / 2.0), (XL.TAM_ANH, XL.TAM_ANH))
    return khung, moc, thong_tin, ""




def b5_can_chinh(rgb, moc):
    # tâm mắt trái, phải (theo phía trong ảnh)
    trai, phai = XL.tam_hai_mat(moc)
    theta = np.arctan2(phai[1] - trai[1], phai[0] - trai[0])  # góc nghiêng đường nối hai mắt
    s = XL.D_MAT / XL.khoang_cach_diem(trai, phai)            # hệ số co giãn
    m = (trai + phai) / 2.0                                   # trung điểm hai mắt
    # đổi radian sang độ để ghi nhật ký
    goc_nghieng = float(np.degrees(theta))
    co_du_lieu = XL.can_chinh_anh(np.ones((XL.CANH_ANH, XL.CANH_ANH)), theta, s, m, nen=0.0) > 0.5   # vùng có dữ liệu thật
    # xoay, co giãn, dịch ảnh màu để hai mắt về đúng vị trí chuẩn
    rgb_cc = np.clip(np.round(XL.can_chinh_anh(rgb, theta, s, m)), 0, 255).astype(np.uint8)
    moc_cc = np.round(XL.can_chinh_diem(moc, theta, s, m), 3)        # điểm mốc đi theo cùng công thức
    xam_cc = np.round(XL.chuyen_xam(rgb_cc)).astype(np.uint8)        # ảnh xám của ảnh đã căn chỉnh
    # trả về ảnh màu, ảnh xám, điểm mốc mới, vùng có dữ liệu, góc nghiêng, hệ số co giãn
    return rgb_cc, xam_cc, moc_cc, co_du_lieu, goc_nghieng, s




def b6_loc_nen(rgb, moc, co_du_lieu):
    # vùng khuôn mặt; chỉ giữ điểm vừa nằm trong mặt vừa có dữ liệu thật
    mat = mat_na_khuon_mat(moc)
    giu_lai = mat & co_du_lieu
    # phần diện tích ảnh mà khuôn mặt chiếm
    ti_le_mat = float(mat.mean())
    # phần khuôn mặt bị thiếu do nằm ngoài ảnh gốc
    thieu = float((mat & ~co_du_lieu).sum() / max(mat.sum(), 1))
    # tô trắng mọi điểm ngoài khuôn mặt
    rgb_loc = rgb.copy()
    rgb_loc[~giu_lai] = 255
    return rgb_loc, giu_lai, ti_le_mat, thieu




def xu_ly_mot_anh(tep, giu_trung_gian=False):
    # mặc định là không đạt, các cột nhật ký để trống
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
    # giao diện cần ảnh của từng bước nên lưu thêm
    if giu_trung_gian:
        kq["trung_gian"] = dict(rgb_tho=rgb_tho, xam_tho=xam_tho, khung=khung,
                                moc_tho=moc_tho, rgb_can_chinh=rgb, mat_na=giu_lai)

    # qua đủ 6 bước: trả về ảnh đã lọc nền, ảnh xám và điểm mốc đã căn chỉnh
    kq.update(dat=True, rgb=rgb_loc, xam=xam, moc=moc)
    return kq




def chay():
    shutil.rmtree(XL.THU_MUC_TIEN_XU_LY, ignore_errors=True)     # xóa kết quả lần chạy trước để không sót ảnh đã bị loại
    os.makedirs(XL.THU_MUC_DA_CAN_CHINH)
    # duyệt ảnh theo thứ tự mã
    ds_tep = sorted(f for f in os.listdir(XL.THU_MUC_ANH_GOC) if f.lower().endswith(".jpg"))
    so_dat = 0
    with open(XL.TEP_DIEM_MOC, "w", newline="") as f_moc, open(XL.TEP_NHAT_KY, "w", newline="") as f_nk:
        ghi_moc, ghi_nk = csv.writer(f_moc), csv.writer(f_nk)
        # dòng tiêu đề: x0, y0, x1, y1, ..., x67, y67
        ghi_moc.writerow(["ma_anh"] + [f"{c}{i}" for i in range(68) for c in "xy"])
        ghi_nk.writerow(["ma_anh"] + COT_NHAT_KY)
        for ten_tep in ds_tep:
            # tiền xử lý từng ảnh, ảnh nào cũng ghi nhật ký
            ma = os.path.splitext(ten_tep)[0]
            kq = xu_ly_mot_anh(os.path.join(XL.THU_MUC_ANH_GOC, ten_tep))
            ghi_nk.writerow([ma] + [int(kq[c]) if c == "dat" else kq[c] for c in COT_NHAT_KY])
            # ảnh không đạt chỉ có trong nhật ký, không lưu kết quả
            if not kq["dat"]:
                continue
            so_dat += 1
            # lưu ảnh đã xử lý (đổi về B, G, R) và 136 tọa độ điểm mốc
            cv2.imwrite(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), kq["rgb"][:, :, ::-1])
            ghi_moc.writerow([ma] + [f"{v:.3f}" for v in kq["moc"].ravel()])
    print(f"Tien xu ly xong: {so_dat}/{len(ds_tep)} anh dat.")
    return so_dat


if __name__ == "__main__":
    chay()
