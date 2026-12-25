import os
import csv
import shutil
import tempfile
import numpy as np
import cv2
from multiprocessing import Pool

import xu_ly_anh as XL
import tien_xu_ly as TXL
import trich_rut as TR
import tim_kiem as TK

TEP_KET_QUA = os.path.join(XL.THU_MUC_GOC, "data", "danh_gia.csv")
KIEU = ["sang", "toi", "xoay_trai", "xoay_phai", "dich", "phong_to", "nen_jpg", "tong_hop"]
MO_TA = {"sang": "tăng độ sáng 15%", "toi": "giảm độ sáng 15%", "xoay_trai": "xoay 4°",
         "xoay_phai": "xoay -4°", "dich": "dịch khung 6 px ngang, 4 px dọc", "phong_to": "phóng to 10%",
         "nen_jpg": "nén lại JPG chất lượng 40",
         "tong_hop": "sáng 10%, xoay 3°, dịch (-4; 3) px, thu nhỏ 5%, nén JPG 60"}


def bien_doi_affine(rgb, goc=0.0, ti_le=1.0, dx=0.0, dy=0.0):
    # ma trận 2 x 3: xoay góc goc và co giãn ti_le quanh tâm ảnh
    M = cv2.getRotationMatrix2D((XL.TAM_ANH, XL.TAM_ANH), goc, ti_le)
    # cột cuối của ma trận là độ dịch ngang, dọc
    M[:, 2] += (dx, dy)
    # áp ma trận lên ảnh; chỗ trống ở mép được lấp bằng màu của điểm mép gần nhất
    return cv2.warpAffine(rgb, M, (XL.CANH_ANH, XL.CANH_ANH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)




def bien_doi(rgb, kieu):
    # đổi sang số thực để nhân độ sáng không bị tràn số
    f = rgb.astype(np.float64)
    # mỗi kiểu trả về (ảnh đã biến đổi, chất lượng JPG khi lưu)
    if kieu == "sang":
        return np.clip(f * 1.15, 0, 255).astype(np.uint8), 95
    if kieu == "toi":
        return np.clip(f * 0.85, 0, 255).astype(np.uint8), 95
    # xoay 4 độ sang hai phía
    if kieu == "xoay_trai":
        return bien_doi_affine(rgb, goc=4), 95
    if kieu == "xoay_phai":
        return bien_doi_affine(rgb, goc=-4), 95
    # dịch khung hình
    if kieu == "dich":
        return bien_doi_affine(rgb, dx=6, dy=4), 95
    # phóng to 10% quanh tâm
    if kieu == "phong_to":
        return bien_doi_affine(rgb, ti_le=1.1), 95
    # giữ nguyên ảnh, chỉ lưu với chất lượng thấp
    if kieu == "nen_jpg":
        return rgb.copy(), 40
    # tổng hợp: tăng sáng, rồi xoay, thu nhỏ, dịch cùng lúc và nén mạnh hơn
    if kieu == "tong_hop":
        anh = np.clip(f * 1.10, 0, 255).astype(np.uint8)
        return bien_doi_affine(anh, goc=3, ti_le=0.95, dx=-4, dy=3), 60
    raise ValueError(kieu)




def vector_bien_the(tham_so):
    # đọc ảnh gốc của một mã
    ma, thu_muc = tham_so
    rgb = TXL.doc_rgb(os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
    kq_ds = []
    # tạo lần lượt 8 biến thể của ảnh này
    for kieu in KIEU:
        anh, chat_luong = bien_doi(rgb, kieu)
        # ghi biến thể ra JPG thật, để nó đi qua đúng luồng như một ảnh truy vấn
        tep = os.path.join(thu_muc, f"{ma}_{kieu}.jpg")
        cv2.imwrite(tep, anh[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, chat_luong])
        # tiền xử lý B1 - B6, đạt thì mới trích vector
        kq = TXL.xu_ly_mot_anh(tep)
        v = TR.trich_vector(kq["rgb"], kq["xam"], kq["moc"]) if kq["dat"] else None
        kq_ds.append((ma, kieu, kq["dat"], kq["ly_do"], v))
    return kq_ds




def chay():
    # nạp vector CSDL, min, max, trọng số và chuẩn hóa sẵn cả CSDL
    ds_ma, X = TK.doc_vector_csdl()
    mn, mx = TK.doc_min_max()
    trong_so = TK.doc_trong_so()
    Xn = TK.chuan_hoa(X, mn, mx)
    # tra nhanh: mã ảnh -> số hàng trong ma trận
    vi_tri = {m: i for i, m in enumerate(ds_ma)}
    # thư mục tạm chứa các ảnh biến thể, xóa khi xong
    thu_muc = tempfile.mkdtemp(prefix="danh_gia_")
    try:
        # chạy song song 8 tiến trình, mỗi tiến trình lo từng nhóm 4 ảnh
        with Pool(8) as cac_tien_trinh:
            ket_qua = [r for nhom in cac_tien_trinh.imap(vector_bien_the, [(m, thu_muc) for m in ds_ma], chunksize=4)
                       for r in nhom]
    finally:
        shutil.rmtree(thu_muc, ignore_errors=True)

    # ghi mỗi biến thể một dòng kết quả
    with open(TEP_KET_QUA, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ma_anh", "kieu", "dat", "ly_do", "hang"])
        for ma, kieu, dat, ly_do, v in ket_qua:
            hang = ""
            if dat:
                # khoảng cách từ biến thể tới mọi ảnh trong CSDL
                D, _ = TK.khoang_cach(TK.chuan_hoa(v, mn, mx), Xn, trong_so)
                # hạng của ảnh gốc = 1 + số ảnh có khoảng cách nhỏ hơn nó
                hang = 1 + int((D < D[vi_tri[ma]]).sum())
            w.writerow([ma, kieu, int(dat), ly_do, hang])
    tong_ket()




def tong_ket():
    # đọc lại kết quả từng biến thể
    with open(TEP_KET_QUA, newline="") as f:
        ds_dong = list(csv.DictReader(f))
    print(f"{'kieu':10s} {'so':>5s} {'dat':>5s} {'hang1%':>7s} {'top5%':>6s} {'top10%':>7s} {'hangTB':>7s}")
    # mỗi kiểu một dòng, dòng cuối tính trên tất cả
    for kieu in KIEU + ["tong"]:
        # các biến thể thuộc kiểu này; h là hạng của những biến thể đạt tiền xử lý
        nhom = [r for r in ds_dong if kieu == "tong" or r["kieu"] == kieu]
        h = np.array([int(r["hang"]) for r in nhom if r["dat"] == "1"])
        # tỉ lệ ảnh gốc đứng hạng 1, trong 5 ảnh đầu, trong 10 ảnh đầu và hạng trung bình
        print(f"{kieu:10s} {len(nhom):5d} {len(h):5d} {100 * (h == 1).mean():7.1f} {100 * (h <= 5).mean():6.1f}"
              f" {100 * (h <= 10).mean():7.1f} {h.mean():7.2f}")


if __name__ == "__main__":
    chay()
