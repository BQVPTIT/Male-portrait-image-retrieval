import os
import csv
import numpy as np
import cv2

import xu_ly_anh as XL
import tien_xu_ly as TXL

SO_O_H, SO_O_S = 8, 4
H_MAX = 40.0

TEN_HINH_HOC = ["hh_khung_mat", "hh_goma_ham", "hh_kc_mat", "hh_rong_mui", "hh_cao_mui"]
TEN_KET_CAU = ["kc_lbp_cam", "kc_long_may"]
TEN_MAU = [f"ms_h{i}_s{j}" for i in range(SO_O_H) for j in range(SO_O_S)]
TEN_COT = TEN_HINH_HOC + TEN_KET_CAU + TEN_MAU

BO = {"hinh_hoc": slice(0, 5), "ket_cau": slice(5, 7), "mau_sac": slice(7, 39)}

TEN_DAC_TRUNG = (["Tỉ lệ khung mặt", "Tỉ lệ gò má trên quai hàm", "Tỉ lệ khoảng cách hai mắt",
                  "Tỉ lệ độ rộng cánh mũi", "Tỉ lệ chiều cao mũi",
                  "Phương sai LBP vùng cằm - miệng", "Mật độ lông mày"]
                 + [f"Color Histogram vùng da, ô H{i} - ô S{j}" for i in range(SO_O_H) for j in range(SO_O_S)])

VAI_TRO = ["tuong_dong"] * 2 + ["khac_biet"] * 5 + ["tuong_dong"] * 32


def dac_trung_hinh_hoc(moc):
    trai, phai = XL.tam_hai_mat(moc)
    rong_mat = XL.khoang_cach_diem(moc[0], moc[16])           # bề rộng mặt ngang thái dương
    cao_mat = abs(moc[27][1] - moc[8][1])        # chiều cao từ gốc mũi đến đỉnh cằm
    rong_ham = XL.khoang_cach_diem(moc[4], moc[12])           # bề rộng hai góc quai hàm
    kc_mat = XL.khoang_cach_diem(trai, phai)                  # khoảng cách hai tâm mắt
    rong_mui = XL.khoang_cach_diem(moc[31], moc[35])          # bề ngang hai cánh mũi
    cao_mui = abs(moc[27][1] - moc[33][1])       # chiều dài mũi
    x0 = rong_mat / cao_mat
    x1 = rong_mat / rong_ham
    x2 = kc_mat / rong_mat
    x3 = rong_mui / kc_mat
    x4 = cao_mui / cao_mat
    return [x0, x1, x2, x3, x4]




def vung_cam(moc):
    return XL.mat_na_da_giac(moc[[33, 54, 12, 8, 4, 48]])




def vung_long_may(moc):
    trai, phai = XL.tam_hai_mat(moc)
    noi = 0.15 * XL.khoang_cach_diem(trai, phai)
    ys, xs = np.mgrid[0:XL.CANH_ANH, 0:XL.CANH_ANH]
    vung = []
    for nhom in (moc[17:22], moc[22:27]):        # lông mày trái ảnh, rồi phải ảnh
        x1, x2 = nhom[:, 0].min(), nhom[:, 0].max()
        y1, y2 = nhom[:, 1].min() - noi, nhom[:, 1].max() + noi
        vung.append((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2))
    return vung




def vung_da(moc):
    trai, phai = XL.tam_hai_mat(moc)
    d = XL.khoang_cach_diem(trai, phai)
    ma = XL.mat_na_da_giac(moc[[1, 2, 3, 31, 40, 41]]) | XL.mat_na_da_giac(moc[[15, 14, 13, 35, 47, 46]])
    ys, xs = np.mgrid[0:XL.CANH_ANH, 0:XL.CANH_ANH]
    dinh = moc[17:27, 1].min()                   # đỉnh cao nhất của hai lông mày
    tran = (xs >= moc[19, 0]) & (xs <= moc[24, 0]) & (ys >= dinh - 0.45 * d) & (ys <= dinh - 0.10 * d)
    return ma | tran




def dac_trung_ket_cau(xam, moc, co_du_lieu):
    ma = XL.ma_lbp(xam)

    # X5: phương sai LBP trong vùng cằm - miệng
    cam = vung_cam(moc) & co_du_lieu
    lbp_cam = float(np.var(ma[cam]))

    # X6: mật độ lông mày, tính riêng từng bên rồi lấy trung bình
    mat_do = []
    for vung in vung_long_may(moc):
        vung = vung & co_du_lieu
        if vung.sum() == 0:                      # vùng rơi hết ra ngoài ảnh: bỏ qua bên này
            continue
        xam_vung = xam[vung]
        nguong = XL.nguong_otsu(xam_vung)
        soi = (xam_vung <= nguong) & (ma[vung] != 0) & (ma[vung] != 255)
        mat_do.append(soi.sum() / float(vung.sum()))
    long_may = float(np.mean(mat_do)) if mat_do else 0.0
    return [lbp_cam, long_may]




def o_hs(h, s):
    o_h = np.floor(h / (H_MAX / SO_O_H)).astype(int)            # H / 5 độ -> chỉ số ô
    o_h = np.where(h >= 330.0, 0, np.clip(o_h, 0, SO_O_H - 1))
    o_s = np.clip(np.floor(s * SO_O_S).astype(int), 0, SO_O_S - 1)
    return o_h, o_s




def dac_trung_mau(rgb, moc, co_du_lieu):
    da = vung_da(moc) & co_du_lieu
    h, s, _ = XL.rgb_sang_hsv(rgb[da])
    o_h, o_s = o_hs(h, s)
    dem = np.bincount(o_h * SO_O_S + o_s, minlength=SO_O_H * SO_O_S).astype(np.float64)   # n_k
    return list(dem / max(dem.sum(), 1.0))                                                 # n_k / N




def trich_vector(rgb, xam, moc):
    moc = np.asarray(moc, dtype=np.float64)
    co_du_lieu = ~(rgb == 255).all(axis=2)       # True = điểm có dữ liệu thật (không phải nền trắng)
    v = dac_trung_hinh_hoc(moc) + dac_trung_ket_cau(xam, moc, co_du_lieu) + dac_trung_mau(rgb, moc, co_du_lieu)
    return np.array(v, dtype=np.float64)




def doc_anh_da_xu_ly(ma):
    rgb = cv2.imread(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), cv2.IMREAD_COLOR)[:, :, ::-1]
    return rgb, np.round(XL.chuyen_xam(rgb)).astype(np.uint8)




def doc_diem_moc():
    with open(XL.TEP_DIEM_MOC, newline="") as f:
        ds_dong = list(csv.reader(f))[1:]           # bỏ dòng tiêu đề
    return {r[0]: np.array(r[1:], dtype=np.float64).reshape(68, 2) for r in ds_dong}




def chay():
    ds_moc = doc_diem_moc()
    with open(XL.TEP_DAC_TRUNG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ma_anh"] + TEN_COT)
        for ma in sorted(ds_moc):
            kq = TXL.xu_ly_mot_anh(os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            w.writerow([ma] + [f"{x:.6f}" for x in trich_vector(kq["rgb"], kq["xam"], kq["moc"])])
    print(f"Trich dac trung xong: {len(ds_moc)} anh x {len(TEN_COT)} chieu.")
    return len(ds_moc)


if __name__ == "__main__":
    chay()
