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
    # đo 6 khoảng cách trên khuôn mặt (pixel)
    trai, phai = XL.tam_hai_mat(moc)
    rong_mat = XL.khoang_cach_diem(moc[0], moc[16])           # bề rộng mặt ngang thái dương
    cao_mat = abs(moc[27][1] - moc[8][1])        # chiều cao từ gốc mũi đến đỉnh cằm
    rong_ham = XL.khoang_cach_diem(moc[4], moc[12])           # bề rộng hai góc quai hàm
    kc_mat = XL.khoang_cach_diem(trai, phai)                  # khoảng cách hai tâm mắt
    rong_mui = XL.khoang_cach_diem(moc[31], moc[35])          # bề ngang hai cánh mũi
    cao_mui = abs(moc[27][1] - moc[33][1])       # chiều dài mũi
    # chia các khoảng cách cho nhau thành tỉ số, không phụ thuộc cỡ mặt
    x0 = rong_mat / cao_mat
    x1 = rong_mat / rong_ham
    x2 = kc_mat / rong_mat
    x3 = rong_mui / kc_mat
    x4 = cao_mui / cao_mat
    return [x0, x1, x2, x3, x4]




def vung_cam(moc):
    # đa giác qua chân mũi (33), hai khóe miệng (54, 48), hai bên hàm (12, 4) và đỉnh cằm (8)
    return XL.mat_na_da_giac(moc[[33, 54, 12, 8, 4, 48]])




def vung_long_may(moc):
    # độ nới trên, dưới tỉ lệ với khoảng cách hai mắt
    trai, phai = XL.tam_hai_mat(moc)
    noi = 0.15 * XL.khoang_cach_diem(trai, phai)
    # tọa độ hàng, cột của mọi điểm ảnh
    ys, xs = np.mgrid[0:XL.CANH_ANH, 0:XL.CANH_ANH]
    vung = []
    for nhom in (moc[17:22], moc[22:27]):        # lông mày trái ảnh, rồi phải ảnh
        # hình chữ nhật bao 5 điểm mốc của một bên lông mày
        x1, x2 = nhom[:, 0].min(), nhom[:, 0].max()
        y1, y2 = nhom[:, 1].min() - noi, nhom[:, 1].max() + noi
        # True tại các điểm nằm trong hình chữ nhật
        vung.append((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2))
    return vung




def vung_da(moc):
    # khoảng cách hai mắt làm đơn vị đo
    trai, phai = XL.tam_hai_mat(moc)
    d = XL.khoang_cach_diem(trai, phai)
    # hai đa giác má trái và má phải
    ma = XL.mat_na_da_giac(moc[[1, 2, 3, 31, 40, 41]]) | XL.mat_na_da_giac(moc[[15, 14, 13, 35, 47, 46]])
    # trán: hình chữ nhật nằm phía trên lông mày
    ys, xs = np.mgrid[0:XL.CANH_ANH, 0:XL.CANH_ANH]
    dinh = moc[17:27, 1].min()                   # đỉnh cao nhất của hai lông mày
    tran = (xs >= moc[19, 0]) & (xs <= moc[24, 0]) & (ys >= dinh - 0.45 * d) & (ys <= dinh - 0.10 * d)
    # vùng da = hai má hợp với trán
    return ma | tran




def dac_trung_ket_cau(xam, moc, co_du_lieu):
    # mã LBP (0..255) của từng điểm ảnh
    ma = XL.ma_lbp(xam)

    # X5: phương sai LBP trong vùng cằm - miệng
    cam = vung_cam(moc) & co_du_lieu
    # mã LBP trong vùng càng phân tán thì bề mặt càng nhiều chi tiết
    lbp_cam = float(np.var(ma[cam]))

    # X6: mật độ lông mày, tính riêng từng bên rồi lấy trung bình
    mat_do = []
    for vung in vung_long_may(moc):
        vung = vung & co_du_lieu
        if vung.sum() == 0:                      # vùng rơi hết ra ngoài ảnh: bỏ qua bên này
            continue
        # ngưỡng Otsu tách điểm tối (lông) với điểm sáng (da) trong vùng này
        xam_vung = xam[vung]
        nguong = XL.nguong_otsu(xam_vung)
        # điểm lông mày: tối hơn ngưỡng và mã LBP không phải 0 hay 255 (8 bit giống hệt nhau)
        soi = (xam_vung <= nguong) & (ma[vung] != 0) & (ma[vung] != 255)
        # mật độ = số điểm lông mày / số điểm của vùng
        mat_do.append(soi.sum() / float(vung.sum()))
    long_may = float(np.mean(mat_do)) if mat_do else 0.0
    return [lbp_cam, long_may]




def o_hs(h, s):
    o_h = np.floor(h / (H_MAX / SO_O_H)).astype(int)            # H / 5 độ -> chỉ số ô
    # H từ 330 độ trở lên là đỏ, gộp vào ô 0; H vượt dải chia thì vào ô cuối
    o_h = np.where(h >= 330.0, 0, np.clip(o_h, 0, SO_O_H - 1))
    # S trong [0; 1] chia đều 4 ô, mỗi ô rộng 0,25
    o_s = np.clip(np.floor(s * SO_O_S).astype(int), 0, SO_O_S - 1)
    return o_h, o_s




def dac_trung_mau(rgb, moc, co_du_lieu):
    # chỉ lấy các điểm da có dữ liệu thật
    da = vung_da(moc) & co_du_lieu
    # đổi sang HSV, bỏ kênh V (độ sáng), rồi tìm ô H, ô S của từng điểm
    h, s, _ = XL.rgb_sang_hsv(rgb[da])
    o_h, o_s = o_hs(h, s)
    # đánh số ô k = ô H x 4 + ô S, đếm số điểm rơi vào từng ô trong 32 ô
    dem = np.bincount(o_h * SO_O_S + o_s, minlength=SO_O_H * SO_O_S).astype(np.float64)   # n_k
    return list(dem / max(dem.sum(), 1.0))                                                 # n_k / N




def trich_vector(rgb, xam, moc):
    moc = np.asarray(moc, dtype=np.float64)
    co_du_lieu = ~(rgb == 255).all(axis=2)       # True = điểm có dữ liệu thật (không phải nền trắng)
    # ghép 5 hình học + 2 kết cấu + 32 màu sắc thành vector 39 chiều
    v = dac_trung_hinh_hoc(moc) + dac_trung_ket_cau(xam, moc, co_du_lieu) + dac_trung_mau(rgb, moc, co_du_lieu)
    return np.array(v, dtype=np.float64)




def doc_anh_da_xu_ly(ma):
    # đọc ảnh đã xử lý (đổi B, G, R sang R, G, B) kèm ảnh xám của nó
    rgb = cv2.imread(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), cv2.IMREAD_COLOR)[:, :, ::-1]
    return rgb, np.round(XL.chuyen_xam(rgb)).astype(np.uint8)




def doc_diem_moc():
    with open(XL.TEP_DIEM_MOC, newline="") as f:
        ds_dong = list(csv.reader(f))[1:]           # bỏ dòng tiêu đề
    # mã ảnh -> ma trận 68 x 2 điểm mốc
    return {r[0]: np.array(r[1:], dtype=np.float64).reshape(68, 2) for r in ds_dong}




def chay():
    # chỉ các ảnh đạt tiền xử lý mới có trong tệp điểm mốc
    ds_moc = doc_diem_moc()
    with open(XL.TEP_DAC_TRUNG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ma_anh"] + TEN_COT)
        for ma in sorted(ds_moc):
            # xử lý lại từ ảnh gốc, giống hệt cách làm với ảnh truy vấn
            kq = TXL.xu_ly_mot_anh(os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            # ghi giá trị gốc (chưa chuẩn hóa), 6 chữ số thập phân
            w.writerow([ma] + [f"{x:.6f}" for x in trich_vector(kq["rgb"], kq["xam"], kq["moc"])])
    print(f"Trich dac trung xong: {len(ds_moc)} anh x {len(TEN_COT)} chieu.")
    return len(ds_moc)


if __name__ == "__main__":
    chay()
