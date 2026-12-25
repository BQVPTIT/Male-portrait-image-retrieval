import os
import numpy as np

THU_MUC_GOC = os.path.dirname(os.path.abspath(__file__))
THU_MUC_ANH_GOC = os.path.join(THU_MUC_GOC, "data", "anh256")
THU_MUC_TIEN_XU_LY = os.path.join(THU_MUC_GOC, "data", "tien_xu_ly")
THU_MUC_DA_CAN_CHINH = os.path.join(THU_MUC_TIEN_XU_LY, "da_can_chinh")
TEP_DIEM_MOC = os.path.join(THU_MUC_TIEN_XU_LY, "diem_moc.csv")
TEP_NHAT_KY = os.path.join(THU_MUC_TIEN_XU_LY, "nhat_ky.csv")
TEP_DAC_TRUNG = os.path.join(THU_MUC_GOC, "data", "dac_trung.csv")
TEP_MIN_MAX = os.path.join(THU_MUC_GOC, "data", "min_max.json")
TEP_CSDL = os.path.join(THU_MUC_GOC, "data", "khuon_mat.db")
TEP_MO_HINH = os.path.join(THU_MUC_GOC, "models", "shape_predictor_68_face_landmarks.dat")

CANH_ANH = 256
TAM_ANH = CANH_ANH / 2.0

D_MAT = 64.0
MAT_X = 128.0
MAT_Y = 100.0


def chuyen_xam(rgb):
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]




def loc_laplace(xam):
    g = xam.astype(np.float64)
    tam = g[1:-1, 1:-1]
    tren, duoi = g[:-2, 1:-1], g[2:, 1:-1]
    trai, phai = g[1:-1, :-2], g[1:-1, 2:]
    return tren + trai + phai + duoi - 4.0 * tam




def phuong_sai_laplace(xam):
    L = loc_laplace(xam)
    return float(np.mean((L - L.mean()) ** 2))




def noi_suy_song_tuyen(anh, xs, ys, nen=255.0):
    anh = anh.astype(np.float64)
    h, w = anh.shape[:2]
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    a = xs - x0
    b = ys - y0
    trong = (x0 >= 0) & (y0 >= 0) & (x0 + 1 <= w - 1) & (y0 + 1 <= h - 1)
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    if anh.ndim == 3:
        a = a[..., None]
        b = b[..., None]
        trong = trong[..., None]
    f = ((1 - a) * (1 - b) * anh[y0, x0] + a * (1 - b) * anh[y0, x0 + 1]
         + (1 - a) * b * anh[y0 + 1, x0] + a * b * anh[y0 + 1, x0 + 1])
    return np.where(trong, f, nen)




def can_chinh_diem(moc, theta, s, m):
    moc = np.asarray(moc, dtype=np.float64)
    c, si = np.cos(theta), np.sin(theta)
    dx = moc[:, 0] - m[0]
    dy = moc[:, 1] - m[1]
    x_moi = s * (c * dx + si * dy) + MAT_X
    y_moi = s * (-si * dx + c * dy) + MAT_Y
    return np.stack([x_moi, y_moi], axis=1)




def can_chinh_anh(anh, theta, s, m, nen=255.0):
    ys, xs = np.mgrid[0:CANH_ANH, 0:CANH_ANH].astype(np.float64)
    c, si = np.cos(theta), np.sin(theta)
    x_goc = (c * (xs - MAT_X) - si * (ys - MAT_Y)) / s + m[0]
    y_goc = (si * (xs - MAT_X) + c * (ys - MAT_Y)) / s + m[1]
    return noi_suy_song_tuyen(anh, x_goc, y_goc, nen)




def mat_na_da_giac(moc, kich_thuoc=(CANH_ANH, CANH_ANH)):
    moc = np.asarray(moc, dtype=np.float64)
    ys, xs = np.mgrid[0:kich_thuoc[0], 0:kich_thuoc[1]].astype(np.float64)
    trong = np.zeros(kich_thuoc, dtype=bool)
    n = len(moc)
    for i in range(n):
        x1, y1 = moc[i]
        x2, y2 = moc[(i + 1) % n]
        if y1 == y2:
            continue
        giua = (y1 > ys) != (y2 > ys)
        x_giao = x1 + (ys - y1) * (x2 - x1) / (y2 - y1)
        trong ^= giua & (xs < x_giao)
    return trong




def rgb_sang_hsv(rgb):
    x = rgb.astype(np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(axis=-1)
    mn = x.min(axis=-1)
    delta = mx - mn
    d = np.where(delta == 0, 1.0, delta)
    h = np.where(mx == r, ((g - b) / d) % 6.0,
                 np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    h = np.where(delta == 0, 0.0, 60.0 * h)
    s = np.where(mx == 0, 0.0, delta / np.where(mx == 0, 1.0, mx))
    return h, s, mx




def ma_lbp(xam):
    g = xam.astype(np.float64)
    tam = g[1:-1, 1:-1]
    h, w = g.shape
    lech = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    ma = np.zeros(tam.shape, dtype=np.int32)
    for p, (dy, dx) in enumerate(lech):
        lan_can = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        ma += (lan_can >= tam).astype(np.int32) << p
    ket_qua = np.zeros((h, w), dtype=np.int32)
    ket_qua[1:-1, 1:-1] = ma
    return ket_qua




def nguong_otsu(gia_tri):
    v = np.clip(np.round(gia_tri), 0, 255).astype(int).ravel()
    luoc_do = np.bincount(v, minlength=256).astype(np.float64)
    p = luoc_do / luoc_do.sum()
    muc = np.arange(256)
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    tong0 = np.cumsum(p * muc)
    ok = (w0 > 0) & (w1 > 0)
    mu0 = np.where(ok, tong0 / np.where(ok, w0, 1), 0)
    mu1 = np.where(ok, (tong0[-1] - tong0) / np.where(ok, w1, 1), 0)
    sigma_b = np.where(ok, w0 * w1 * (mu0 - mu1) ** 2, -1.0)
    return int(np.argmax(sigma_b))




def khoang_cach_diem(p, q):
    return float(np.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2))




def tam_hai_mat(moc):
    moc = np.asarray(moc, dtype=np.float64)
    return moc[36:42].mean(axis=0), moc[42:48].mean(axis=0)
