import sys
import json
import numpy as np

import xu_ly_anh as XL
import tien_xu_ly as TXL
import trich_rut as TR
import csdl as CSDL

SO_KET_QUA = 5
TRONG_SO = {"hinh_hoc": 1 / 3, "ket_cau": 1 / 3, "mau_sac": 1 / 3}


def doc_vector_csdl():
    # mở kết nối, đọc toàn bộ vector rồi luôn đóng lại
    con = CSDL.ket_noi()
    try:
        return CSDL.doc_dac_trung(con)
    finally:
        con.close()




def tinh_min_max(X):
    # min, max theo từng cột, tức từng đặc trưng trên mọi ảnh
    mn, mx = X.min(axis=0), X.max(axis=0)
    # lưu lại để ảnh truy vấn dùng chung bộ min, max này
    with open(XL.TEP_MIN_MAX, "w", encoding="utf-8") as f:
        json.dump({"ten": TR.TEN_COT, "min": mn.tolist(), "max": mx.tolist()}, f, indent=1)
    return mn, mx




def doc_min_max():
    # lấy min, max từ min_max.json
    return CSDL.doc_min_max()




def doc_trong_so():
    # trả về bản sao để nơi gọi có sửa cũng không đổi trọng số gốc
    return dict(TRONG_SO)




def chuan_hoa(X, mn, mx):
    rong = mx - mn                                   # độ rộng khoảng giá trị của từng chiều
    chia = np.where(rong == 0, 1.0, rong)            # tránh chia cho 0
    x_moi = (X - mn) / chia * (rong != 0)            # chiều có max = min thì nhân 0
    return np.clip(x_moi, 0.0, 1.0)                  # kẹp về [0; 1]




def khoang_cach(q, Xn, trong_so):
    # q: vector truy vấn, Xn: ma trận CSDL, cả hai đã chuẩn hóa
    d_bo = {}
    for ten, vt in TR.BO.items():                     # vt: vị trí các cột của bộ trong vector 39 chiều
        hieu = Xn[:, vt] - q[vt]                     # hiệu từng đặc trưng, mọi ảnh cùng lúc
        so_chieu = hieu.shape[1]
        # khoảng cách Euclid của bộ, chia căn số chiều để bộ nhiều chiều không lấn át
        d_bo[ten] = np.sqrt((hieu ** 2).sum(axis=1)) / np.sqrt(so_chieu)
    # gộp 3 bộ theo trọng số thành một khoảng cách chung
    D = sum(trong_so[ten] * d_bo[ten] for ten in TR.BO)
    return D, d_bo




def xep_hang(v, bo_qua=None, trong_so=None):
    # 1. nạp vector của mọi ảnh, min, max và trọng số
    ds_ma, X = doc_vector_csdl()
    mn, mx = doc_min_max()
    if trong_so is None:
        trong_so = doc_trong_so()
    # 2. chuẩn hóa ảnh truy vấn và CSDL bằng cùng một bộ min, max
    q, Xn = chuan_hoa(v, mn, mx), chuan_hoa(X, mn, mx)
    # 3. tính khoảng cách tới mọi ảnh, rồi đổi sang độ giống S: D = 0 thì S = 1
    D, d_bo = khoang_cach(q, Xn, trong_so)
    S = 1.0 / (1.0 + D)
    # 4. bỏ chính ảnh truy vấn (nếu nó nằm trong CSDL), xếp hạng và lấy 5 ảnh đầu
    con_lai = np.array([m != bo_qua for m in ds_ma])                 # True = ảnh được xét
    thu_tu = np.argsort(-S, kind="stable")                         # chỉ số ảnh, S giảm dần
    top = [i for i in thu_tu if con_lai[i]][:SO_KET_QUA]
    return dict(ds_ma=ds_ma, X=X, mn=mn, mx=mx, Xn=Xn, q=q, trong_so=trong_so, d_bo=d_bo, D=D, S=S,
                top=top, con_lai=con_lai)




def tim_theo_vector(v, bo_qua=None):
    # xếp hạng rồi gom thông tin của 5 ảnh đầu: mã ảnh, S, D và khoảng cách từng bộ
    xh = xep_hang(v, bo_qua)
    ket_qua = []
    for i in xh["top"]:
        ket_qua.append({"ma_anh": xh["ds_ma"][i], "S": float(xh["S"][i]), "D": float(xh["D"][i]),
                        "D_hinh_hoc": float(xh["d_bo"]["hinh_hoc"][i]),
                        "D_ket_cau": float(xh["d_bo"]["ket_cau"][i]),
                        "D_mau_sac": float(xh["d_bo"]["mau_sac"][i])})
    return ket_qua




def tim_theo_anh(tep):
    # tiền xử lý ảnh truy vấn, không đạt thì dừng
    kq = TXL.xu_ly_mot_anh(tep)
    if not kq["dat"]:
        return kq, None, None
    # trích vector 39 chiều rồi tìm trong CSDL
    v = TR.trich_vector(kq["rgb"], kq["xam"], kq["moc"])
    return kq, v, tim_theo_vector(v)


if __name__ == "__main__":
    kq, v, top = tim_theo_anh(sys.argv[1])
    if top is None:
        print("Anh truy van khong dat tien xu ly:", kq["ly_do"])
    else:
        for i, r in enumerate(top, start=1):
            print(f"{i}. {r['ma_anh']}  S={r['S']:.4f}  D={r['D']:.4f}  "
                  f"(hinh hoc {r['D_hinh_hoc']:.4f}, ket cau {r['D_ket_cau']:.4f}, mau {r['D_mau_sac']:.4f})")
