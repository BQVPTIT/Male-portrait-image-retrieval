"""
tim_kiem.py - Chuẩn hóa đặc trưng và tìm 5 ảnh giống ảnh truy vấn nhất (Báo cáo 2, Phần 4).

- Quy trình tìm kiếm:
  + 1. Chuẩn hóa min-max từng chiều: x' = (x - min) / (max - min)
       (min, max tính một lần trên toàn CSDL, lưu ở data/min_max.json)
  + 2. Khoảng cách từng bộ: D_bộ = căn(tổng (q'_i - x'_i)^2) / căn(n_bộ), n = 5, 2, 32
  + 3. Khoảng cách chung: D = (D_hình_học + D_kết_cấu + D_màu_sắc) / 3   (TRONG_SO = 1/3)
  + 4. Độ tương đồng: S = 1 / (1 + D)   (D = 0 thì S = 1; D càng lớn S càng nhỏ)
  + 5. Sắp xếp S giảm dần, lấy 5 ảnh đầu.
- Vector đặc trưng đọc từ bảng dac_trung của CSDL SQLite (csdl.py).
- Chạy:  python tim_kiem.py duong_dan_anh_truy_van.jpg
"""
import sys
import json
import numpy as np

import xu_ly_anh as XL
import tien_xu_ly as TXL
import trich_rut as TR
import csdl as CSDL

SO_KET_QUA = 5
TRONG_SO = {"hinh_hoc": 1 / 3, "ket_cau": 1 / 3, "mau_sac": 1 / 3}    # Báo cáo 2, Phần 4 mục 2.4


def doc_vector_csdl():
    """
    - File: tim_kiem.py. Dùng để: lấy toàn bộ vector đặc trưng từ CSDL.
    - Dựa trên: mở kết nối CSDL.ket_noi(), gọi doc_dac_trung rồi đóng trong khối finally.
    - Ứng dụng: cung cấp ma trận đặc trưng để so khớp truy vấn và tính min, max.
    - Cách khác: đọc thẳng từ dac_trung.csv (không qua CSDL).
    """
    con = CSDL.ket_noi()
    try:
        return CSDL.doc_dac_trung(con)
    finally:
        con.close()




def tinh_min_max(X):
    """
    - File: tim_kiem.py. Dùng để: tính và lưu min, max từng chiều đặc trưng.
    - Dựa trên: lấy min, max theo cột (axis=0) và ghi vào data/min_max.json.
    - Ứng dụng: tạo bộ tham số chuẩn hóa cố định dùng chung cho CSDL và truy vấn.
    - Cách khác: chuẩn hóa Z-score (lưu trung bình và độ lệch chuẩn).
    """
    mn, mx = X.min(axis=0), X.max(axis=0)
    with open(XL.TEP_MIN_MAX, "w", encoding="utf-8") as f:
        json.dump({"ten": TR.TEN_COT, "min": mn.tolist(), "max": mx.tolist()}, f, indent=1)
    return mn, mx




def doc_min_max():
    """
    - File: tim_kiem.py. Dùng để: đọc lại bộ tham số min, max đã lưu.
    - Dựa trên: gọi csdl.doc_min_max() từ data/min_max.json cố định.
    - Ứng dụng: đảm bảo vector truy vấn và CSDL dùng chung một thang đo ở xep_hang và danh_gia.py.
    - Cách khác: truy vấn lại MIN(), MAX() mỗi lượt tìm kiếm.
    """
    return CSDL.doc_min_max()




def doc_trong_so():
    """
    - File: tim_kiem.py. Dùng để: lấy bản sao trọng số của 3 bộ đặc trưng.
    - Dựa trên: hằng số TRONG_SO (mỗi bộ 1/3 vì các bộ đã chuẩn hóa về [0; 1]).
    - Ứng dụng: cộng gộp D_hinh_hoc, D_ket_cau, D_mau_sac thành khoảng cách D.
    - Cách khác: đặt trọng số màu 0,5 hoặc tìm kiếm 2 tầng.
    """
    return dict(TRONG_SO)




def chuan_hoa(X, mn, mx):
    """
    - File: tim_kiem.py. Dùng để: chuẩn hóa min-max các đặc trưng về [0; 1].
    - Dựa trên: x' = (x - min)/(max - min), gán 0 nếu max = min và kẹp vào [0; 1].
    - Ứng dụng: cân bằng thang đo giữa các đặc trưng biên độ chênh lệch lớn như X5.
    - Cách khác: chuẩn hóa Z-score (không giới hạn trong [0; 1]).
    """
    rong = mx - mn                                   # độ rộng khoảng giá trị của từng chiều
    chia = np.where(rong == 0, 1.0, rong)            # tránh chia cho 0
    x_moi = (X - mn) / chia * (rong != 0)            # chiều có max = min thì nhân 0
    return np.clip(x_moi, 0.0, 1.0)                  # kẹp về [0; 1]




def khoang_cach(q, Xn, trong_so):
    """
    - File: tim_kiem.py. Dùng để: tính khoảng cách từ ảnh truy vấn đến toàn bộ CSDL.
    - Dựa trên: khoảng cách Euclid chuẩn hóa theo căn số chiều từng bộ rồi nhân trọng số gộp lại.
    - Ứng dụng: tránh bộ 32 chiều màu lấn át bộ 2 chiều kết cấu và giải thích độ giống từng bộ.
    - Cách khác: độ đo cosine hoặc Manhattan L1.
    """
    d_bo = {}
    for ten, vt in TR.BO.items():                     # vt: vị trí các cột của bộ trong vector 39 chiều
        hieu = Xn[:, vt] - q[vt]                     # hiệu từng đặc trưng, mọi ảnh cùng lúc
        so_chieu = hieu.shape[1]
        d_bo[ten] = np.sqrt((hieu ** 2).sum(axis=1)) / np.sqrt(so_chieu)
    D = sum(trong_so[ten] * d_bo[ten] for ten in TR.BO)
    return D, d_bo




def xep_hang(v, bo_qua=None, trong_so=None):
    """
    - File: tim_kiem.py. Dùng để: xếp hạng CSDL theo vector truy vấn và giữ số liệu trung gian.
    - Dựa trên: chuẩn hóa -> khoảng cách -> S = 1/(1 + D) -> argsort(-S) lấy SO_KET_QUA (5) ảnh đầu.
    - Ứng dụng: phục vụ cả lấy top-5 và hiển thị thế số chi tiết trên giao diện.
    - Cách khác: cấu trúc cây k-d hoặc phân cụm tìm kiếm gần đúng.
    """
    ds_ma, X = doc_vector_csdl()
    mn, mx = doc_min_max()
    if trong_so is None:
        trong_so = doc_trong_so()
    q, Xn = chuan_hoa(v, mn, mx), chuan_hoa(X, mn, mx)
    D, d_bo = khoang_cach(q, Xn, trong_so)
    S = 1.0 / (1.0 + D)
    con_lai = np.array([m != bo_qua for m in ds_ma])                 # True = ảnh được xét
    thu_tu = np.argsort(-S, kind="stable")                         # chỉ số ảnh, S giảm dần
    top = [i for i in thu_tu if con_lai[i]][:SO_KET_QUA]
    return dict(ds_ma=ds_ma, X=X, mn=mn, mx=mx, Xn=Xn, q=q, trong_so=trong_so, d_bo=d_bo, D=D, S=S,
                top=top, con_lai=con_lai)




def tim_theo_vector(v, bo_qua=None):
    """
    - File: tim_kiem.py. Dùng để: trả về 5 ảnh giống nhất với vector đặc trưng gốc.
    - Dựa trên: gọi xep_hang rồi rút gọn thành danh sách dict gồm mã ảnh, S, D và D từng bộ.
    - Ứng dụng: dùng cho tim_theo_anh và phép thử đánh giá.
    - Cách khác: trả về toàn bộ 1005 ảnh rồi lọc sau.
    """
    xh = xep_hang(v, bo_qua)
    ket_qua = []
    for i in xh["top"]:
        ket_qua.append({"ma_anh": xh["ds_ma"][i], "S": float(xh["S"][i]), "D": float(xh["D"][i]),
                        "D_hinh_hoc": float(xh["d_bo"]["hinh_hoc"][i]),
                        "D_ket_cau": float(xh["d_bo"]["ket_cau"][i]),
                        "D_mau_sac": float(xh["d_bo"]["mau_sac"][i])})
    return ket_qua




def tim_theo_anh(tep):
    """
    - File: tim_kiem.py. Dùng để: thực hiện truy vấn từ tệp ảnh đầu vào đến top-5 kết quả.
    - Dựa trên: chạy tiền xử lý B1–B6 -> trích vector 39 chiều -> gọi tim_theo_vector.
    - Ứng dụng: chạy tìm kiếm nhanh qua dòng lệnh python tim_kiem.py.
    - Cách khác: bỏ qua bước kiểm tra ảnh truy vấn (dễ cho kết quả sai).
    """
    kq = TXL.xu_ly_mot_anh(tep)
    if not kq["dat"]:
        return kq, None, None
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
