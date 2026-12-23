"""
csdl.py - CSDL quan hệ (SQLite) quản trị đặc trưng của ảnh.

Hai bảng:
    anh        ma_anh (PK), duong_dan (UNIQUE), rong, cao, dinh_dang, ngay_nap
               -> đặc trưng tổng quát của ảnh; ảnh gốc lưu ngoài CSDL, bảng chỉ giữ đường dẫn
    dac_trung  ma_anh (PK, đồng thời FK -> anh) + 39 cột REAL đặt tên theo trich_rut.TEN_COT
               -> đặc trưng nội dung, mỗi hàng là một vector 39 chiều, lưu GIÁ TRỊ GỐC

Quan hệ: anh 1 - 1 dac_trung qua ma_anh (khóa chính của dac_trung đồng thời là khóa ngoại).

Tham số dùng khi tìm kiếm, không phải dữ liệu của từng ảnh nên không lưu thành bảng:
    min, max của 39 cột  -> data/min_max.json (tính trên toàn CSDL, them_anh tự tính lại khi có ảnh mới;
                            dùng chung cho ảnh truy vấn; kiem_tra đối chiếu với SELECT MIN(), MAX())
    trọng số 3 bộ (1/3)  -> hằng số tim_kiem.TRONG_SO
    tên, vai trò X0-X38  -> hằng số trich_rut.TEN_DAC_TRUNG, trich_rut.VAI_TRO

SQLite: cả CSDL là một tệp data/khuon_mat.db, đọc ghi bằng thư viện chuẩn sqlite3 của Python,
không cần máy chủ. Câu lệnh SQL (CREATE TABLE, INSERT, SELECT, khóa chính, khóa ngoại) giống MySQL.

Chạy:  python csdl.py      (tạo lại CSDL từ data/dac_trung.csv + data/min_max.json rồi kiểm tra)
"""
import os
import csv
import json
import shutil
import sqlite3
import datetime
import numpy as np
import cv2

import xu_ly_anh as XL
import tien_xu_ly as TXL
import trich_rut as TR

# ---------------------------------------------------------------- lệnh tạo bảng
COT_DAC_TRUNG = ",\n".join(f"    {ten:<13} REAL NOT NULL" for ten in TR.TEN_COT)

DDL = f"""
CREATE TABLE anh (
    ma_anh     TEXT PRIMARY KEY,                   -- man_0001
    duong_dan  TEXT NOT NULL UNIQUE,               -- data/anh256/man_0001.jpg
    rong       INTEGER NOT NULL CHECK (rong > 0),  -- 256
    cao        INTEGER NOT NULL CHECK (cao > 0),   -- 256
    dinh_dang  TEXT NOT NULL CHECK (dinh_dang = 'JPG'),
    ngay_nap   TEXT NOT NULL                       -- ngày nạp vào CSDL, dạng YYYY-MM-DD
);

CREATE TABLE dac_trung (
    ma_anh        TEXT PRIMARY KEY REFERENCES anh(ma_anh),
{COT_DAC_TRUNG}
);
"""


# ---------------------------------------------------------------- kết nối
def ket_noi(tep_csdl=XL.TEP_CSDL):
    """
    - File: csdl.py. Dùng để: mở kết nối tới tệp CSDL SQLite.
    - Dựa trên: sqlite3.connect kết hợp bật PRAGMA foreign_keys = ON mỗi lần mở.
    - Ứng dụng: điểm kết nối chung bảo đảm ràng buộc khóa ngoại luôn hoạt động.
    - Cách khác: dùng hệ quản trị có máy chủ như MySQL hoặc PostgreSQL.
    """
    con = sqlite3.connect(tep_csdl)
    con.execute("PRAGMA foreign_keys = ON")
    return con




def duong_dan_day_du(duong_dan):
    """
    - File: csdl.py. Dùng để: chuyển đường dẫn tương đối trong bảng anh thành đường dẫn đầy đủ.
    - Dựa trên: ghép thư mục gốc dự án (THU_MUC_GOC) với các phần tách theo "/".
    - Ứng dụng: hiển thị đúng ảnh khi chuyển dự án sang máy hoặc hệ điều hành khác.
    - Cách khác: lưu đường dẫn tuyệt đối (dễ hỏng khi đổi máy).
    """
    return os.path.join(XL.THU_MUC_GOC, *duong_dan.split("/"))




# ---------------------------------------------------------------- tạo và nạp CSDL
def doc_tep_dac_trung():
    """
    - File: csdl.py. Dùng để: đọc dữ liệu đặc trưng từ data/dac_trung.csv.
    - Dựa trên: kiểm tra đúng thứ tự cột TEN_COT và tách thành (danh sách mã, ma trận N x 39).
    - Ứng dụng: cung cấp dữ liệu gốc để nạp bảng dac_trung.
    - Cách khác: trích trực tiếp từ ảnh (mất khoảng 3,5 phút).
    """
    with open(XL.TEP_DAC_TRUNG, newline="") as f:
        ds_dong = list(csv.reader(f))
    assert ds_dong[0] == ["ma_anh"] + TR.TEN_COT, "dac_trung.csv khong dung thu tu TEN_COT"
    return [r[0] for r in ds_dong[1:]], np.array([r[1:] for r in ds_dong[1:]], dtype=np.float64)




def tao_csdl(tep_csdl=XL.TEP_CSDL):
    """
    - File: csdl.py. Dùng để: khởi tạo lại CSDL 2 bảng và nạp toàn bộ dữ liệu.
    - Dựa trên: chạy DDL tạo bảng, nạp anh trước dac_trung trong một giao dịch duy nhất.
    - Ứng dụng: dựng lại tệp khuon_mat.db từ dac_trung.csv và kiểm tra khớp min_max.json.
    - Cách khác: nạp từng ảnh riêng lẻ (dễ lỗi dở dang).
    """
    if os.path.exists(tep_csdl):
        os.remove(tep_csdl)
    ds_ma, X = doc_tep_dac_trung()
    with open(XL.TEP_MIN_MAX, encoding="utf-8") as f:
        p = json.load(f)
    assert p["ten"] == TR.TEN_COT, "min_max.json khong dung thu tu TEN_COT"

    con = ket_noi(tep_csdl)
    con.executescript(DDL)
    ngay = datetime.date.today().isoformat()
    cot = ", ".join(["ma_anh"] + TR.TEN_COT)
    dau_hoi = ", ".join(["?"] * (1 + len(TR.TEN_COT)))
    with con:
        for ma, v in zip(ds_ma, X):
            duong_dan = f"data/anh256/{ma}.jpg"
            rgb = TXL.doc_rgb(duong_dan_day_du(duong_dan))
            con.execute("INSERT INTO anh VALUES (?, ?, ?, ?, ?, ?)",
                        (ma, duong_dan, rgb.shape[1], rgb.shape[0], "JPG", ngay))
            con.execute(f"INSERT INTO dac_trung ({cot}) VALUES ({dau_hoi})", [ma] + v.tolist())
    con.close()
    print(f"Tao CSDL xong: {len(ds_ma)} anh -> {tep_csdl}")


# ---------------------------------------------------------------- đọc dữ liệu
# Các lệnh SELECT mà bước tìm kiếm dùng (giao_dien.py hiện lại đúng các lệnh này)
SQL_DAC_TRUNG = "SELECT ma_anh, " + ", ".join(TR.TEN_COT) + " FROM dac_trung ORDER BY ma_anh"
# min, max thật của từng cột ngay trong CSDL (dùng để đối chiếu với min_max.json)
SQL_MIN_MAX = "SELECT " + ", ".join(f"MIN({c}), MAX({c})" for c in TR.TEN_COT) + " FROM dac_trung"
SQL_ANH = "SELECT ma_anh, duong_dan, rong, cao, dinh_dang, ngay_nap FROM anh WHERE ma_anh = ?"


def doc_dac_trung(con):
    """
    - File: csdl.py. Dùng để: đọc toàn bộ vector đặc trưng từ CSDL.
    - Dựa trên: thực thi SQL_DAC_TRUNG và chuyển kết quả thành ma trận numpy.
    - Ứng dụng: nạp dữ liệu cho bước so khớp tìm kiếm và đánh giá.
    - Cách khác: truy vấn từng ảnh bằng WHERE ma_anh = ? (chậm hơn).
    """
    ds_dong = con.execute(SQL_DAC_TRUNG).fetchall()
    return [r[0] for r in ds_dong], np.array([r[1:] for r in ds_dong], dtype=np.float64)




def doc_min_max():
    """
    - File: csdl.py. Dùng để: đọc tham số min, max đã lưu của 39 đặc trưng.
    - Dựa trên: đọc data/min_max.json và kiểm tra khớp thứ tự TEN_COT.
    - Ứng dụng: dùng chung một thang chuẩn hóa min-max cho CSDL và ảnh truy vấn.
    - Cách khác: tính lại SELECT MIN(), MAX() ở mỗi lượt tìm kiếm.
    """
    with open(XL.TEP_MIN_MAX, encoding="utf-8") as f:
        p = json.load(f)
    assert p["ten"] == TR.TEN_COT, "min_max.json khong dung thu tu TEN_COT"
    return np.array(p["min"], dtype=np.float64), np.array(p["max"], dtype=np.float64)




def doc_thuoc_tinh():
    """
    - File: csdl.py. Dùng để: tổng hợp thông tin mô tả 39 đặc trưng cho giao diện.
    - Dựa trên: ghép ký hiệu X0–X38, tên tiếng Việt, nhóm bộ, vai trò và min/max.
    - Ứng dụng: hiển thị tên, phân nhóm và giải thích đặc trưng trên giao diện.
    - Cách khác: tạo thêm bảng từ điển dữ liệu riêng trong CSDL.
    """
    mn, mx = doc_min_max()
    return [dict(ten_cot=ten, ky_hieu=f"X{j}", ten_dac_trung=TR.TEN_DAC_TRUNG[j],
                 ma_bo=next(b for b, vt in TR.BO.items() if vt.start <= j < vt.stop),
                 vai_tro=TR.VAI_TRO[j], gia_tri_min=mn[j], gia_tri_max=mx[j])
            for j, ten in enumerate(TR.TEN_COT)]




def doc_anh(con, ma_anh):
    """
    - File: csdl.py. Dùng để: lấy thông tin tổng quát của một ảnh theo ma_anh.
    - Dựa trên: truy vấn tham số hóa SQL_ANH (chống SQL injection), trả về dict hoặc None.
    - Ứng dụng: lấy đường dẫn ảnh của top-5 kết quả để hiển thị.
    - Cách khác: JOIN bảng anh với dac_trung trong một lần truy vấn.
    """
    r = con.execute(SQL_ANH, (ma_anh,)).fetchone()
    return None if r is None else dict(zip(["ma_anh", "duong_dan", "rong", "cao", "dinh_dang", "ngay_nap"], r))


# ---------------------------------------------------------------- kiểm tra toàn vẹn
CAU_KIEM_TRA = [
    ("So anh", "SELECT COUNT(*) FROM anh"),
    ("So vector dac trung", "SELECT COUNT(*) FROM dac_trung"),
    ("Anh chua co vector", "SELECT COUNT(*) FROM anh a LEFT JOIN dac_trung d ON a.ma_anh = d.ma_anh "
                           "WHERE d.ma_anh IS NULL"),
    ("Vector khong thuoc anh nao", "SELECT COUNT(*) FROM dac_trung d LEFT JOIN anh a ON d.ma_anh = a.ma_anh "
                                   "WHERE a.ma_anh IS NULL"),
    ("Khoa ngoai cua dac_trung", "PRAGMA foreign_key_list(dac_trung)"),
    ("Vi pham khoa ngoai", "PRAGMA foreign_key_check"),
]


def kiem_tra(tep_csdl=XL.TEP_CSDL):
    """
    - File: csdl.py. Dùng để: kiểm tra toàn vẹn dữ liệu CSDL sau khi nạp.
    - Dựa trên: chạy CAU_KIEM_TRA (đếm số dòng, LEFT JOIN), đối chiếu tên cột, min/max và thử vi phạm FK.
    - Ứng dụng: xác nhận CSDL đạt chuẩn (DAT/KHONG DAT) cho báo cáo.
    - Cách khác: kiểm tra thủ công từng bảng.
    """
    con = ket_noi(tep_csdl)
    kq = {}
    for ten, sql in CAU_KIEM_TRA:
        kq[ten] = con.execute(sql).fetchall()
        print(f"{ten:28s}: {kq[ten]}")

    cot = [r[1] for r in con.execute("PRAGMA table_info(dac_trung)")][1:]
    print(f"{'39 cot dung TEN_COT':28s}: {cot == TR.TEN_COT}")

    mn, mx = doc_min_max()
    that = np.array(con.execute(SQL_MIN_MAX).fetchone()).reshape(-1, 2)
    min_max_dung = bool((that[:, 0] == mn).all() and (that[:, 1] == mx).all())
    print(f"{'min, max = MIN(), MAX()':28s}: {min_max_dung}")

    try:
        with con:
            con.execute("INSERT INTO dac_trung (ma_anh, " + ", ".join(TR.TEN_COT) + ") VALUES ("
                        + ", ".join(["'khong_co'"] + ["0"] * len(TR.TEN_COT)) + ")")
        tu_choi = False
    except sqlite3.IntegrityError as e:
        tu_choi = True
        print(f"{'Chen vector anh khong co':28s}: bi tu choi ({e})")
    con.close()

    dat = (kq["So anh"] == kq["So vector dac trung"] and kq["Anh chua co vector"] == [(0,)]
           and kq["Vector khong thuoc anh nao"] == [(0,)] and kq["Vi pham khoa ngoai"] == []
           and cot == TR.TEN_COT and min_max_dung and tu_choi)
    print("=> Toan ven:", "DAT" if dat else "KHONG DAT")
    return dat




# ---------------------------------------------------------------- nạp thêm ảnh
def cap_nhat_min_max(tep_csdl=XL.TEP_CSDL):
    """
    - File: csdl.py. Dùng để: tính lại min, max của 39 đặc trưng và ghi đè data/min_max.json.
    - Dựa trên: lệnh SQL_MIN_MAX (SELECT MIN, MAX từng cột) trên giá trị gốc trong bảng dac_trung.
    - Ứng dụng: them_anh tự gọi sau khi nạp ảnh, để thang chuẩn hóa luôn khớp với CSDL.
    - Cách khác: giữ min, max cũ và kẹp giá trị vượt khoảng về [0; 1].
    """
    con = ket_noi(tep_csdl)
    hang = con.execute(SQL_MIN_MAX).fetchone()
    con.close()
    mn, mx = list(hang[0::2]), list(hang[1::2])
    with open(XL.TEP_MIN_MAX, "w", encoding="utf-8") as f:
        json.dump({"ten": TR.TEN_COT, "min": mn, "max": mx}, f, indent=1)
    return mn, mx




def them_anh(tep, tep_csdl=XL.TEP_CSDL):
    """
    - File: csdl.py. Dùng để: nạp thêm một ảnh mới vào CSDL hiện có.
    - Dựa trên: chạy tiền xử lý B1–B6, trích 39 đặc trưng rồi ghi cả 2 bảng và tệp trong một giao dịch.
    - Ứng dụng: mở rộng CSDL, nạp xong tự gọi cap_nhat_min_max để cập nhật min_max.json.
    - Cách khác: chạy lại tao_csdl cho toàn bộ ảnh.
    """
    kq = TXL.xu_ly_mot_anh(tep)
    if not kq["dat"]:
        return None, kq["ly_do"]
    v = TR.trich_vector(kq["rgb"], kq["xam"], kq["moc"])

    con = ket_noi(tep_csdl)
    so_cuoi = con.execute("SELECT MAX(CAST(SUBSTR(ma_anh, 5) AS INTEGER)) FROM anh").fetchone()[0] or 0
    ma = f"man_{so_cuoi + 1:04d}"
    duong_dan = f"data/anh256/{ma}.jpg"
    cot = ", ".join(["ma_anh"] + TR.TEN_COT)
    dau_hoi = ", ".join(["?"] * (1 + len(TR.TEN_COT)))
    try:
        with con:
            con.execute("INSERT INTO anh VALUES (?, ?, ?, ?, ?, ?)",
                        (ma, duong_dan, XL.CANH_ANH, XL.CANH_ANH, "JPG", datetime.date.today().isoformat()))
            con.execute(f"INSERT INTO dac_trung ({cot}) VALUES ({dau_hoi})",
                        [ma] + [float(f"{x:.6f}") for x in v])      # cùng độ chính xác với dac_trung.csv
            shutil.copyfile(tep, os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            cv2.imwrite(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), kq["rgb"][:, :, ::-1])
            with open(XL.TEP_DIEM_MOC, "a", newline="") as f:
                csv.writer(f).writerow([ma] + [f"{x:.3f}" for x in kq["moc"].ravel()])
    finally:
        con.close()
    cap_nhat_min_max(tep_csdl)
    return ma, "da nap"


if __name__ == "__main__":
    tao_csdl()
    kiem_tra()
