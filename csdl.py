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

COT_DAC_TRUNG = ",\n".join(f"    {ten:<13} REAL NOT NULL" for ten in TR.TEN_COT)

DDL = f"""
CREATE TABLE anh (
    ma_anh     TEXT PRIMARY KEY,
    duong_dan  TEXT NOT NULL UNIQUE,
    rong       INTEGER NOT NULL CHECK (rong > 0),
    cao        INTEGER NOT NULL CHECK (cao > 0),
    dinh_dang  TEXT NOT NULL CHECK (dinh_dang = 'JPG'),
    ngay_nap   TEXT NOT NULL
);

CREATE TABLE dac_trung (
    ma_anh        TEXT PRIMARY KEY REFERENCES anh(ma_anh),
{COT_DAC_TRUNG}
);
"""


def ket_noi(tep_csdl=XL.TEP_CSDL):
    # mở tệp CSDL SQLite (chưa có tệp thì SQLite tự tạo)
    con = sqlite3.connect(tep_csdl)
    # SQLite mặc định tắt kiểm tra khóa ngoại nên phải bật ở mỗi lần kết nối
    con.execute("PRAGMA foreign_keys = ON")
    return con




def duong_dan_day_du(duong_dan):
    # CSDL lưu đường dẫn tương đối; ghép với thư mục gốc của dự án để mở được tệp
    return os.path.join(XL.THU_MUC_GOC, *duong_dan.split("/"))




def doc_tep_dac_trung():
    with open(XL.TEP_DAC_TRUNG, newline="") as f:
        # đọc mọi dòng của dac_trung.csv, dòng đầu là tên cột
        ds_dong = list(csv.reader(f))
    # tên và thứ tự cột phải đúng TEN_COT, sai thì dừng ngay
    assert ds_dong[0] == ["ma_anh"] + TR.TEN_COT, "dac_trung.csv khong dung thu tu TEN_COT"
    # trả về danh sách mã ảnh và ma trận đặc trưng (số ảnh x 39)
    return [r[0] for r in ds_dong[1:]], np.array([r[1:] for r in ds_dong[1:]], dtype=np.float64)




def tao_csdl(tep_csdl=XL.TEP_CSDL):
    # xóa CSDL cũ để dựng lại từ đầu
    if os.path.exists(tep_csdl):
        os.remove(tep_csdl)
    # nguồn dữ liệu: vector đặc trưng đã trích sẵn trong dac_trung.csv
    ds_ma, X = doc_tep_dac_trung()
    # kiểm tra min_max.json có cùng thứ tự cột với dac_trung.csv
    with open(XL.TEP_MIN_MAX, encoding="utf-8") as f:
        p = json.load(f)
    assert p["ten"] == TR.TEN_COT, "min_max.json khong dung thu tu TEN_COT"

    # tạo hai bảng anh và dac_trung
    con = ket_noi(tep_csdl)
    con.executescript(DDL)
    ngay = datetime.date.today().isoformat()
    # chuỗi tên 40 cột và 40 dấu ? cho câu INSERT (ma_anh + 39 đặc trưng)
    cot = ", ".join(["ma_anh"] + TR.TEN_COT)
    dau_hoi = ", ".join(["?"] * (1 + len(TR.TEN_COT)))
    # gộp mọi lệnh INSERT vào một giao dịch: lỗi giữa chừng thì hủy hết
    with con:
        for ma, v in zip(ds_ma, X):
            # đọc ảnh để lấy kích thước thật
            duong_dan = f"data/anh256/{ma}.jpg"
            rgb = TXL.doc_rgb(duong_dan_day_du(duong_dan))
            # nạp bảng anh trước vì dac_trung tham chiếu tới ma_anh của bảng này
            con.execute("INSERT INTO anh VALUES (?, ?, ?, ?, ?, ?)",
                        (ma, duong_dan, rgb.shape[1], rgb.shape[0], "JPG", ngay))
            # nạp vector 39 chiều của ảnh đó
            con.execute(f"INSERT INTO dac_trung ({cot}) VALUES ({dau_hoi})", [ma] + v.tolist())
    con.close()
    print(f"Tao CSDL xong: {len(ds_ma)} anh -> {tep_csdl}")


SQL_DAC_TRUNG = "SELECT ma_anh, " + ", ".join(TR.TEN_COT) + " FROM dac_trung ORDER BY ma_anh"
SQL_MIN_MAX = "SELECT " + ", ".join(f"MIN({c}), MAX({c})" for c in TR.TEN_COT) + " FROM dac_trung"
SQL_ANH = "SELECT ma_anh, duong_dan, rong, cao, dinh_dang, ngay_nap FROM anh WHERE ma_anh = ?"


def doc_dac_trung(con):
    # lấy toàn bộ bảng dac_trung, xếp theo mã ảnh
    ds_dong = con.execute(SQL_DAC_TRUNG).fetchall()
    # tách cột đầu làm mã ảnh, 39 cột còn lại làm ma trận số
    return [r[0] for r in ds_dong], np.array([r[1:] for r in ds_dong], dtype=np.float64)




def doc_min_max():
    # min_max.json giữ min, max của từng đặc trưng, dùng để chuẩn hóa
    with open(XL.TEP_MIN_MAX, encoding="utf-8") as f:
        p = json.load(f)
    # sai thứ tự cột thì chuẩn hóa sẽ nhầm đặc trưng nên dừng ngay
    assert p["ten"] == TR.TEN_COT, "min_max.json khong dung thu tu TEN_COT"
    return np.array(p["min"], dtype=np.float64), np.array(p["max"], dtype=np.float64)




def doc_thuoc_tinh():
    mn, mx = doc_min_max()
    # mỗi đặc trưng một từ điển: tên cột, ký hiệu X, tên tiếng Việt, thuộc bộ nào, vai trò, min, max
    return [dict(ten_cot=ten, ky_hieu=f"X{j}", ten_dac_trung=TR.TEN_DAC_TRUNG[j],
                 ma_bo=next(b for b, vt in TR.BO.items() if vt.start <= j < vt.stop),
                 vai_tro=TR.VAI_TRO[j], gia_tri_min=mn[j], gia_tri_max=mx[j])
            for j, ten in enumerate(TR.TEN_COT)]




def doc_anh(con, ma_anh):
    # tìm một dòng theo khóa chính; dấu ? để truyền giá trị an toàn vào câu SQL
    r = con.execute(SQL_ANH, (ma_anh,)).fetchone()
    # không có mã này thì trả None, có thì ghép tên cột với giá trị thành từ điển
    return None if r is None else dict(zip(["ma_anh", "duong_dan", "rong", "cao", "dinh_dang", "ngay_nap"], r))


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
    con = ket_noi(tep_csdl)
    # 1. chạy từng câu kiểm tra và giữ kết quả để kết luận ở cuối
    kq = {}
    for ten, sql in CAU_KIEM_TRA:
        kq[ten] = con.execute(sql).fetchall()
        print(f"{ten:28s}: {kq[ten]}")

    # 2. 39 cột đặc trưng trong CSDL phải đúng thứ tự TEN_COT ([1:] bỏ cột ma_anh)
    cot = [r[1] for r in con.execute("PRAGMA table_info(dac_trung)")][1:]
    print(f"{'39 cot dung TEN_COT':28s}: {cot == TR.TEN_COT}")

    # 3. min, max trong tệp phải bằng MIN(), MAX() tính ngay trong CSDL
    mn, mx = doc_min_max()
    # hàng kết quả là min, max xen kẽ nên xếp lại thành 39 hàng x 2 cột
    that = np.array(con.execute(SQL_MIN_MAX).fetchone()).reshape(-1, 2)
    min_max_dung = bool((that[:, 0] == mn).all() and (that[:, 1] == mx).all())
    print(f"{'min, max = MIN(), MAX()':28s}: {min_max_dung}")

    # 4. thử chèn vector của ảnh không tồn tại: khóa ngoại phải từ chối
    try:
        with con:
            con.execute("INSERT INTO dac_trung (ma_anh, " + ", ".join(TR.TEN_COT) + ") VALUES ("
                        + ", ".join(["'khong_co'"] + ["0"] * len(TR.TEN_COT)) + ")")
        tu_choi = False
    except sqlite3.IntegrityError as e:
        tu_choi = True
        print(f"{'Chen vector anh khong co':28s}: bi tu choi ({e})")
    con.close()

    # đạt khi mọi điều kiện trên cùng đúng
    dat = (kq["So anh"] == kq["So vector dac trung"] and kq["Anh chua co vector"] == [(0,)]
           and kq["Vector khong thuoc anh nao"] == [(0,)] and kq["Vi pham khoa ngoai"] == []
           and cot == TR.TEN_COT and min_max_dung and tu_choi)
    print("=> Toan ven:", "DAT" if dat else "KHONG DAT")
    return dat




def cap_nhat_min_max(tep_csdl=XL.TEP_CSDL):
    # tính lại min, max của 39 cột bằng một câu SQL trên toàn bảng
    con = ket_noi(tep_csdl)
    hang = con.execute(SQL_MIN_MAX).fetchone()
    con.close()
    # kết quả xen kẽ min, max: vị trí chẵn là min, vị trí lẻ là max
    mn, mx = list(hang[0::2]), list(hang[1::2])
    # ghi đè min_max.json để lần tìm kiếm sau dùng giá trị mới
    with open(XL.TEP_MIN_MAX, "w", encoding="utf-8") as f:
        json.dump({"ten": TR.TEN_COT, "min": mn, "max": mx}, f, indent=1)
    return mn, mx




def them_anh(tep, tep_csdl=XL.TEP_CSDL):
    # ảnh mới phải qua đủ B1 - B6, không đạt thì không nạp
    kq = TXL.xu_ly_mot_anh(tep)
    if not kq["dat"]:
        return None, kq["ly_do"]
    # trích vector 39 chiều giống các ảnh đã có trong CSDL
    v = TR.trich_vector(kq["rgb"], kq["xam"], kq["moc"])

    con = ket_noi(tep_csdl)
    # lấy số lớn nhất trong các mã man_xxxx (phần số bắt đầu từ ký tự thứ 5) rồi cộng 1
    so_cuoi = con.execute("SELECT MAX(CAST(SUBSTR(ma_anh, 5) AS INTEGER)) FROM anh").fetchone()[0] or 0
    ma = f"man_{so_cuoi + 1:04d}"
    duong_dan = f"data/anh256/{ma}.jpg"
    # tên 40 cột và 40 dấu ? cho câu INSERT
    cot = ", ".join(["ma_anh"] + TR.TEN_COT)
    dau_hoi = ", ".join(["?"] * (1 + len(TR.TEN_COT)))
    try:
        # một giao dịch: nạp hai bảng và ghi tệp, có lỗi thì hủy các lệnh INSERT
        with con:
            con.execute("INSERT INTO anh VALUES (?, ?, ?, ?, ?, ?)",
                        (ma, duong_dan, XL.CANH_ANH, XL.CANH_ANH, "JPG", datetime.date.today().isoformat()))
            con.execute(f"INSERT INTO dac_trung ({cot}) VALUES ({dau_hoi})",
                        [ma] + [float(f"{x:.6f}") for x in v])      # cùng độ chính xác với dac_trung.csv
            # lưu ảnh gốc, ảnh đã xử lý và 68 điểm mốc cạnh các ảnh cũ
            shutil.copyfile(tep, os.path.join(XL.THU_MUC_ANH_GOC, ma + ".jpg"))
            cv2.imwrite(os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), kq["rgb"][:, :, ::-1])
            with open(XL.TEP_DIEM_MOC, "a", newline="") as f:
                csv.writer(f).writerow([ma] + [f"{x:.3f}" for x in kq["moc"].ravel()])
    # luôn đóng kết nối, kể cả khi có lỗi
    finally:
        con.close()
    # ảnh mới có thể làm đổi min, max nên tính lại
    cap_nhat_min_max(tep_csdl)
    return ma, "da nap"


if __name__ == "__main__":
    tao_csdl()
    kiem_tra()
