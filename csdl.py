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
    con = sqlite3.connect(tep_csdl)
    con.execute("PRAGMA foreign_keys = ON")
    return con




def duong_dan_day_du(duong_dan):
    return os.path.join(XL.THU_MUC_GOC, *duong_dan.split("/"))




def doc_tep_dac_trung():
    with open(XL.TEP_DAC_TRUNG, newline="") as f:
        ds_dong = list(csv.reader(f))
    assert ds_dong[0] == ["ma_anh"] + TR.TEN_COT, "dac_trung.csv khong dung thu tu TEN_COT"
    return [r[0] for r in ds_dong[1:]], np.array([r[1:] for r in ds_dong[1:]], dtype=np.float64)




def tao_csdl(tep_csdl=XL.TEP_CSDL):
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


SQL_DAC_TRUNG = "SELECT ma_anh, " + ", ".join(TR.TEN_COT) + " FROM dac_trung ORDER BY ma_anh"
SQL_MIN_MAX = "SELECT " + ", ".join(f"MIN({c}), MAX({c})" for c in TR.TEN_COT) + " FROM dac_trung"
SQL_ANH = "SELECT ma_anh, duong_dan, rong, cao, dinh_dang, ngay_nap FROM anh WHERE ma_anh = ?"


def doc_dac_trung(con):
    ds_dong = con.execute(SQL_DAC_TRUNG).fetchall()
    return [r[0] for r in ds_dong], np.array([r[1:] for r in ds_dong], dtype=np.float64)




def doc_min_max():
    with open(XL.TEP_MIN_MAX, encoding="utf-8") as f:
        p = json.load(f)
    assert p["ten"] == TR.TEN_COT, "min_max.json khong dung thu tu TEN_COT"
    return np.array(p["min"], dtype=np.float64), np.array(p["max"], dtype=np.float64)




def doc_thuoc_tinh():
    mn, mx = doc_min_max()
    return [dict(ten_cot=ten, ky_hieu=f"X{j}", ten_dac_trung=TR.TEN_DAC_TRUNG[j],
                 ma_bo=next(b for b, vt in TR.BO.items() if vt.start <= j < vt.stop),
                 vai_tro=TR.VAI_TRO[j], gia_tri_min=mn[j], gia_tri_max=mx[j])
            for j, ten in enumerate(TR.TEN_COT)]




def doc_anh(con, ma_anh):
    r = con.execute(SQL_ANH, (ma_anh,)).fetchone()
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




def cap_nhat_min_max(tep_csdl=XL.TEP_CSDL):
    con = ket_noi(tep_csdl)
    hang = con.execute(SQL_MIN_MAX).fetchone()
    con.close()
    mn, mx = list(hang[0::2]), list(hang[1::2])
    with open(XL.TEP_MIN_MAX, "w", encoding="utf-8") as f:
        json.dump({"ten": TR.TEN_COT, "min": mn, "max": mx}, f, indent=1)
    return mn, mx




def them_anh(tep, tep_csdl=XL.TEP_CSDL):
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
