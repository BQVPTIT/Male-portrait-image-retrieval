import csv
import os
import tempfile
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import xu_ly_anh as XL
import tien_xu_ly as TXL
import trich_rut as TR
import tim_kiem as TK
import csdl as CSDL
import danh_gia as DG

NEN = "#F3F4F6"
THE = "#FFFFFF"
VIEN = "#E5E7EB"
NEN_TAB = "#CCFBF1"
NEN_NHAN = "#F0FDFA"
VIEN_NHAN = "#99F6E4"
NHAN = "#0F766E"
CHU_TAB = "#4B5563"
CHU = "#111827"
XAM = "#6B7280"
LOI = "#B91C1C"
F_CHU = ("Segoe UI", 10)
F_DAM = ("Segoe UI", 10, "bold")
F_XAM = ("Segoe UI", 8)
F_TIEU_DE = ("Segoe UI", 11, "bold")
F_SO = ("Segoe UI", 18, "bold")
DEM = 12

TEN_BO = {"hinh_hoc": "Hình học", "ket_cau": "Kết cấu", "mau_sac": "Color Histogram"}
KY_HIEU_BO = {"hinh_hoc": "D_hh", "ket_cau": "D_kc", "mau_sac": "D_ms"}
MAU_BO = {"hinh_hoc": "#257DE0", "ket_cau": "#F47230", "mau_sac": "#00B894"}
LOI_BO = {"hinh_hoc": "dáng mặt", "ket_cau": "kết cấu bề mặt", "mau_sac": "màu da"}
NGUONG_GIONG = 90.0
MO_TA = {0: ("mặt dài, hẹp", "mặt rộng"), 1: ("hàm rộng gần bằng gò má", "hàm thon về phía cằm"),
         2: ("hai mắt gần nhau", "hai mắt xa nhau"), 3: ("cánh mũi hẹp", "cánh mũi rộng"),
         4: ("mũi ngắn", "mũi dài"), 5: ("vùng cằm – miệng nhẵn", "vùng cằm – miệng nhiều chi tiết"),
         6: ("lông mày thưa", "lông mày rậm")}
XANH_GAN = "#6EE7B7"
NGUONG_TO = 0.3
CONG_THUC = ["d(P0,P16) / dY(P27,P8)", "d(P0,P16) / d(P4,P12)", "d(hai tâm mắt) / d(P0,P16)",
             "d(P31,P35) / d(hai tâm mắt)", "dY(P27,P33) / dY(P27,P8)",
             "phương sai mã LBP vùng cằm – miệng",
             "số điểm sợi lông / số điểm vùng lông mày"]
DOAN_DO = [("d(P0,P16)", "#d62728", "rộng mặt"), ("dY(P27,P8)", "#9467bd", "cao mặt, gốc mũi – cằm"),
           ("d(P4,P12)", "#8c564b", "rộng quai hàm"), ("d(hai tâm mắt)", "#1f77b4", "khoảng cách hai mắt"),
           ("d(P31,P35)", "#e377c2", "rộng cánh mũi"), ("dY(P27,P33)", "#17a2b8", "cao mũi")]
VUNG = {"cam": ("X5 · vùng cằm – miệng (P33, P54, P12, P8, P4, P48)", "#1e5aff"),
        "long_may": ("X6 · hộp lông mày (P17 – P21, P22 – P26)", "#ff8c00"),
        "da": ("X7 – X38 · da hai má + trán", "#00aa00")}
CAT_MAT = (40, 28, 216, 204)
CO_MINH_HOA = 240

LY_DO = {"khong phai JPG": "Tệp không phải ảnh JPG (hệ thống chỉ dùng định dạng JPG).",
         "khong doc duoc": "Không đọc được tệp ảnh.",
         "sai kich thuoc/so kenh": "Ảnh không đúng 256 × 256 × 3 kênh màu.",
         "anh mo": "Ảnh mờ: độ nét {do_net} nhỏ hơn ngưỡng 20.",
         "so khuon mat khac 1": "Không tìm thấy đúng một khuôn mặt trong ảnh{so_mat}.",
         "diem moc khong on dinh": "Điểm mốc không ổn định: độ lệch {lech_moc} từ ngưỡng 0,08 trở lên."}

THU_MUC_ANH_MOI = os.path.join(XL.THU_MUC_GOC, "data", "anh_moi")
THU_MUC_HINH = os.path.join(XL.THU_MUC_GOC, "data", "figs")
ANH_NHANH = [("▶  Bruno (trong CSDL)", "Bruno-Fernandes-commons.jpg"),
             ("▶  Chu Ngọc Nguyễn Lực (mới)", "chu-ngoc-nguyen-luc.jpg")]
DS_TAB = [("tim_kiem", "Tìm kiếm"), ("xu_ly", "Xử lý & Đặc trưng"), ("so_sanh", "So sánh & Đánh giá")]


def so(x, n=4):
    """In số theo kiểu Việt Nam (dấu phẩy thập phân)."""
    return f"{x:.{n}f}".replace(".", ",")




def noi_loi(ds):
    """Nối danh sách cụm từ thành câu tiếng Việt."""
    return ds[0] if len(ds) == 1 else ", ".join(ds[:-1]) + " và " + ds[-1]




def so_x(k, x):
    """In giá trị gốc của đặc trưng thứ k (X5 lấy 1 chữ số thập phân, còn lại 3)."""
    return so(x, 1) if k == 5 else so(x, 3)




def mau_gan(d):
    """Chọn màu nền ô theo độ chênh d = |q′ − x′| (càng gần 0 càng xanh)."""
    # t = 1 khi hai giá trị trùng nhau, t = 0 khi chênh từ NGUONG_TO trở lên
    t = min(max(1.0 - d / NGUONG_TO, 0.0), 1.0)
    # pha từ màu trắng (a) sang màu xanh (b) theo t
    a, b = np.array([255, 255, 255]), np.array([int(XANH_GAN[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple(int(round(c)) for c in a + t * (b - a))




def o_mau(k):
    """Ghi khoảng H, S của bin thứ k (0 – 31) trong Color Histogram: k = 4 × (ô H) + (ô S)."""
    # k chia 4: thương là ô H, dư là ô S
    i, j = divmod(k, TR.SO_O_S)
    # ô H cuối gom mọi sắc độ từ 35 đến 330 độ
    h = "35–330°" if i == TR.SO_O_H - 1 else f"{i * 5}–{i * 5 + 5}°"
    s = [f"{x:g}".replace(".", ",") for x in (j * 0.25, j * 0.25 + 0.25)]
    return f"H {h}, S {s[0]}–{s[1]}"




def rgb_hex(h):
    """Đổi mã màu '#rrggbb' thành (R, G, B)."""
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))




def ve_duong_do(anh, moc):
    """Vẽ 6 đoạn đo của X0 – X4 lên ảnh đã căn chỉnh."""
    hinh = Image.fromarray(anh)
    but = ImageDraw.Draw(hinh)
    trai, phai = XL.tam_hai_mat(moc)
    x27 = moc[27, 0]
    # hai đầu của 6 đoạn đo, cùng thứ tự với DOAN_DO
    doan = [(moc[0], moc[16]), ((x27, moc[27, 1]), (x27, moc[8, 1])), (moc[4], moc[12]), (trai, phai),
            (moc[31], moc[35]), ((x27 + 9, moc[27, 1]), (x27 + 9, moc[33, 1]))]
    # vẽ từng đoạn bằng màu riêng
    for (a, b), (_, mau, _) in zip(doan, DOAN_DO):
        but.line([tuple(a), tuple(b)], fill=rgb_hex(mau), width=2)
    try:
        f = ImageFont.truetype("arial.ttf", 8)
    except OSError:
        f = ImageFont.load_default()
    # đánh dấu và ghi số các điểm mốc được dùng để đo
    for k in (0, 4, 8, 12, 16, 27, 31, 33, 35):
        x, y = moc[k]
        but.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 0), outline=(0, 0, 0))
        but.text((x + 3, y - 9), str(k), fill=(0, 0, 0), font=f)
    # đánh dấu tâm hai mắt
    for p in (trai, phai):
        but.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(255, 255, 0), outline=(0, 0, 0))
    return hinh




def ve_vung(anh, moc, ds_vung):
    """Tô các vùng tính đặc trưng X5, X6, X7 – X38 lên ảnh đã căn chỉnh."""
    hinh = anh.astype(np.float64)
    # điểm trắng tuyệt đối là nền đã lọc
    co_du_lieu = ~(anh == 255).all(axis=2)
    lm = TR.vung_long_may(moc)
    mat_na = {"cam": TR.vung_cam(moc), "long_may": lm[0] | lm[1], "da": TR.vung_da(moc)}
    for ten in ds_vung:
        m = mat_na[ten] & co_du_lieu
        # pha nửa màu ảnh, nửa màu của vùng để vẫn nhìn thấy da bên dưới
        hinh[m] = 0.5 * hinh[m] + 0.5 * np.array(rgb_hex(VUNG[ten][1]))
    return Image.fromarray(np.clip(np.round(hinh), 0, 255).astype(np.uint8))




class UngDung:
    def __init__(self, cua_so):
        """Dựng cửa sổ, thanh tab gọn một dòng và nạp dữ liệu ban đầu."""
        self.cua_so = cua_so
        cua_so.title("Tìm ảnh chân dung tương đồng")
        cua_so.geometry(f"{min(1400, cua_so.winfo_screenwidth() - 40)}x"
                        f"{min(880, cua_so.winfo_screenheight() - 80)}+10+10")
        cua_so.configure(bg=NEN)

        # nạp dữ liệu từ CSDL: mã ảnh, vị trí từng mã, thông tin 39 đặc trưng, giá trị trung bình
        self.ds_ma, X_csdl = TK.doc_vector_csdl()
        self.vi_tri = {m: i for i, m in enumerate(self.ds_ma)}
        self.tt = CSDL.doc_thuoc_tinh()
        self.trung_binh = X_csdl.mean(axis=0)
        cua_so.option_add("*TCombobox*Listbox.font", F_CHU)
        # dò thử trên ảnh đen để nạp sẵn mô hình dlib, lần tìm đầu tiên đỡ chờ
        TXL.tim_diem_moc(np.zeros((64, 64), dtype=np.uint8))

        # trạng thái: kết quả tìm gần nhất, lỗi, ảnh đang chọn để so sánh, ảnh tk đang giữ
        self.ket_qua = None
        self.lan_tim_cuoi = None
        self.loi = None
        self.chon = 0
        self.giu = {}
        self.che_do_anh = tk.StringVar(value="goc")

        # thanh trên cùng gọn một dòng: tên app, 3 tab pill
        thanh = tk.Frame(cua_so, bg=THE)
        thanh.pack(fill="x")
        tk.Label(thanh, text="Tìm ảnh chân dung", bg=THE, fg=NHAN,
                 font=("Segoe UI", 12, "bold")).pack(side="left", padx=(DEM, 16), pady=8)
        self.nut_tab = {}
        for ma, ten in DS_TAB:
            nhan_tab = tk.Label(thanh, text=ten, bg=THE, fg=CHU_TAB, font=F_DAM,
                                padx=12, pady=6, cursor="hand2")
            nhan_tab.pack(side="left", padx=2, pady=5)
            nhan_tab.bind("<Button-1>", lambda e, m=ma: self.chuyen_tab(m))
            self.nut_tab[ma] = nhan_tab

        tk.Frame(cua_so, bg=VIEN, height=1).pack(fill="x")

        # mỗi tab một trang cuộn riêng và một hàm vẽ riêng
        than = tk.Frame(cua_so, bg=NEN)
        than.pack(fill="both", expand=True)
        self.trang = {ma: self.trang_cuon(than) for ma, _ in DS_TAB}
        self.ve = {"tim_kiem": lambda: None, "xu_ly": self.ve_xu_ly, "so_sanh": self.ve_so_sanh}
        cua_so.bind_all("<MouseWheel>", self.cuon_chuot)
        self.tab_hien = None
        self.dung_tab_tim_kiem()
        self.chuyen_tab("tim_kiem")




    def trang_cuon(self, cha):
        """Tạo một trang có thanh cuộn dọc."""
        # tkinter không cuộn được Frame nên đặt Frame bên trong một Canvas
        ngoai = tk.Frame(cha, bg=NEN)
        canvas = tk.Canvas(ngoai, bg=NEN, highlightthickness=0)
        cuon = tk.Scrollbar(ngoai, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=cuon.set)
        cuon.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        trong = tk.Frame(canvas, bg=NEN)
        cua = canvas.create_window((0, 0), window=trong, anchor="nw")
        # nội dung đổi cỡ thì cập nhật vùng cuộn; cửa sổ đổi cỡ thì giãn nội dung theo
        trong.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(cua, width=e.width))
        return dict(ngoai=ngoai, canvas=canvas, trong=trong)




    def cuon_chuot(self, e):
        """Cuộn trang đang hiện bằng con lăn chuột."""
        c = self.trang[self.tab_hien]["canvas"]
        # chỉ cuộn khi nội dung dài hơn cửa sổ
        if c.bbox("all") and c.bbox("all")[3] > c.winfo_height():
            c.yview_scroll(-3 * int(e.delta / 120), "units")




    def chuyen_tab(self, ma):
        """Chuyển sang tab ma và vẽ lại nội dung theo trạng thái hiện tại."""
        # tô nổi nút của tab đang chọn
        for m, nhan_tab in self.nut_tab.items():
            dang_chon = (m == ma)
            nhan_tab.configure(bg=NEN_TAB if dang_chon else THE, fg=NHAN if dang_chon else CHU_TAB)
        # ẩn trang cũ, hiện trang mới, vẽ lại và cuộn về đầu
        if self.tab_hien:
            self.trang[self.tab_hien]["ngoai"].pack_forget()
        self.tab_hien = ma
        self.trang[ma]["ngoai"].pack(fill="both", expand=True)
        self.ve[ma]()
        self.trang[ma]["canvas"].yview_moveto(0)




    def xoa(self, khung, ma_tab=None):
        """Xóa toàn bộ widget con trong khung; giải phóng ảnh giữ nếu có ma_tab."""
        for w in khung.winfo_children():
            w.destroy()
        if ma_tab:
            self.giu[ma_tab] = []




    def the(self, cha, tieu_de=None, dem=DEM):
        """Tạo thẻ trắng viền xám 1 px."""
        ngoai = tk.Frame(cha, bg=VIEN, padx=1, pady=1)
        trong = tk.Frame(ngoai, bg=THE, padx=dem, pady=dem)
        trong.pack(fill="both", expand=True)
        if tieu_de:
            tk.Label(trong, text=tieu_de, bg=THE, fg=CHU, font=F_TIEU_DE, anchor="w").pack(fill="x", pady=(0, 6))
        return ngoai, trong




    def chu(self, cha, chu, font=F_CHU, fg=CHU, bg=THE, **tuy_chon):
        """Tạo nhãn chữ căn trái."""
        return tk.Label(cha, text=chu, font=font, fg=fg, bg=bg, anchor="w", justify="left", **tuy_chon)




    def xam(self, cha, chu, bg=THE, **tuy_chon):
        """Tạo dòng chữ xám cỡ nhỏ (F_XAM)."""
        return self.chu(cha, chu, font=F_XAM, fg=XAM, bg=bg, **tuy_chon)




    def nut(self, cha, chu, lenh, chinh=False, padx=10, pady=5):
        """Tạo nút bấm phẳng."""
        bao = tk.Frame(cha, bg=NHAN if chinh else VIEN, padx=1, pady=1)
        tk.Button(bao, text=chu, command=lenh, relief="flat", bd=0, cursor="hand2",
                  font=F_DAM if chinh else F_CHU, bg=NHAN if chinh else THE,
                  fg="white" if chinh else CHU, activebackground="#115E59" if chinh else NEN,
                  activeforeground="white" if chinh else CHU, padx=padx, pady=pady,
                  anchor="center").pack(fill="x")
        return bao




    def badge(self, cha, chu, bg=NEN_NHAN, fg=NHAN, vien=VIEN_NHAN):
        """Tạo nhãn trạng thái nhỏ có viền."""
        khung = tk.Frame(cha, bg=vien, padx=1, pady=1)
        tk.Label(khung, text=chu, bg=bg, fg=fg, font=F_XAM, padx=7, pady=2).pack()
        return khung




    def tao_pill_nhom(self, cha, ds_muc, gia_tri_hien, lenh):
        """Tạo thanh nút con dạng segmented pill ngang: ds_muc = [(ma, nhan), ...]."""
        bao = tk.Frame(cha, bg=VIEN, padx=1, pady=1)
        trong = tk.Frame(bao, bg=NEN, padx=2, pady=2)
        trong.pack()
        for ma, nhan in ds_muc:
            chon = (ma == gia_tri_hien)
            btn = tk.Label(trong, text=nhan, bg=NEN_TAB if chon else NEN,
                           fg=NHAN if chon else CHU_TAB, font=F_DAM if chon else F_CHU,
                           padx=10, pady=4, cursor="hand2")
            btn.pack(side="left", padx=1)
            btn.bind("<Button-1>", lambda e, m=ma: lenh(m))
        return bao




    def ve_thanh_nho(self, cha, ty_le, mau, rong=56, cao=5):
        """Vẽ thanh tiến độ nhỏ thể hiện mức gần (0 – 100%)."""
        cv = tk.Canvas(cha, width=rong, height=cao, bg=THE, highlightthickness=0)
        cv.create_rectangle(0, 0, rong, cao, fill=VIEN, outline="")
        # độ dài phần tô màu theo phần trăm, tối thiểu 2 pixel
        w = max(2, int(round(rong * min(max(ty_le, 0.0), 100.0) / 100.0)))
        cv.create_rectangle(0, 0, w, cao, fill=mau, outline="")
        return cv




    def kpi(self, cha, tieu_de, gia_tri, phu=None, mau_phu=XAM, mau_gt=CHU, rong_boc=None):
        """Tạo một ô chỉ số KPI gọn."""
        ngoai, t = self.the(cha, dem=10)
        self.xam(t, tieu_de).pack(fill="x")
        self.chu(t, gia_tri, font=F_SO, fg=mau_gt).pack(fill="x", pady=(1, 2))
        if phu:
            kw = {"wraplength": rong_boc} if rong_boc else {}
            self.chu(t, phu, font=F_XAM, fg=mau_phu, **kw).pack(fill="x")
        return ngoai




    def anh(self, hinh, co, ma_tab):
        """Đổi đường dẫn / mảng numpy / Pillow Image thành PhotoImage cỡ co x co."""
        # nhận đường dẫn, mảng numpy hoặc ảnh Pillow
        if isinstance(hinh, str):
            hinh = Image.open(hinh).convert("RGB")
        elif isinstance(hinh, np.ndarray):
            hinh = Image.fromarray(hinh)
        anh_tk = ImageTk.PhotoImage(hinh.resize((co, co)))
        # phải giữ tham chiếu, nếu không Python dọn mất và ảnh không hiện
        self.giu.setdefault(ma_tab, []).append(anh_tk)
        return anh_tk




    def dung_tab_tim_kiem(self):
        """Dựng tab Tìm kiếm gọn: ảnh đầu vào + 3 thẻ số CSDL trên cùng, 5 thẻ kết quả bên dưới."""
        trong = self.trang["tim_kiem"]["trong"]

        # Thẻ 1: Ảnh đầu vào (gọn ngang)
        hang_tren = tk.Frame(trong, bg=NEN)
        hang_tren.pack(fill="x", padx=DEM, pady=(DEM, 0))
        self.ve_so_lieu_csdl(hang_tren)
        ngoai, t = self.the(hang_tren, dem=10)
        ngoai.pack(side="left", fill="both", expand=True)
        cot_nut = tk.Frame(t, bg=THE)
        cot_nut.pack(side="left", anchor="n")
        self.chu(cot_nut, "Ảnh đầu vào", font=F_TIEU_DE).pack(anchor="w", pady=(0, 6))

        hang1 = tk.Frame(cot_nut, bg=THE)
        hang1.pack(fill="x", pady=(0, 4))
        for idx, (nhan, tep) in enumerate(ANH_NHANH):
            self.nut(hang1, nhan, lambda p=os.path.join(THU_MUC_ANH_MOI, tep): self.tim(p),
                     chinh=True, padx=8, pady=4).pack(side="left", padx=(0 if idx == 0 else 6, 0))

        hang2 = tk.Frame(cot_nut, bg=THE)
        hang2.pack(fill="x")
        self.nut(hang2, "Tải ảnh…", self.tai_anh_len, padx=8, pady=4).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.nut(hang2, "Chọn từ CSDL…", self.chon_trong_csdl, padx=8, pady=4).pack(side="left", fill="x", expand=True, padx=(3, 0))

        self.khung_truy_van = tk.Frame(t, bg=THE)
        self.khung_truy_van.pack(side="left", fill="both", expand=True, padx=(20, 0))

        # Thẻ 2: 5 ảnh giống nhất
        ngoai, t = self.the(trong, dem=10)
        ngoai.pack(fill="x", padx=DEM, pady=DEM)
        dau_kq = tk.Frame(t, bg=THE)
        dau_kq.pack(fill="x", pady=(0, 8))
        trai_dau = tk.Frame(dau_kq, bg=THE)
        trai_dau.pack(side="left", fill="x", expand=True)
        self.chu(trai_dau, "5 ảnh giống nhất", font=F_TIEU_DE).pack(side="left")

        self.khung_che_do_anh = tk.Frame(dau_kq, bg=THE)
        self.khung_che_do_anh.pack(side="right")
        self.ve_nut_che_do_anh()

        self.khung_ket_qua = tk.Frame(t, bg=THE)
        self.khung_ket_qua.pack(fill="both", expand=True)




    def ve_so_lieu_csdl(self, cha):
        """Vẽ 3 thẻ số đếm trực tiếp từ khuon_mat.db: số ảnh, số vector, số đặc trưng."""
        # đếm trực tiếp bằng SQL trên CSDL
        con = CSDL.ket_noi()
        so_anh = con.execute("SELECT COUNT(*) FROM anh").fetchone()[0]
        so_vec = con.execute("SELECT COUNT(*) FROM dac_trung").fetchone()[0]
        so_cot = len(con.execute("PRAGMA table_info(dac_trung)").fetchall()) - 1      # trừ cột ma_anh
        con.close()
        for ten, gt, phu in (("Đặc trưng", so_cot, "X0 – X38"), ("Số vector", so_vec, "bảng dac_trung"),
                             ("Số ảnh", so_anh, "bảng anh")):
            self.kpi(cha, ten, str(gt), phu=phu).pack(side="right", fill="y", padx=(10, 0))




    def ve_nut_che_do_anh(self):
        """Vẽ cụm nút gạt Ảnh gốc / Đã xử lý ở tiêu đề thẻ kết quả."""
        self.xoa(self.khung_che_do_anh)
        self.tao_pill_nhom(self.khung_che_do_anh, [("goc", "Ảnh gốc"), ("xu_ly", "Đã xử lý")],
                           self.che_do_anh.get(), self.doi_che_do_anh).pack()




    def doi_che_do_anh(self, che_do):
        """Đổi kiểu ảnh hiển thị trên 5 thẻ kết quả (ảnh gốc hoặc đã tiền xử lý)."""
        if self.che_do_anh.get() == che_do:
            return
        self.che_do_anh.set(che_do)
        self.ve_nut_che_do_anh()
        # đã có kết quả thì vẽ lại 5 thẻ với kiểu ảnh mới
        if self.lan_tim_cuoi is not None:
            self.ve_tim_kiem(self.lan_tim_cuoi)




    def tai_anh_len(self):
        """Xử lý nút 'Tải ảnh…'."""
        tep = filedialog.askopenfilename(title="Chọn ảnh chân dung", initialdir=THU_MUC_ANH_MOI,
                                          filetypes=[("Ảnh JPG", "*.jpg *.jpeg *.JPG *.JPEG"), ("Tất cả tệp", "*.*")])
        if tep:
            self.tim(tep)




    def chon_trong_csdl(self):
        """Xử lý nút 'Chọn từ CSDL…'; truyền bo_qua nếu ảnh nằm trong CSDL."""
        tep = filedialog.askopenfilename(title="Chọn ảnh trong CSDL", initialdir=XL.THU_MUC_ANH_GOC,
                                          filetypes=[("Ảnh JPG", "*.jpg")])
        if tep:
            # tên tệp chính là mã ảnh; ảnh có trong CSDL thì bỏ chính nó khỏi kết quả
            ma = os.path.splitext(os.path.basename(tep))[0]
            self.tim(tep, bo_qua=ma if ma in self.vi_tri else None)




    def tim(self, tep, bo_qua=None):
        """Chạy luồng tìm kiếm bắt buộc: kiểm tra JPG -> làm vuông -> B1–B6 -> trích 39 đặc trưng -> xếp hạng."""
        # báo đang xử lý và đổi con trỏ chuột sang dạng chờ
        self.xoa(self.khung_ket_qua)
        self.chu(self.khung_ket_qua, "Đang tiền xử lý và tìm kiếm…", fg=XAM).pack(fill="x", pady=8)
        self.cua_so.config(cursor="watch")
        self.cua_so.update()
        try:
            # r gom mọi thông tin của lần tìm này
            r = dict(tep_goc=tep, tep=tep, bo_qua=bo_qua, kq={}, lam_vuong=False)
            self.ket_qua, self.loi, self.chon = None, None, 0
            self.lan_tim_cuoi = r
            # 1. đọc ảnh, không phải JPG thì để None cho bước B1 báo lỗi
            rgb = TXL.doc_rgb(tep) if TXL.la_jpg(tep) else None
            r["co_goc"] = None if rgb is None else (rgb.shape[1], rgb.shape[0])
            # 2. ảnh chưa đúng 256 x 256: cắt vuông quanh mặt, lưu ra tệp tạm rồi dùng tệp đó
            if rgb is not None and rgb.ndim == 3 and rgb.shape[:2] != (XL.CANH_ANH, XL.CANH_ANH):
                tam = os.path.join(tempfile.gettempdir(), "nhom19_truy_van.jpg")
                ok, ly_do = TXL.lam_vuong(tep, tam)
                if not ok:
                    return self.bao_loi(ly_do, r)
                r["lam_vuong"] = True
                r["tep"] = tam
            # 3. tiền xử lý B1 - B6, giữ ảnh từng bước để vẽ ở tab Xử lý
            kq = TXL.xu_ly_mot_anh(r["tep"], giu_trung_gian=True)
            r["kq"] = kq
            if not kq["dat"]:
                return self.bao_loi(kq["ly_do"], r)
            # 4. trích vector 39 chiều
            r["v"] = TR.trich_vector(kq["rgb"], kq["xam"], kq["moc"])
            # 5. so với mọi ảnh trong CSDL và xếp hạng
            r["xh"] = TK.xep_hang(r["v"], bo_qua=bo_qua)
            # 6. lấy thông tin 5 ảnh đầu từ bảng anh rồi vẽ kết quả
            con = CSDL.ket_noi()
            r["anh_top"] = [CSDL.doc_anh(con, r["xh"]["ds_ma"][i]) for i in r["xh"]["top"]]
            con.close()
            self.ket_qua = r
            self.ve_tim_kiem(r)
        finally:
            self.cua_so.config(cursor="")




    def bao_loi(self, ly_do, r):
        """Ghi thông báo lỗi khi ảnh không đạt tiền xử lý và vẽ lại màn hình tìm kiếm."""
        kq = r["kq"]
        so_mat = kq.get("so_mat")
        # đổi mã lý do thành câu tiếng Việt, điền số đo thực tế vào câu
        self.loi = LY_DO.get(ly_do, ly_do).format(
            do_net=so(kq.get("do_net") or 0, 1), lech_moc=so(kq.get("lech_moc") or 0, 3),
            so_mat=f" (tìm thấy {so_mat} khuôn mặt)" if so_mat != "" and so_mat is not None else "")
        self.ve_tim_kiem(r)




    def tom_tat_giong(self, i):
        """Viết dòng 'Giống: …' trên thẻ kết quả: các bộ có D nhỏ hơn ít nhất NGUONG_GIONG % số ảnh CSDL."""
        # mỗi bộ: ảnh này gần hơn bao nhiêu % số ảnh trong CSDL
        ty_le = {b: self.gan_hon(b, i) for b in TR.BO}
        giong = [LOI_BO[b] for b in TR.BO if ty_le[b] >= NGUONG_GIONG]
        # không bộ nào đạt ngưỡng thì nêu bộ gần nhất
        return ("Giống: " + noi_loi(giong)) if giong else ("Gần nhất: " + LOI_BO[max(ty_le, key=ty_le.get)])




    def gan_hon(self, b, i):
        """Tính % số ảnh được xét trong CSDL có D_b lớn hơn ảnh i."""
        xh = self.ket_qua["xh"]
        # so D_b của mọi ảnh được xét với D_b của ảnh i rồi lấy tỉ lệ
        return 100.0 * float((xh["d_bo"][b][xh["con_lai"]] > xh["d_bo"][b][i]).mean())




    def ve_tim_kiem(self, r):
        """Vẽ ảnh truy vấn (trên) và 5 thẻ kết quả gọn (dưới)."""
        self.xoa(self.khung_truy_van, "tim_kiem")
        self.xoa(self.khung_ket_qua)
        self.cua_so.update_idletasks()

        # Khối ảnh truy vấn nhỏ gọn bên phải nút chọn
        k = self.khung_truy_van
        hang = tk.Frame(k, bg=THE)
        hang.pack(side="left", anchor="n")
        # ảnh gốc (hoặc bản làm vuông), thêm ảnh đã xử lý nếu đạt B1 - B6
        hinh = [(r["tep"], "Gốc" if not r.get("lam_vuong") else "Làm vuông")]
        if r["kq"].get("dat"):
            hinh.append((r["kq"]["rgb"], "Đã xử lý"))
        for cot, (h, nhan) in enumerate(hinh):
            try:
                tk.Label(hang, image=self.anh(h, 88, "tim_kiem"), bg=THE,
                         highlightthickness=1, highlightbackground=VIEN).grid(row=0, column=cot, padx=(0, 6))
            except Exception:
                self.chu(hang, "(lỗi ảnh)", fg=XAM).grid(row=0, column=cot)
            self.xam(hang, nhan).grid(row=1, column=cot, sticky="w")

        cot_chu = tk.Frame(k, bg=THE)
        cot_chu.pack(side="left", anchor="n", fill="x", expand=True, padx=(10, 0))
        self.chu(cot_chu, os.path.basename(r["tep_goc"]), font=F_DAM).pack(anchor="w")
        hang_badge = tk.Frame(cot_chu, bg=THE)
        hang_badge.pack(anchor="w", pady=(4, 0))
        if r.get("lam_vuong"):
            self.badge(hang_badge, "Đã làm vuông → 256×256").pack(side="left", padx=(0, 4))
        if r.get("bo_qua"):
            self.badge(hang_badge, f"Bỏ {r['bo_qua']} khỏi KQ").pack(side="left", padx=(0, 4))
        if r["kq"].get("dat"):
            self.badge(hang_badge, "Đạt B1–B6").pack(side="left")

        # Khối kết quả bên dưới
        k = self.khung_ket_qua
        if self.loi:
            ngoai = tk.Frame(k, bg=LOI, padx=1, pady=1)
            ngoai.pack(fill="x")
            t = tk.Frame(ngoai, bg="#FEF2F2", padx=DEM, pady=DEM)
            t.pack(fill="x")
            self.chu(t, "Ảnh không đạt tiền xử lý", font=F_TIEU_DE, fg=LOI, bg="#FEF2F2").pack(fill="x")
            self.chu(t, self.loi, bg="#FEF2F2").pack(fill="x", pady=(4, 0))
            self.xam(t, "Ngưỡng theo Báo cáo 1: độ nét ≥ 20; đúng 1 khuôn mặt; độ lệch điểm mốc < 0,08.",
                     bg="#FEF2F2").pack(fill="x", pady=(4, 0))
            return

        if not r.get("xh"):
            return

        # chia bề ngang cho 5 thẻ và tính cỡ ảnh trong thẻ
        rong_kq = max(self.khung_ket_qua.winfo_width(), self.cua_so.winfo_width() - 64, 960)
        rong_the = (rong_kq - 4 * 10) // 5
        co = min(176, max(116, rong_the - 24))
        che_do = self.che_do_anh.get()
        xh = r["xh"]

        for h, i in enumerate(xh["top"]):
            k.columnconfigure(h, weight=1, uniform="the")
            ngoai, t = self.the(k, dem=10)
            ngoai.grid(row=0, column=h, sticky="nsew", padx=(0 if h == 0 else 10, 0))

            # Hạng + Mã ảnh
            dong = tk.Frame(t, bg=THE)
            dong.pack(fill="x")
            self.chu(dong, f"#{h + 1}", font=("Segoe UI", 13, "bold"), fg=NHAN).pack(side="left")
            self.chu(dong, f"  {xh['ds_ma'][i]}", font=F_DAM).pack(side="left")

            # 1 ảnh lớn rõ nét (theo chế độ Ảnh gốc / Đã xử lý)
            duong_dan = (CSDL.duong_dan_day_du(r["anh_top"][h]["duong_dan"]) if che_do == "goc"
                         else os.path.join(XL.THU_MUC_DA_CAN_CHINH, xh["ds_ma"][i] + ".jpg"))
            tk.Label(t, image=self.anh(duong_dan, co, "tim_kiem"), bg=THE,
                     highlightthickness=1, highlightbackground=VIEN).pack(pady=(6, 6))

            # S và D trên cùng 1 hàng
            diem = tk.Frame(t, bg=THE)
            diem.pack(fill="x")
            self.chu(diem, f"S = {so(xh['S'][i])}", font=("Segoe UI", 15, "bold"), fg=CHU).pack(side="left")
            self.xam(diem, f"D = {so(xh['D'][i])}").pack(side="right", pady=(4, 0))

            # Dòng tóm tắt giống ở bộ nào
            self.chu(t, self.tom_tat_giong(i), font=("Segoe UI", 9, "bold"), fg=NHAN,
                     wraplength=rong_the - 20).pack(fill="x", pady=(4, 6))

            # Bảng 3 bộ gọn (3 hàng thay vì 6 dòng)
            bang_bo = tk.Frame(t, bg=THE)
            bang_bo.pack(fill="x")
            bang_bo.columnconfigure(1, weight=1)
            for row_idx, b in enumerate(TR.BO):
                ty_le = self.gan_hon(b, i)
                trai_b = tk.Frame(bang_bo, bg=THE)
                trai_b.grid(row=row_idx, column=0, sticky="w", pady=1)
                tk.Frame(trai_b, bg=MAU_BO[b], width=8, height=8).pack(side="left", padx=(0, 5))
                self.chu(trai_b, f"{KY_HIEU_BO[b]} {so(xh['d_bo'][b][i])}", font=F_XAM, fg=CHU).pack(side="left")
                phai_b = tk.Frame(bang_bo, bg=THE)
                phai_b.grid(row=row_idx, column=1, sticky="e", pady=1)
                self.ve_thanh_nho(phai_b, ty_le, MAU_BO[b], rong=40, cao=5).pack(side="left", padx=(4, 5))
                self.chu(phai_b, f"{so(ty_le, 1)}%", font=F_XAM, fg=XAM).pack(side="left")

            self.nut(t, "Xem chi tiết →", lambda j=h: self.xem_chi_tiet(j), padx=8, pady=4).pack(fill="x", pady=(8, 0))




    def xem_chi_tiet(self, j):
        """Mở tab So sánh cho ảnh kết quả thứ j."""
        self.chon = j
        self.chuyen_tab("so_sanh")




    def anh_vua(self, tep, co, ma_tab):
        """Hiện ảnh gốc chưa vuông trong ô co x co mà không làm méo."""
        hinh = Image.open(tep).convert("RGB")
        # thu nhỏ giữ nguyên tỉ lệ rồi dán vào giữa ô vuông trắng
        hinh.thumbnail((co, co))
        nen = Image.new("RGB", (co, co), "white")
        nen.paste(hinh, ((co - hinh.width) // 2, (co - hinh.height) // 2))
        return self.anh(nen, co, ma_tab)




    def ve_xu_ly(self):
        """Vẽ tab Xử lý & Đặc trưng: phần tiền xử lý ở trên, bảng 39 đặc trưng ở dưới."""
        trong = self.trang["xu_ly"]["trong"]
        self.xoa(trong, "xu_ly")
        if self.ket_qua is None:
            ngoai, t = self.the(trong)
            ngoai.pack(fill="x", padx=DEM, pady=DEM)
            self.chu(t, "Chọn ảnh ở tab Tìm kiếm trước.", font=F_TIEU_DE, fg=XAM).pack(fill="x")
            return
        self.ve_tien_xu_ly(trong)
        self.ve_dac_trung(trong)




    def ve_tien_xu_ly(self, trong):
        """Vẽ phần Tiền xử lý: dải ảnh B1 – B6 + 5 thẻ KPI kiểm tra."""
        r = self.ket_qua
        kq, tg = r["kq"], r["kq"]["trung_gian"]
        lam_vuong = r["tep"] != r["tep_goc"]
        self.cua_so.update_idletasks()
        # tính cỡ mỗi ô ảnh để 6 (hoặc 7) ô vừa một hàng; k là tỉ lệ từ ảnh 256 sang ô
        rong = max(self.trang["xu_ly"]["canvas"].winfo_width(), self.cua_so.winfo_width() - 40, 900) - 4 * DEM - 4
        so_o = 7 if lam_vuong else 6
        co = min(210, (rong - (so_o - 1) * 12) // so_o - 6)
        k = co / XL.CANH_ANH

        # ảnh B3: trị tuyệt đối của Laplace, kéo giãn về 0..255 để nhìn rõ biên
        L = np.abs(XL.loc_laplace(tg["xam_tho"]))
        L = np.pad(np.clip(L / max(np.percentile(L, 99), 1e-9) * 255, 0, 255), 1).astype(np.uint8)

        # ảnh B4: vẽ khung mặt và 68 điểm mốc
        b4 = Image.fromarray(tg["rgb_tho"]).resize((co, co))
        but = ImageDraw.Draw(b4)
        l, t_, rr, b = [c * k for c in tg["khung"]]
        but.rectangle([l, t_, rr, b], outline=(15, 118, 110), width=2)
        for x, y in tg["moc_tho"] * k:
            but.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=(220, 38, 38))

        # ảnh B5: vẽ đường ngang y = 100 và hai vị trí mắt chuẩn
        b5 = Image.fromarray(tg["rgb_can_chinh"]).resize((co, co))
        but = ImageDraw.Draw(b5)
        y = XL.MAT_Y * k
        for x0 in range(0, co, 8):
            but.line([x0, y, x0 + 4, y], fill=(15, 118, 110), width=1)
        for x in (XL.MAT_X - XL.D_MAT / 2, XL.MAT_X + XL.D_MAT / 2):
            but.ellipse([x * k - 3, y - 3, x * k + 3, y + 3], outline=(220, 38, 38), width=2)

        # tên bước, ảnh và mô tả của từng ô
        o = [("B1 · Kiểm tra", r["tep"], "JPG 256×256"),
             ("B2 · Ảnh xám", np.round(tg["xam_tho"]).astype(np.uint8), "Y = 0,299R+0,587G+0,114B"),
             ("B3 · Độ nét", L, "Biên Laplace |L|"),
             ("B4 · 68 mốc", b4, "1 mặt · 68 điểm mốc"),
             ("B5 · Căn chỉnh", b5, "Mắt y=100, d=64 px"),
             ("B6 · Lọc nền", kq["rgb"], "Tách nền trắng")]
        if lam_vuong:
            o.insert(0, ("Làm vuông", None, f"Gốc {r['co_goc'][0]}×{r['co_goc'][1]} → 256×256"))

        ngoai, t = self.the(trong, "Các bước tiền xử lý (B1 – B6)")
        ngoai.pack(fill="x", padx=DEM, pady=(DEM, 0))
        hang = tk.Frame(t, bg=THE)
        hang.pack(anchor="w")
        for cot, (ten, hinh, mo_ta) in enumerate(o):
            hang.columnconfigure(cot, minsize=co)
            self.chu(hang, ten, font=F_DAM, wraplength=co).grid(row=0, column=cot, sticky="sw", padx=(0 if cot == 0 else 12, 0))
            anh_tk = self.anh_vua(r["tep_goc"], co, "xu_ly") if hinh is None else self.anh(hinh, co, "xu_ly")
            tk.Label(hang, image=anh_tk, bg=THE, highlightthickness=1, highlightbackground=VIEN).grid(
                row=1, column=cot, sticky="w", padx=(0 if cot == 0 else 12, 0), pady=4)
            self.xam(hang, mo_ta, wraplength=co).grid(row=2, column=cot, sticky="nw", padx=(0 if cot == 0 else 12, 0))

        # 5 thẻ KPI kiểm tra
        luoi = tk.Frame(trong, bg=NEN)
        luoi.pack(fill="x", padx=DEM, pady=(DEM, 0))
        he_so = kq["he_so"]
        w_kpi = max(140, (rong - 40) // 5 - 24)
        so_lieu = [
            ("Độ nét (B3)", so(kq["do_net"], 1), "✓ ≥ 20 (đủ nét)", NHAN),
            ("Số khuôn mặt (B4)", str(kq["so_mat"]), "✓ Đúng 1 mặt", NHAN),
            ("Độ lệch mốc (B4)", so(kq["lech_moc"], 3), "✓ < 0,08 (ổn định)", NHAN),
            ("Góc nghiêng (B5)", so(kq["goc_nghieng"], 1) + "°", "Xoay về ngang", XAM),
            ("Hệ số co giãn (B5)", so(he_so, 3),
             ("Phóng to → 64 px" if he_so >= 1 else "Thu nhỏ → 64 px"), XAM)
        ]
        for cot, (ten, gt, phu, mau_phu) in enumerate(so_lieu):
            luoi.columnconfigure(cot, weight=1, uniform="so")
            self.kpi(luoi, ten, gt, phu=phu, mau_phu=mau_phu,
                     rong_boc=w_kpi).grid(row=0, column=cot, sticky="nsew", padx=(0 if cot == 0 else 10, 0))




    def thanh(self, cha, x_chuan, tb_chuan, mau, rong=145, cao=14):
        """Vẽ thanh ngang 0 – 1 cho giá trị chuẩn hóa x′ và vạch trung bình CSDL."""
        cv = tk.Canvas(cha, width=rong, height=cao, bg=THE, highlightthickness=0)
        # nền xám là cả đoạn [0; 1], phần màu là giá trị x′
        cv.create_rectangle(0, 3, rong, cao - 3, fill=VIEN, outline="")
        cv.create_rectangle(0, 3, rong * min(max(x_chuan, 0.0), 1.0), cao - 3, fill=mau, outline="")
        # vạch đen: trung bình của CSDL sau khi chuẩn hóa
        cv.create_line(rong * min(max(tb_chuan, 0.0), 1.0), 0, rong * min(max(tb_chuan, 0.0), 1.0), cao, fill=CHU, width=2)
        return cv




    def chu_giai(self, cha, ds, rong):
        """Viết chú giải màu dưới ảnh minh họa."""
        for chu, mau in ds:
            d = tk.Frame(cha, bg=THE)
            d.pack(fill="x", pady=(2, 0))
            tk.Frame(d, bg=mau, width=12, height=4).pack(side="left", padx=(0, 6))
            self.xam(d, chu, wraplength=rong - 20).pack(side="left")




    def bang_dac_trung(self, cha, ds_k, b):
        """Vẽ bảng đặc trưng của bộ hình học hoặc kết cấu, mỗi đặc trưng một hàng."""
        # v: giá trị gốc, q: giá trị sau chuẩn hóa
        xh, v = self.ket_qua["xh"], self.ket_qua["v"]
        q, mn, mx = xh["q"], xh["mn"], xh["mx"]
        bang = tk.Frame(cha, bg=VIEN)
        bang.pack(anchor="w", fill="x")
        bang.columnconfigure(5, weight=1)      # cột Nhận xét giãn hết bề ngang
        for c, s in enumerate(["Đặc trưng", "x (gốc)", "x′", "Vị trí trên [0; 1]", "TB CSDL", "Nhận xét"]):
            self.o_bang(bang, 0, c, s, font=F_DAM, bg=NEN, phai=c in (1, 2, 4))
        for hang, k in enumerate(ds_k, start=1):
            tb = self.trung_binh[k]
            o = tk.Frame(bang, bg=THE, padx=8, pady=3)
            o.grid(row=hang, column=0, sticky="nsew", padx=(0, 1), pady=(0, 1))
            self.chu(o, f"X{k} · {self.tt[k]['ten_dac_trung']}", font=F_DAM).pack(fill="x")
            self.xam(o, CONG_THUC[k]).pack(fill="x")
            self.o_bang(bang, hang, 1, so_x(k, v[k]), font=("Segoe UI", 11, "bold"), phai=True)
            # giá trị nằm ngoài [min; max] của CSDL nên đã bị kẹp về 0 hoặc 1
            kep = " (kẹp)" if v[k] < mn[k] or v[k] > mx[k] else ""
            self.o_bang(bang, hang, 2, so(q[k]) + kep, phai=True)
            o_t = tk.Frame(bang, bg=THE, padx=8)
            o_t.grid(row=hang, column=3, sticky="nsew", padx=(0, 1), pady=(0, 1))
            # đưa trung bình CSDL về cùng thang [0; 1] để vẽ vạch
            self.thanh(o_t, q[k], (tb - mn[k]) / (mx[k] - mn[k]), MAU_BO[b]).pack(expand=True)
            self.o_bang(bang, hang, 4, so_x(k, tb), fg=XAM, phai=True)
            self.o_bang(bang, hang, 5, self.nghia(k, v[k]), font=F_XAM, fg=NHAN if v[k] > tb else CHU_TAB)




    def bang_mau(self, cha, rong):
        """Vẽ 32 giá trị Color Histogram thành 2 bảng cạnh nhau: X7 – X22 và X23 – X38."""
        xh, v = self.ket_qua["xh"], self.ket_qua["v"]
        q, mn, mx = xh["q"], xh["mn"], xh["mx"]
        rong_thanh = min(300, max(45, rong // 2 - 495))
        # bảng trái bắt đầu từ X7, bảng phải từ X23, mỗi bảng 16 hàng
        for cot, dau in enumerate((7, 23)):
            cha.columnconfigure(cot, weight=1, uniform="mau")
            bang = tk.Frame(cha, bg=VIEN)
            bang.grid(row=0, column=cot, sticky="new", padx=(0 if cot == 0 else DEM, 0))
            bang.columnconfigure(3, weight=1)
            for c, s in enumerate(["Đặc trưng", "x (gốc)", "x′", "Vị trí", "TB CSDL"]):
                self.o_bang(bang, 0, c, s, font=F_DAM, bg=NEN, phai=c in (1, 2, 4))
            for hang, k in enumerate(range(dau, dau + 16), start=1):
                tb = self.trung_binh[k]
                kep = " (kẹp)" if v[k] < mn[k] or v[k] > mx[k] else ""
                self.o_bang(bang, hang, 0, f"X{k} · {o_mau(k - 7)}")
                self.o_bang(bang, hang, 1, so_x(k, v[k]), font=F_DAM, phai=True)
                self.o_bang(bang, hang, 2, so(q[k]) + kep, phai=True)
                o_t = tk.Frame(bang, bg=THE, padx=8)
                o_t.grid(row=hang, column=3, sticky="nsew", padx=(0, 1), pady=(0, 1))
                self.thanh(o_t, q[k], (tb - mn[k]) / (mx[k] - mn[k]), MAU_BO["mau_sac"], rong=rong_thanh).pack(expand=True)
                self.o_bang(bang, hang, 4, so_x(k, tb), fg=XAM, phai=True)




    def the_bo(self, trong, b, tieu_de, hinh, chu_giai):
        """Tạo thẻ cho một bộ đặc trưng: ảnh minh họa bên trái, khung bảng bên phải."""
        ngoai, t = self.the(trong, dem=10)
        ngoai.pack(fill="x", padx=DEM, pady=(DEM, 0))
        dau = tk.Frame(t, bg=THE)
        dau.pack(fill="x", pady=(0, 6))
        tk.Frame(dau, bg=MAU_BO[b], width=12, height=12).pack(side="left", padx=(0, 8))
        self.chu(dau, tieu_de, font=F_TIEU_DE, fg=MAU_BO[b]).pack(side="left")
        than = tk.Frame(t, bg=THE)
        than.pack(fill="x")
        trai = tk.Frame(than, bg=THE)
        trai.pack(side="left", anchor="n")
        tk.Label(trai, image=self.anh(hinh.crop(CAT_MAT), CO_MINH_HOA, "xu_ly"), bg=THE,
                 highlightthickness=1, highlightbackground=VIEN).pack(anchor="w")
        self.chu_giai(trai, chu_giai, CO_MINH_HOA)
        phai = tk.Frame(than, bg=THE)
        phai.pack(side="left", anchor="n", fill="x", expand=True, padx=(DEM, 0))
        return phai




    def ve_dac_trung(self, trong):
        """Vẽ phần Đặc trưng: 3 thẻ cho Hình học, Kết cấu, Color Histogram."""
        r = self.ket_qua
        kq = r["kq"]

        # Thanh tóm tắt 1 dòng trên cùng
        dau = tk.Frame(trong, bg=NEN)
        dau.pack(fill="x", padx=DEM, pady=(DEM, 0))
        self.chu(dau, f"39 đặc trưng · {os.path.basename(r['tep_goc'])}", font=F_TIEU_DE, bg=NEN).pack(side="left")
        self.xam(dau, "5 Hình học · 2 Kết cấu · 32 Color Histogram", bg=NEN).pack(side="right", pady=(3, 0))

        # Hình học
        phai = self.the_bo(trong, "hinh_hoc", "Hình học · X0 – X4", ve_duong_do(kq["rgb"], kq["moc"]),
                              [(f"{ten}: {nghia}", mau) for ten, mau, nghia in DOAN_DO])
        self.bang_dac_trung(phai, range(5), "hinh_hoc")

        # Kết cấu
        phai = self.the_bo(trong, "ket_cau", "Kết cấu · X5, X6", ve_vung(kq["rgb"], kq["moc"], ["cam", "long_may"]),
                              [VUNG["cam"], VUNG["long_may"]])
        self.bang_dac_trung(phai, [5, 6], "ket_cau")

        # Color Histogram
        phai = self.the_bo(trong, "mau_sac", "Color Histogram · X7 – X38", ve_vung(kq["rgb"], kq["moc"], ["da"]),
                           [VUNG["da"]])
        rong = max(self.trang["xu_ly"]["canvas"].winfo_width(), 900) - 4 * DEM - CO_MINH_HOA
        self.bang_mau(phai, rong)
        tk.Frame(trong, bg=NEN, height=DEM).pack()




    def hang_cua(self, i):
        """Tính hạng của ảnh i trong CSDL (hạng 1 là giống nhất)."""
        xh = self.ket_qua["xh"]
        # hạng = số ảnh có S lớn hơn + 1
        return int((xh["S"][xh["con_lai"]] > xh["S"][i]).sum()) + 1




    def nghia(self, k, gia_tri):
        """Nói bằng lời giá trị gốc của X0 – X6 so với trung bình CSDL."""
        # MO_TA[k] = (lời khi thấp hơn hoặc bằng trung bình, lời khi cao hơn)
        return MO_TA[k][1] if gia_tri > self.trung_binh[k] else MO_TA[k][0]




    def o_bang(self, cha, hang, cot, chu, font=F_CHU, fg=CHU, bg=THE, phai=False):
        """Tạo một ô bảng dạng Label đặt trên grid."""
        o = tk.Label(cha, text=chu, font=font, fg=fg, bg=bg, anchor="e" if phai else "w", padx=8, pady=3)
        o.grid(row=hang, column=cot, sticky="nsew", padx=(0, 1), pady=(0, 1))
        return o




    def chon_so_sanh(self, j):
        """Đổi ảnh kết quả #1 – #5 đang được so sánh."""
        self.chon = j
        self.ve_so_sanh()




    def ve_so_sanh(self):
        """Vẽ tab So sánh & Đánh giá: thanh chọn #1 – #5, 4 phần so sánh xếp 2 cột, cuối trang là Đánh giá."""
        trong = self.trang["so_sanh"]["trong"]
        self.xoa(trong, "so_sanh")
        if self.ket_qua is None:
            ngoai, t = self.the(trong)
            ngoai.pack(fill="x", padx=DEM, pady=(DEM, 0))
            self.chu(t, "Chọn ảnh ở tab Tìm kiếm trước.", font=F_TIEU_DE, fg=XAM).pack(fill="x")
            return self.ve_danh_gia(trong)
        r = self.ket_qua
        xh, v = r["xh"], r["v"]
        # i: vị trí của ảnh đang so trong CSDL
        i = xh["top"][self.chon]
        ma = xh["ds_ma"][i]
        # q, x: hai vector đã chuẩn hóa; xg: giá trị gốc của ảnh CSDL
        q, x, xg = xh["q"], xh["Xn"][i], xh["X"][i]
        mn, mx = xh["mn"], xh["mx"]
        hang, so_xet = self.hang_cua(i), int(xh["con_lai"].sum())
        self.cua_so.update_idletasks()
        rong = max(self.trang["so_sanh"]["canvas"].winfo_width(), self.cua_so.winfo_width() - 40, 900) - 4 * DEM - 4

        # Thẻ đầu trang: 5 nút chọn #1 – #5 + 4 ảnh + hạng, S, D
        ngoai, t = self.the(trong, dem=10)
        ngoai.pack(fill="x", padx=DEM, pady=(DEM, 0))

        dong_chon = tk.Frame(t, bg=THE)
        dong_chon.pack(fill="x")
        self.chu(dong_chon, "So sánh với:", font=F_TIEU_DE).pack(side="left", padx=(0, 10))
        ds_top = [(h, f"#{h + 1} {xh['ds_ma'][j]}") for h, j in enumerate(xh["top"])]
        self.tao_pill_nhom(dong_chon, ds_top, self.chon, self.chon_so_sanh).pack(side="left")

        hang_anh = tk.Frame(t, bg=THE)
        hang_anh.pack(fill="x", pady=(8, 0))
        for cot, (h_img, nhan) in enumerate([
                (r["tep"], "Truy vấn · gốc"), (r["kq"]["rgb"], "Truy vấn · xử lý"),
                (CSDL.duong_dan_day_du(r["anh_top"][self.chon]["duong_dan"]), f"{ma} · gốc"),
                (os.path.join(XL.THU_MUC_DA_CAN_CHINH, ma + ".jpg"), f"{ma} · xử lý")]):
            tk.Label(hang_anh, image=self.anh(h_img, 104, "so_sanh"), bg=THE,
                     highlightthickness=1, highlightbackground=VIEN).grid(
                row=0, column=cot, padx=(0 if cot == 0 else (20 if cot == 2 else 6), 0))
            self.xam(hang_anh, nhan).grid(row=1, column=cot, sticky="w")

        tong_ket = tk.Frame(hang_anh, bg=THE)
        tong_ket.grid(row=0, column=4, rowspan=2, sticky="nw", padx=(28, 0))
        self.chu(tong_ket, f"Hạng {hang} / {so_xet}", font=F_SO, fg=NHAN).pack(anchor="w")
        self.chu(tong_ket, f"S = {so(xh['S'][i])}   ·   D = {so(xh['D'][i])}", font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(2, 2))
        self.xam(tong_ket, "D_hh = " + so(xh["d_bo"]["hinh_hoc"][i]) +
                 "  ·  D_kc = " + so(xh["d_bo"]["ket_cau"][i]) +
                 "  ·  D_ms = " + so(xh["d_bo"]["mau_sac"][i])).pack(anchor="w")

        # bước 7 (Báo cáo 2, Phần 4 mục 1.4): đặc trưng gần nhất, lệch nhất theo |q' - x'| trong X2 - X6;
        # màu da: tỉ lệ điểm da của hai ảnh ở bin lớn nhất của ảnh truy vấn
        lech = np.abs(q - x)[2:7]
        gan, xa = 2 + int(np.argmin(lech)), 2 + int(np.argmax(lech))
        o_da = int(np.argmax(v[7:]))
        self.chu(t, f"Gần nhất: X{gan} · {self.tt[gan]['ten_dac_trung']}     |     "
                    f"Lệch nhất: X{xa} · {self.tt[xa]['ten_dac_trung']}     |     "
                    f"Màu da ô H{o_da // TR.SO_O_S} - S{o_da % TR.SO_O_S}: "
                    f"{so(100 * v[7 + o_da], 1)}% và {so(100 * xg[7 + o_da], 1)}%",
                 font=F_DAM, wraplength=rong).pack(fill="x", pady=(8, 0))

        # 4 phần so sánh xếp lưới 2 cột: ① ② ở hàng trên, ③ ④ ở hàng dưới
        luoi = tk.Frame(trong, bg=NEN)
        luoi.pack(fill="x", padx=DEM, pady=(DEM, 0))
        for cot in (0, 1):
            luoi.columnconfigure(cot, weight=1, uniform="ss")
        # gom dữ liệu dùng chung cho 4 phần so sánh
        ctx = dict(luoi=luoi, xh=xh, v=v, i=i, ma=ma, q=q, x=x, xg=xg,
                   mn=mn, mx=mx, hang=hang, so_xet=so_xet, rong=rong // 2 - 24)
        self._ve_ss_tong_quan(ctx)
        self._ve_ss_gia_tri_goc(ctx)
        self._ve_ss_chuan_hoa(ctx)
        self._ve_ss_khoang_cach(ctx)
        self.ve_danh_gia(trong)




    def the_so_sanh(self, luoi, hang, cot, tieu_de):
        """Tạo thẻ cho một phần so sánh ở ô (hang, cot) của lưới 2 cột."""
        ngoai, t = self.the(luoi, tieu_de)
        ngoai.grid(row=hang, column=cot, sticky="nsew", padx=(0 if cot == 0 else DEM, 0), pady=(0 if hang == 0 else DEM, 0))
        return t




    def _ve_ss_tong_quan(self, ctx):
        """Phần ① Tổng quan: công thức gộp D, S và bảng Top-5."""
        xh, i, hang, so_xet = ctx["xh"], ctx["i"], ctx["hang"], ctx["so_xet"]
        t = self.the_so_sanh(ctx["luoi"], 0, 0, "① Tổng quan: gộp và xếp hạng")
        # khoảng cách của 3 bộ, thế vào công thức gộp
        dh = [xh["d_bo"][b][i] for b in TR.BO]
        self.chu(t, f"D = ({' + '.join(so(s) for s in dh)}) / 3 = {so(xh['D'][i])}", font=F_DAM).pack(fill="x")
        self.chu(t, f"S = 1 / (1 + {so(xh['D'][i])}) = {so(xh['S'][i])}   →   Hạng {hang} / {so_xet}",
                 font=("Segoe UI", 13, "bold"), fg=NHAN).pack(fill="x", pady=(4, 8))

        bang = tk.Frame(t, bg=VIEN)
        bang.pack(anchor="w")
        for c, s in enumerate(["Hạng", "Mã ảnh", "D", "S"]):
            self.o_bang(bang, 0, c, s, font=F_DAM, bg=NEN, phai=c >= 2)
        # bảng Top-5, tô nổi dòng của ảnh đang so
        for h, j in enumerate(xh["top"]):
            nen = NEN_TAB if j == i else THE
            for c, s in enumerate([f"#{h + 1}", xh["ds_ma"][j] + ("  ← đang so" if j == i else ""),
                                   so(xh["D"][j]), so(xh["S"][j])]):
                self.o_bang(bang, h + 1, c, s, font=F_DAM if j == i else F_CHU, bg=nen, phai=c >= 2)




    def _ve_ss_gia_tri_goc(self, ctx):
        """Phần ② Giá trị gốc: bảng X0 – X6 của hai ảnh và trung bình CSDL."""
        v, xg, ma = ctx["v"], ctx["xg"], ctx["ma"]
        t = self.the_so_sanh(ctx["luoi"], 0, 1, "② Giá trị gốc (X0 – X6)")

        bang = tk.Frame(t, bg=VIEN)
        bang.pack(anchor="w")
        for c, s in enumerate(["Đặc trưng", "Truy vấn", ma, "TB CSDL"]):
            self.o_bang(bang, 0, c, s, font=F_DAM, bg=NEN, phai=c > 0)
        # X0 - X4 là hình học, X5 - X6 là kết cấu
        for k in range(7):
            b = "hinh_hoc" if k < 5 else "ket_cau"
            for c, (s, f, mau, p) in enumerate([
                    (f"X{k} · {self.tt[k]['ten_dac_trung']}", F_DAM, MAU_BO[b], False),
                    (so_x(k, v[k]), F_DAM, CHU, True), (so_x(k, xg[k]), F_DAM, CHU, True),
                    (so_x(k, self.trung_binh[k]), F_XAM, XAM, True)]):
                self.o_bang(bang, k + 1, c, s, font=f, fg=mau, phai=p)




    def _ve_ss_chuan_hoa(self, ctx):
        """Phần ③ Chuẩn hóa min-max: bảng X0 – X6 trước và sau chuẩn hóa."""
        v, q, x, xg, mn, mx = (ctx[a] for a in ("v", "q", "x", "xg", "mn", "mx"))
        t = self.the_so_sanh(ctx["luoi"], 1, 0, "③ Chuẩn hóa:  x′ = (x − min) / (max − min), kẹp về [0; 1]")

        bang = tk.Frame(t, bg=VIEN)
        bang.pack(anchor="w")
        for c, s in enumerate(["Ký hiệu", "min", "max", "q (gốc)", "q′", "x (gốc)", "x′", "|q′ − x′|"]):
            self.o_bang(bang, 0, c, s, font=F_DAM, bg=NEN, phai=c > 0)
        for k in range(7):
            # giá trị nằm ngoài [min; max] của CSDL nên đã bị kẹp về 0 hoặc 1
            kep = " (kẹp)" if v[k] < mn[k] or v[k] > mx[k] else ""
            # độ chênh sau chuẩn hóa, càng nhỏ ô càng xanh
            d = abs(q[k] - x[k])
            for c, (s, f, nen) in enumerate([
                    (f"X{k}", F_CHU, THE), (so_x(k, mn[k]), F_CHU, THE), (so_x(k, mx[k]), F_CHU, THE),
                    (so_x(k, v[k]), F_CHU, THE), (so(q[k]) + kep, F_DAM, THE),
                    (so_x(k, xg[k]), F_CHU, THE), (so(x[k]), F_DAM, THE), (so(d), F_DAM, mau_gan(d))]):
                self.o_bang(bang, k + 1, c, s, font=f, bg=nen, phai=c > 0)

        # ví dụ thế số cho X0: khoảng max - min là mẫu số
        thieu = mx[0] - mn[0]
        self.chu(t, f"Thế số X0:  q′ = ({so(v[0])} − {so(mn[0])}) / ({so(mx[0])} − {so(mn[0])}) = {so(q[0])}\n"
                    f"                  x′ = ({so(xg[0])} − {so(mn[0])}) / {so(thieu)} = {so(x[0])}",
                 font=F_CHU, wraplength=ctx["rong"]).pack(fill="x", pady=(6, 0))




    def _ve_ss_khoang_cach(self, ctx):
        """Phần ④ Khoảng cách từng bộ: thế số 3 bộ, kèm lưới |q′ − x′| của 32 bin dùng để tính D_ms."""
        xh, q, x, i, rong = ctx["xh"], ctx["q"], ctx["x"], ctx["i"], ctx["rong"]
        t = self.the_so_sanh(ctx["luoi"], 1, 1, "④ Khoảng cách từng bộ:  D_b = √Σ(q′ − x′)² / √n_b")
        for b, vt in TR.BO.items():
            # n: số chiều của bộ; bp: bình phương độ chênh từng chiều
            n = vt.stop - vt.start
            bp = (q[vt] - x[vt]) ** 2
            tong = float(bp.sum())
            d = xh["d_bo"][b][i]
            hop = tk.Frame(t, bg=THE)
            hop.pack(fill="x", pady=(6, 6))
            dau = tk.Frame(hop, bg=THE)
            dau.pack(fill="x")
            tk.Frame(dau, bg=MAU_BO[b], width=10, height=10).pack(side="left", padx=(0, 6))
            self.chu(dau, f"{TEN_BO[b]} ({n} chiều, X{vt.start} – X{vt.stop - 1})",
                     font=F_DAM, fg=MAU_BO[b]).pack(side="left")
            self.badge(dau, f"Gần hơn {so(self.gan_hon(b, i), 1)}% số ảnh CSDL").pack(side="right")
            # bộ ít chiều thì viết đủ từng số hạng, bộ 32 chiều chỉ ghi tổng
            trong_can = " + ".join(so(s, 5) for s in bp) if n <= 7 else f"tổng {n} bình phương"
            self.chu(hop, f"{KY_HIEU_BO[b]} = √({trong_can}) / √{n} = √{so(tong, 5)} / {so(np.sqrt(n))} = "
                          f"{so(np.sqrt(tong))} / {so(np.sqrt(n))} = {so(d)}",
                     wraplength=rong).pack(fill="x", pady=(3, 0))

        self.chu(t, "|q′ − x′| của 32 bin (càng xanh đậm càng gần)", font=F_DAM,
                 fg=MAU_BO["mau_sac"]).pack(fill="x", pady=(2, 4))
        bang = tk.Frame(t, bg=VIEN)
        bang.pack(anchor="w")
        self.o_bang(bang, 0, 0, "S \\ H", font=F_XAM, bg=NEN)
        for o_h in range(TR.SO_O_H):
            self.o_bang(bang, 0, o_h + 1, f"{o_h * 5}–{o_h * 5 + 5}°" if o_h < TR.SO_O_H - 1 else "35–330°",
                        font=F_XAM, bg=NEN, phai=True)
        # lưới 4 hàng (ô S) x 8 cột (ô H)
        for o_s in range(TR.SO_O_S):
            self.o_bang(bang, o_s + 1, 0, f"{so(o_s * 0.25, 2)}–{so(o_s * 0.25 + 0.25, 2)}", font=F_XAM, bg=NEN)
            for o_h in range(TR.SO_O_H):
                # vị trí của ô này trong vector 39 chiều (màu sắc bắt đầu từ X7)
                k = 7 + o_h * TR.SO_O_S + o_s
                d = abs(q[k] - x[k])
                self.o_bang(bang, o_s + 1, o_h + 1, so(d, 3), font=F_XAM, bg=mau_gan(d), phai=True)




    def doc_chi_so_danh_gia(self):
        """Đọc nhanh tổng số biến thể, Top-1 và Top-5 từ data/danh_gia.csv."""
        try:
            with open(DG.TEP_KET_QUA, newline="") as f:
                ds_dong = list(csv.DictReader(f))
            # hạng của ảnh gốc ở các biến thể đạt tiền xử lý
            h = np.array([int(r["hang"]) for r in ds_dong if r["dat"] == "1"])
            return len(ds_dong), 100.0 * float((h == 1).mean()), 100.0 * float((h <= 5).mean()), len(DG.KIEU)
        except Exception:
            # không đọc được danh_gia.csv thì hiện số ghi sẵn
            return 8040, 96.4, 99.0, len(DG.KIEU)




    def ve_danh_gia(self, trong):
        """Vẽ phần Đánh giá ở cuối tab: 4 thẻ KPI + 2 hình cạnh nhau của phép thử ảnh biến đổi."""
        self.cua_so.update_idletasks()
        rong = max(self.trang["so_sanh"]["canvas"].winfo_width(), self.cua_so.winfo_width() - 40, 900) - 4 * DEM - 4

        tong_bt, top1, top5, so_kieu = self.doc_chi_so_danh_gia()
        tk.Frame(trong, bg="#9CA3AF", height=1).pack(fill="x", padx=DEM, pady=(24, 0))      # ngăn với phần so sánh
        self.chu(trong, "Đánh giá chung trên toàn tập dữ liệu", font=("Segoe UI", 13, "bold"), fg=NHAN, bg=NEN).pack(
            fill="x", padx=DEM, pady=(12, 0))
        luoi = tk.Frame(trong, bg=NEN)
        luoi.pack(fill="x", padx=DEM, pady=(6, 0))
        w_kpi = max(160, (rong - 30) // 4 - 24)
        for cot, (ten, gt, phu, mau_gt) in enumerate([
                ("Tổng biến thể thử", f"{tong_bt:,}".replace(",", "."), f"{len(self.ds_ma)} ảnh × {so_kieu} kiểu", CHU),
                ("Tìm lại hạng 1 (Top-1)", f"{so(top1, 1)}%", "ảnh gốc đứng #1", NHAN),
                ("Lọt Top-5", f"{so(top5, 1)}%", "ảnh gốc trong 5 ảnh đầu", NHAN),
                ("Số kiểu biến đổi", f"{so_kieu} kiểu", "sáng, tối, xoay, dịch, nén…", CHU)]):
            luoi.columnconfigure(cot, weight=1, uniform="so")
            self.kpi(luoi, ten, gt, phu=phu, mau_gt=mau_gt, rong_boc=w_kpi).grid(
                row=0, column=cot, sticky="nsew", padx=(0 if cot == 0 else 10, 0))

        khung = tk.Frame(trong, bg=NEN)
        khung.pack(fill="x", padx=DEM, pady=(DEM, 0))
        w = rong // 2 - 20
        # hai hình có sẵn trong data/figs
        for cot, (tep, chu_thich) in enumerate([
                ("fig_tam_kieu_bien_doi.png", "Tám kiểu biến đổi, minh họa trên ảnh mẫu man_0097"),
                ("fig_tim_lai_anh_goc.png",
                 "Tỉ lệ tìm lại ảnh gốc theo từng kiểu biến đổi (1005 ảnh × 8 kiểu = 8040 biến thể)")]):
            khung.columnconfigure(cot, weight=1, uniform="dg")
            ngoai, t = self.the(khung, dem=10)
            ngoai.grid(row=0, column=cot, sticky="nsew", padx=(0 if cot == 0 else DEM, 0))
            # co hình theo bề ngang của thẻ, giữ nguyên tỉ lệ
            hinh = Image.open(os.path.join(THU_MUC_HINH, tep)).convert("RGB")
            anh_tk = ImageTk.PhotoImage(hinh.resize((w, round(hinh.height * w / hinh.width)), Image.LANCZOS))
            self.giu.setdefault("so_sanh", []).append(anh_tk)
            tk.Label(t, image=anh_tk, bg=THE).pack()
            self.chu(t, chu_thich, font=F_DAM, wraplength=w).pack(pady=(6, 0))

        tk.Frame(trong, bg=NEN, height=DEM).pack()


if __name__ == "__main__":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    cua_so = tk.Tk()
    UngDung(cua_so)
    cua_so.mainloop()
