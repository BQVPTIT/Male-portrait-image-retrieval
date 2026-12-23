# Male-portrait-image-retrieval

Hệ CSDL lưu trữ và tìm kiếm ảnh chân dung đàn ông (top-5 ảnh tương đồng) – BTL Hệ CSDL Đa phương tiện, Nhóm 19, D23 PTIT.

## Cấu trúc

```
xu_ly_anh.py        các phép xử lý ảnh tự code bằng numpy
tien_xu_ly.py       tiền xử lý 6 bước: đọc → xám → độ nét → mặt + 68 điểm mốc → căn chỉnh → lọc nền;
                    làm vuông ảnh truy vấn chưa đúng 256×256
trich_rut.py        vector đặc trưng 39 chiều (5 hình học + 2 kết cấu + 32 màu)
csdl.py             CSDL SQLite 2 bảng (anh 1–1 dac_trung qua khóa ngoại ma_anh): tạo, nạp, kiểm tra, thêm ảnh
                    (thêm ảnh xong tự tính lại min_max.json)
tim_kiem.py         chuẩn hóa min-max, khoảng cách từng bộ, S = 1/(1+D), top-5 (đọc dữ liệu từ CSDL)
danh_gia.py         phép thử ảnh biến đổi (8 kiểu × 1005 ảnh) → data/danh_gia.csv
giao_dien.py        giao diện demo Tkinter
chuan_hoa_anh.py    đưa ảnh mọi định dạng về JPG 256×256 (làm trước 6 bước tiền xử lý)

data/anh256/        1005 ảnh 256×256 .jpg (man_0001 … man_1005)
data/               dac_trung.csv, min_max.json, khuon_mat.db (CSDL), danh_gia.csv;
                    tien_xu_ly/ sinh lại được khi chạy; anh_moi/ 2 ảnh dùng khi demo
data/figs/          2 hình top-5 của hai ảnh demo, 2 hình của phần Đánh giá;
                    4 hình của Báo cáo 1 (Hình 1.4, 1.5, 1.6, 2.2)
models/             shape_predictor_68_face_landmarks.dat (mô hình 68 điểm mốc của dlib, 95 MB)
bao_cao/            đề bài (.xlsx) và 2 báo cáo đã nộp (.pdf)
```

## Tải dữ liệu

Trang web GitHub chỉ hiển thị tối đa 1000 tệp trong một thư mục, nên khi xem trên web sẽ không thấy hết ảnh trong `data/anh256/`.
Tải thư mục `data` mới nhất, có đủ 1005 ảnh thu thập ban đầu, tại đây:
https://drive.google.com/drive/folders/1qsXiGcpVe2GZKg1e-i1tyX50rbgoCghH?usp=sharing

## Cài đặt (máy mới)

1. Python 3.10, tạo môi trường ảo: `python -m venv venv310`, rồi `venv310\Scripts\activate`.
2. `pip install -r requirements.txt`. Nếu cài `dlib` báo lỗi biên dịch trên Windows: cài CMake và
   Visual Studio Build Tools (C++), rồi chạy lại lệnh.
3. Mô hình 68 điểm mốc đã có sẵn trong `models/`. Nếu thiếu, tải bản gốc rồi giải nén vào đó:
   http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

## Chạy

```
python chuan_hoa_anh.py anh_moi/ anh_256/   # đưa ảnh mới về JPG 256×256
python csdl.py                              # tạo lại CSDL từ dac_trung.csv + min_max.json và kiểm tra toàn vẹn
python giao_dien.py                         # giao diện: Upload ảnh / Chọn ảnh trong CSDL
python tim_kiem.py duong_dan_anh.jpg        # tìm 5 ảnh giống một ảnh mới (in ra màn hình)
python danh_gia.py                          # phép thử ảnh biến đổi (khoảng 8 phút)
```

Dựng lại toàn bộ từ ảnh gốc (chỉ khi đổi bộ ảnh), chạy lần lượt:

```
python tien_xu_ly.py                        # 1005 ảnh → data/tien_xu_ly/
python trich_rut.py                         # → data/dac_trung.csv
python -c "import csdl, tim_kiem; tim_kiem.tinh_min_max(csdl.doc_tep_dac_trung()[1])"   # → data/min_max.json
python csdl.py                              # → data/khuon_mat.db
```

Trên máy nhóm dùng Python của môi trường ảo: `venv310\Scripts\python.exe giao_dien.py`.
