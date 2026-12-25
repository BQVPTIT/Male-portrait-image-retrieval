import os
import sys
import numpy as np
import cv2

import xu_ly_anh as XL
from tien_xu_ly import thu_nho_khoi

DUOI_DOC = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif")


def doc_anh(tep):
    """
    - File: chuan_hoa_anh.py. Dùng để: đọc ảnh mọi định dạng thành ma trận RGB 3 kênh.
    - Dựa trên: cv2.imdecode, chuẩn hóa ảnh 16-bit, ảnh xám 1 kênh và trộn kênh Alpha nền trắng.
    - Ứng dụng: hỗ trợ đọc nhiều định dạng (PNG, BMP, WEBP, TIFF...) ngoài JPG.
    - Cách khác: dùng thư viện Pillow.
    """
    bo_dem = np.fromfile(tep, dtype=np.uint8)
    anh = cv2.imdecode(bo_dem, cv2.IMREAD_UNCHANGED)
    if anh is None:
        return None
    if anh.dtype != np.uint8:                      # ảnh 16 bit -> 8 bit
        anh = (anh / 257.0).round().astype(np.uint8)
    if anh.ndim == 2:                              # ảnh xám -> 3 kênh
        return np.stack([anh] * 3, axis=2)
    if anh.shape[2] == 4:                          # BGRA: trộn lên nền trắng
        a = anh[:, :, 3:4] / 255.0
        anh = np.round(a * anh[:, :, :3] + (1 - a) * 255.0).astype(np.uint8)
    return anh[:, :, 2::-1].copy()                 # BGR -> RGB




def ve_256(rgb):
    """
    - File: chuan_hoa_anh.py. Dùng để: đưa ảnh về đúng kích thước 256 x 256.
    - Dựa trên: cắt vuông giữa ảnh theo cạnh ngắn, thu nhỏ khối k x k và nội suy song tuyến tính.
    - Ứng dụng: chuẩn hóa cỡ ảnh không làm méo mặt trước bước kiểm tra B1.
    - Cách khác: cắt vuông quanh khuôn mặt (tien_xu_ly.lam_vuong).
    """
    h, w = rgb.shape[:2]
    a = min(h, w)
    y0, x0 = (h - a) // 2, (w - a) // 2
    vuong = thu_nho_khoi(rgb[y0:y0 + a, x0:x0 + a], max(1, a // XL.CANH_ANH))
    n = vuong.shape[0]
    # tọa độ tâm điểm ảnh mới trên ảnh vuông n x n
    toa_do = np.minimum((np.arange(XL.CANH_ANH) + 0.5) * n / XL.CANH_ANH - 0.5, n - 1.001).clip(0)
    ys, xs = np.meshgrid(toa_do, toa_do, indexing="ij")
    return np.clip(np.round(XL.noi_suy_song_tuyen(vuong, xs, ys)), 0, 255).astype(np.uint8)




def chuan_hoa_mot(tep_vao, thu_muc_ra):
    """
    - File: chuan_hoa_anh.py. Dùng để: chuẩn hóa một ảnh và lưu thành tệp JPG 256 x 256.
    - Dựa trên: gọi doc_anh -> ve_256 -> mã hóa JPG chất lượng 95 (đảo kênh RGB -> BGR).
    - Ứng dụng: chuyển ảnh thu thập mới hoặc ảnh truy vấn về đúng quy cách đầu vào.
    - Cách khác: chuyển đổi thủ công bằng phần mềm sửa ảnh.
    """
    rgb = doc_anh(tep_vao)
    if rgb is None:
        return False, "khong doc duoc anh"
    ra = ve_256(rgb)
    ten = os.path.splitext(os.path.basename(tep_vao))[0] + ".jpg"
    tep_ra = os.path.join(thu_muc_ra, ten)
    ok, bo_dem = cv2.imencode(".jpg", ra[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        return False, "khong ghi duoc JPG"
    bo_dem.tofile(tep_ra)
    return True, tep_ra




def chay(vao, thu_muc_ra):
    """
    - File: chuan_hoa_anh.py. Dùng để: chuẩn hóa hàng loạt một tệp hoặc cả thư mục ảnh.
    - Dựa trên: lọc tệp theo DUOI_DOC, gọi chuan_hoa_mot từng ảnh và in kết quả OK/LOI.
    - Ứng dụng: chạy qua CLI cho cả thư mục mà không bị dừng bởi một tệp lỗi.
    - Cách khác: xử lý thủ công từng ảnh.
    """
    os.makedirs(thu_muc_ra, exist_ok=True)
    if os.path.isdir(vao):
        ds = [os.path.join(vao, f) for f in sorted(os.listdir(vao)) if f.lower().endswith(DUOI_DOC)]
    else:
        ds = [vao]
    dat = 0
    for p in ds:
        ok, kq = chuan_hoa_mot(p, thu_muc_ra)
        dat += ok
        print(("OK   " if ok else "LOI  ") + os.path.basename(p) + ("" if ok else "  -> " + kq))
    print(f"Xong: {dat}/{len(ds)} anh -> {thu_muc_ra}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Cach chay: python chuan_hoa_anh.py <anh hoac thu muc anh> <thu muc ra>")
        sys.exit(1)
    chay(sys.argv[1], sys.argv[2])
