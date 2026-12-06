# -*- coding: utf-8 -*-
"""
Script: Process_Zip_Months_T05_T09_T10.py
Mục đích:
  Xử lý trọn vẹn 3 tháng dữ liệu mới (Tháng 5, 9, 10 năm 2025) theo kiến trúc
  "In-Memory ZIP Streaming & Single-Pass Multiprocessing":
  1. Đọc trực tiếp các file RAW bên trong file .zip lên RAM (io.BytesIO) mà KHÔNG giải nén ra ổ cứng.
  2. Chỉ đọc pyart.io.read() ĐÚNG 1 LẦN duy nhất để thực hiện đồng thời 2 nhiệm vụ:
     - Nhiệm vụ A (Gán nhãn): Tính phản hồi trung bình trọng số mũ Z_bar và phân loại 5 cấp độ mưa.
     - Nhiệm vụ B (Xuất ảnh): Vẽ ảnh PPI góc quét Sweep 0 vào buffer RAM, resize RGB (224x224)
       và lưu trực tiếp vào thư mục chung radar_images_224.
  3. Chạy đa tiến trình (3 workers, tự làm mới sau mỗi 500 file) để tối ưu cho laptop 4 CPU / 8GB RAM.
"""

import os
import sys
import io
import gc
import time
import zipfile
import warnings
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend không giao diện đồ họa, an toàn cho đa tiến trình
import matplotlib.pyplot as plt
import pyart
from PIL import Image

warnings.filterwarnings("ignore")

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==============================================================================
BASE_RAW_DIR = os.environ.get("RADAR_RAW_DIR", "./raw_zips")
IMAGE_OUT_DIR = os.environ.get("RADAR_IMG_OUT_DIR", os.path.join(BASE_RAW_DIR, "radar_images_224"))
CSV_OUT_DIR = os.environ.get("RADAR_CSV_DIR", "./data_csvs")

MONTH_CONFIGS = {
    5: {
        "zip_path": os.path.join(BASE_RAW_DIR, "2025 Pro-Raw T05.zip"),
        "csv_name": "Ketqua_Nowcasting_Thang_5.csv",
    },
    9: {
        "zip_path": os.path.join(BASE_RAW_DIR, "2025 Pro-Raw T09.zip"),
        "csv_name": "Ketqua_Nowcasting_Thang_9.csv",
    },
    10: {
        "zip_path": os.path.join(BASE_RAW_DIR, "2025 Pro-Raw T10.zip"),
        "csv_name": "Ketqua_Nowcasting_Thang_10.csv",
    },
}

# Biến toàn cục riêng cho từng Worker Process (tránh mở lại file ZIP nhiều lần)
_worker_zip = None
_worker_process_count = 0


def init_worker(zip_path):
    """
    Hàm khởi tạo chạy 1 lần khi mỗi Worker Process sinh ra.
    Mở sẵn file ZIP ở chế độ Read-Only để tra cứu vị trí file theo cơ chế Random Access O(1).
    """
    global _worker_zip, _worker_process_count
    _worker_zip = zipfile.ZipFile(zip_path, 'r')
    _worker_process_count = 0


def compute_weighted_dbz_and_label(radar):
    """
    Tính độ phản hồi trung bình trọng số mũ Z_bar theo công thức bài báo Le Hong Trang et al. (2025):
        w_i = 10^(100 * (1 - p_i))
        Z_bar = sum(N_i * w_i * mu_i) / sum(N_i * w_i)
    Trả về (Average_dBZ, Label).
    """
    sweep_slice = radar.get_slice(0)  # Lát cắt thấp nhất Sweep 0 (~0.5 độ)
    matrix = radar.fields['reflectivity']['data'][sweep_slice]

    # Loại bỏ các cổng không có tín hiệu phản hồi (masked / NaN)
    if np.ma.is_masked(matrix):
        valid_dbz = matrix[~matrix.mask].data if hasattr(matrix[~matrix.mask], 'data') else matrix[~matrix.mask]
    else:
        valid_dbz = matrix.flatten()

    valid_dbz = valid_dbz[~np.isnan(valid_dbz)]

    if len(valid_dbz) == 0:
        final_dbz = 0.0
    else:
        bins = [-np.inf] + list(range(0, 65, 5)) + [np.inf]
        counts, _ = np.histogram(valid_dbz, bins=bins)
        total_points = len(valid_dbz)
        ratios = counts / total_points

        weighted_sum = 0.0
        total_weight = 0.0

        for i in range(len(counts)):
            if counts[i] > 0:
                dbz_in_bin = valid_dbz[(valid_dbz >= bins[i]) & (valid_dbz < bins[i + 1])]
                bin_mean = np.mean(dbz_in_bin)
                ratio = ratios[i]
                weight = 10 ** (100 * (1 - ratio))
                weighted_sum += counts[i] * weight * bin_mean
                total_weight += counts[i] * weight

        final_dbz = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Phân loại 5 cấp độ mưa chuẩn khí tượng
    if final_dbz < 30:
        label = "Clear"
    elif 30 <= final_dbz < 40:
        label = "Light rain"
    elif 40 <= final_dbz < 47.5:
        label = "Moderate rain"
    elif 47.5 <= final_dbz < 55:
        label = "Heavy rain"
    else:
        label = "Very heavy rain"

    return round(float(final_dbz), 2), label


def render_ppi_to_png(radar, out_png_path):
    """
    Chiếu lát cắt Sweep 0 sang mặt phẳng Descartes (PPI), xuất vào buffer RAM,
    resize chuẩn RGB (224x224) bằng nội suy song tuyến tính (Bilinear) rồi lưu PNG.
    """
    fig = plt.figure(figsize=(2.24, 2.24), dpi=100)
    ax = fig.add_subplot(111)
    display = pyart.graph.RadarDisplay(radar)

    display.plot(
        'reflectivity', 0,
        vmin=-20, vmax=70,
        colorbar_flag=False,
        title_flag=False,
        ax=ax
    )

    ax.axis('off')
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)

    # Lưu thẳng vào vùng đệm RAM thay vì ghi file .tmp.png xuống ổ cứng
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format='png', pad_inches=0, transparent=False)
    plt.close(fig)
    img_buf.seek(0)

    with Image.open(img_buf) as img:
        img_resized = img.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
        img_resized.save(out_png_path, format='PNG', optimize=False)


def process_zip_entry(args):
    """
    Hàm xử lý Single-Pass cho 1 file RAW nằm bên trong file ZIP.
    """
    global _worker_zip, _worker_process_count
    zip_inner_path, out_png_path = args
    file_name = os.path.basename(zip_inner_path)

    try:
        # 1. Đọc luồng byte trực tiếp từ ZIP lên thanh RAM
        raw_bytes = _worker_zip.read(zip_inner_path)

        # 2. Bọc bằng tập tin ảo BytesIO và giải mã đúng 1 lần bằng Py-ART
        with io.BytesIO(raw_bytes) as raw_buf:
            radar = pyart.io.read(raw_buf)

        # 3. Nhiệm vụ A: Tính Z_bar và nhãn
        avg_dbz, label = compute_weighted_dbz_and_label(radar)

        # 4. Nhiệm vụ B: Xuất ảnh 224x224 (bỏ qua nếu ảnh đã tồn tại từ lần chạy trước)
        if not os.path.exists(out_png_path):
            render_ppi_to_png(radar, out_png_path)

        # Giải phóng bộ nhớ định kỳ tránh phình RAM
        _worker_process_count += 1
        if _worker_process_count % 100 == 0:
            plt.close('all')
            gc.collect()

        return {
            'File_Name': file_name,
            'Average_dBZ': avg_dbz,
            'Label': label
        }

    except Exception:
        plt.close('all')
        return None


def finalize_month_dataframe(records):
    """
    Chuyển danh sách kết quả thành DataFrame, trích xuất Datetime và sắp xếp trục thời gian.
    """
    df = pd.DataFrame(records)
    df['Timestamp_Str'] = df['File_Name'].str.extract(r'NHB(\d{12})')
    df['Datetime'] = pd.to_datetime(df['Timestamp_Str'], format='%y%m%d%H%M%S')
    df = df.sort_values(by='Datetime').reset_index(drop=True)

    # Giữ tương thích cột với file Tháng 6, 7, 8 trước đây
    df['Label_1_Hour_Later'] = df['Label'].shift(-12).fillna('No_Future_Data')
    return df[['File_Name', 'Datetime', 'Average_dBZ', 'Label', 'Label_1_Hour_Later']]


def process_month(month_num, workers=3, limit=None, force=False):
    cfg = MONTH_CONFIGS[month_num]
    zip_path = cfg["zip_path"]
    out_csv_path = os.path.join(CSV_OUT_DIR, cfg["csv_name"])

    if not limit and not force and os.path.exists(out_csv_path):
        print(f"\n[SKIP] Tháng {month_num:02d} đã hoàn tất từ trước tại: {out_csv_path}")
        return

    print("\n" + "=" * 72)
    print(f"BẮT ĐẦU XỬ LÝ THÁNG {month_num:02d}/2025 TỪ FILE NÉN:")
    print(f"  -> Nguồn ZIP : {zip_path}")
    print(f"  -> Đích CSV  : {out_csv_path}")
    print(f"  -> Đích Ảnh  : {IMAGE_OUT_DIR}")
    print("=" * 72)

    if not os.path.exists(zip_path):
        print(f"[LỖI] Không tìm thấy file ZIP: {zip_path}")
        return

    # Quét danh sách file bên trong ZIP (chỉ mất < 0.2s nhờ đọc Central Directory)
    with zipfile.ZipFile(zip_path, 'r') as z:
        entries = [
            n for n in z.namelist()
            if os.path.basename(n).startswith('NHB') and not n.endswith('/')
        ]

    entries.sort()
    if limit is not None and limit > 0:
        entries = entries[:limit]
        print(f"[CHẾ ĐỘ THỬ NGHIỆM] Giới hạn chạy thử {len(entries)} file đầu tiên.")

    total_files = len(entries)
    print(f"-> Tổng số file tìm thấy trong ZIP: {total_files:,} file.")
    print(f"-> Khởi chạy {workers} tiến trình con song song (max_tasks_per_child=500)...\n")

    tasks = []
    for entry in entries:
        fname = os.path.basename(entry)
        out_png_name = os.path.splitext(fname)[0] + ".png"
        out_png_path = os.path.join(IMAGE_OUT_DIR, out_png_name)
        tasks.append((entry, out_png_path))

    records = []
    failed_count = 0
    start_time = time.time()

    chunk_sz = min(20, max(1, total_files // (workers * 4)))
    with ProcessPoolExecutor(
        max_workers=workers,
        max_tasks_per_child=2000,
        initializer=init_worker,
        initargs=(zip_path,)
    ) as executor:
        for idx, res in enumerate(executor.map(process_zip_entry, tasks, chunksize=chunk_sz), 1):
            if res is not None:
                records.append(res)
            else:
                failed_count += 1

            # In tiến độ mỗi 250 file (hoặc mỗi 5 file nếu đang chạy test)
            log_step = 5 if (limit and limit <= 50) else 250
            if idx % log_step == 0 or idx == total_files:
                elapsed = time.time() - start_time
                speed = idx / elapsed if elapsed > 0 else 0
                eta_min = ((total_files - idx) / speed) / 60.0 if speed > 0 else 0
                print(
                    f"  [Tháng {month_num:02d}] Tiến độ: {idx:,}/{total_files:,} "
                    f"({idx / total_files * 100:5.1f}%) | "
                    f"Tốc độ: {speed:4.2f} file/s | "
                    f"Còn lại: ~{eta_min:4.1f} phút | Lỗi: {failed_count}",
                    flush=True
                )

            # Lưu checkpoint tạm mỗi 2,000 file khi chạy thật
            if not limit and idx % 2000 == 0 and len(records) > 0:
                partial_df = finalize_month_dataframe(records)
                partial_df.to_csv(out_csv_path + ".partial", index=False, encoding='utf-8')

    elapsed_total = time.time() - start_time
    print(f"\n-> Hoàn tất Tháng {month_num:02d} trong {elapsed_total:.1f} giây ({elapsed_total/60:.2f} phút).")
    print(f"-> Thành công: {len(records):,} file | Bỏ qua/Lỗi: {failed_count} file.")

    if len(records) > 0 and not limit:
        final_df = finalize_month_dataframe(records)
        final_df.to_csv(out_csv_path, index=False, encoding='utf-8')
        partial_file = out_csv_path + ".partial"
        if os.path.exists(partial_file):
            os.remove(partial_file)
        print(f"-> Đã lưu file CSV chính thức: {out_csv_path}")
    elif len(records) > 0 and limit:
        test_csv = out_csv_path.replace(".csv", "_TEST_SAMPLE.csv")
        final_df = finalize_month_dataframe(records)
        final_df.to_csv(test_csv, index=False, encoding='utf-8')
        print(f"-> [TEST] Đã lưu kết quả chạy thử vào: {test_csv}")
        print("\n5 dòng mẫu kết quả vừa tính toán:")
        print(final_df.head(5).to_string(index=False))


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Xử lý trực tiếp 3 tháng radar RAW từ ZIP (T05, T09, T10)")
    parser.add_argument("--months", nargs="+", type=int, default=[5, 9, 10], help="Danh sách tháng cần chạy (vd: --months 5 9 10)")
    parser.add_argument("--workers", type=int, default=3, help="Số tiến trình song song (Khuyến nghị: 3 trên máy 4 CPU)")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số file chạy thử để đo tốc độ")
    parser.add_argument("--force", action="store_true", help="Bắt buộc chạy lại kể cả khi file CSV tháng đã tồn tại")
    args = parser.parse_args()

    os.makedirs(IMAGE_OUT_DIR, exist_ok=True)
    os.makedirs(CSV_OUT_DIR, exist_ok=True)

    for m in args.months:
        if m not in MONTH_CONFIGS:
            print(f"[CẢNH BÁO] Tháng {m} không nằm trong danh sách hỗ trợ (5, 9, 10).")
            continue
        process_month(m, workers=args.workers, limit=args.limit, force=args.force)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
