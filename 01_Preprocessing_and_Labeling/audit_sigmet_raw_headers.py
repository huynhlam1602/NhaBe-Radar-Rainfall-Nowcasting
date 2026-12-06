# -*- coding: utf-8 -*-
"""
audit_sigmet_raw_headers.py
===========================
Công cụ kiểm chứng (audit) phần đầu nhị phân chuẩn SIGMET/IRIS trên tập tệp
radar thô (.RAW) — hỗ trợ cả thư mục chứa các tệp nén .zip lẫn thư mục chứa
trực tiếp các tệp .RAW — không phụ thuộc đường dẫn ổ đĩa cá nhân.

Cơ sở kỹ thuật (Vaisala IRIS Programmer's Manual, M211318EN):
- Các byte offset nhị phân dưới đây đã được đối chiếu xác nhận khớp 100% với bộ giải mã
  pyart.io.sigmet.SigmetFile trên các tệp .RAW mẫu, sau đó script quét trực tiếp toàn bộ
  tập dữ liệu bằng bộ đọc nhị phân thuần Python (không gọi Py-ART khi chạy hàng loạt).
- Phạm vi kiểm chứng tập trung vào các thuộc tính mà pipeline thực sự sử dụng:
  (1) Cờ UTC (Bit 11 trong ymds_time — thuộc tính của dấu thời gian header tệp .RAW,
      độc lập với góc quét),
  (2) Đối chiếu chéo dấu thời gian header với mã tên tệp NHBYYMMDDHHMMSS,
  (3) Góc nâng Sweep 0 (~0.5 độ) là góc nâng thấp nhất trong lát cắt được sử dụng,
  (4) Số sweep (4 vs 8), cấu hình khoảng cách (last_bin, nbins, bước cổng) và ma trận
      chuyển trạng thái theo thời gian.
- Record 1 (6.144 bytes): product_hdr.
- Record 2 bắt đầu tại byte offset 6.144: ingest_header.
  + offset +94   (<H):      number_sweeps_completed
  + offset +100  (<iHHHH):  ymds_time (12 bytes):
                              - Byte 0..3  (int32):  số giây kể từ 00:00
                              - Byte 4..5  (uint16): milliseconds & bit cờ thời gian
                                  * Bit 10: Daylight Saving Time (DST)
                                  * Bit 11: Time is UTC  --> is_utc = bool(ms & (1 << 11))
                                  * Bit 12: Local time is DST
                              - Byte 6..7  (uint16): năm
                              - Byte 8..9  (uint16): tháng
                              - Byte 10..11(uint16): ngày
  + offset +1264 (<iiHHii): task_range_info (first_bin_cm, last_bin_cm,
                            number_input_bins, number_output_bins,
                            step_input_bins_cm, step_output_bins_cm)
  + offset +1436 (<nH):     task_scan_info.fixed_angle (deg = raw_uint16 * 360 / 65536)

Cách chạy tái lập:
    python 01_Preprocessing_and_Labeling/audit_sigmet_raw_headers.py ^
        --raw-dir /path/to/raw_zips_or_files ^
        --out-dir data
"""

import argparse
import csv
import os
import re
import statistics
import struct
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Binary offsets inside SIGMET/IRIS RAW file (Record 2 = ingest_header starts at 6144)
REC2_BASE = 6144
OFF_NSWEEPS = REC2_BASE + 94        # uint16 number_sweeps_completed
OFF_VTIME = REC2_BASE + 100         # <iHHHH ymds_time (seconds, ms_flags, year, month, day)
OFF_RANGE_INFO = REC2_BASE + 1264   # <iiHHii task_range_info
OFF_ELEV0 = REC2_BASE + 1436        # <{nsweeps}H binary elevation angles

UTC_BIT_MASK = 1 << 11              # Bit 11 of ymds_time.milliseconds = Time is UTC

# Hai cấu hình chuẩn của Trạm Radar Nhà Bè (NHB):
# (nsweeps, first_bin_km, last_bin_km, n_output_bins, step_m, rmax_gate_km, sweep0_deg)
CFG_A_KEY = (4, 0.0, 300.0, 500, 600.0, 299.4, 0.5)   # 4 sweeps, cự ly cấu hình 300 km, bước 600 m
CFG_B_KEY = (8, 0.0, 120.0, 500, 240.0, 119.76, 0.5)  # 8 sweeps, cự ly cấu hình 120 km, bước 240 m

FN_PATTERN = re.compile(r"([A-Z]{3})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")


def parse_sigmet_header(buf: bytes):
    """Giải mã trực tiếp các trường metadata cốt lõi từ 8.192 byte đầu của tệp SIGMET/IRIS."""
    nsweeps = struct.unpack_from("<H", buf, OFF_NSWEEPS)[0]
    sec, ms_flags, yr, mo, dy = struct.unpack_from("<iHHHH", buf, OFF_VTIME)
    fbin, lbin, nib, nob, sinp, sout = struct.unpack_from("<iiHHii", buf, OFF_RANGE_INFO)
    raw_els = struct.unpack_from(f"<{nsweeps}H", buf, OFF_ELEV0) if 0 < nsweeps <= 40 else ()
    return nsweeps, (sec, ms_flags, yr, mo, dy), (fbin, lbin, nib, nob, sinp, sout), raw_els


def audit_single_buffer(bname: str, buf: bytes):
    """Phân tích 1 tệp .RAW từ 8.192 byte đầu và trả về dict kết quả kiểm chứng."""
    if len(buf) < OFF_ELEV0 + 80:
        raise ValueError(f"Header quá ngắn ({len(buf)} bytes)")

    nsweeps, (sec, ms_flags, yr, mo, dy), (fbin, lbin, nib, nob, sinp, sout), raw_els = parse_sigmet_header(buf)
    angles = tuple(round(e * 360.0 / 65536.0, 2) for e in raw_els)
    el0 = round(raw_els[0] * 360.0 / 65536.0, 4) if raw_els else -1.0

    # 1. Đọc trực tiếp Bit 11 trong trường milliseconds của ymds_time (không đoán từ tên tệp)
    is_utc = bool(ms_flags & UTC_BIT_MASK)

    # 2. Kiểm tra Sweep 0 có phải góc nâng thấp nhất
    sweep0_is_min = bool(angles) and (angles[0] == min(angles))

    # 3. Đối chiếu chéo dấu thời gian header với mã tên tệp (ví dụ NHBYYMMDDHHMMSS)
    hh, mi, ss = sec // 3600, (sec % 3600) // 60, sec % 60
    dt_utc = datetime(yr, mo, dy, hh, mi, ss, tzinfo=timezone.utc)
    ts_match = False
    m_fn = FN_PATTERN.search(bname.upper())
    if m_fn:
        _, yy, mm, dd, f_h, f_m, f_s = m_fn.groups()
        ts_match = (2000 + int(yy), int(mm), int(dd), int(f_h), int(f_m), int(f_s)) == (yr, mo, dy, hh, mi, ss)

    # 4. Xác định cấu hình khoảng cách quét & tâm cổng cuối
    rmax_km = round((fbin / 100.0 + (nob - 1) * (sout / 100.0)) / 1000.0, 2)
    cfg_key = (
        nsweeps,
        round(fbin / 1e5, 2),
        round(lbin / 1e5, 2),
        nob,
        round(sout / 100.0, 1),
        rmax_km,
        angles[0] if angles else -1.0,
    )
    if cfg_key == CFG_A_KEY:
        state = "A"
    elif cfg_key == CFG_B_KEY:
        state = "B"
    else:
        state = "OTHER"

    return {
        "ts_epoch": int(dt_utc.timestamp()),
        "month": f"{yr:04d}-{mo:02d}",
        "filename": bname,
        "state": state,
        "nsweeps": nsweeps,
        "last_bin_km": round(lbin / 1e5, 2),
        "nbins": nob,
        "step_m": round(sout / 100.0, 1),
        "rmax_gate_km": rmax_km,
        "sweep0_deg": el0,
        "is_utc": is_utc,
        "ts_match": ts_match,
        "sweep0_is_min": sweep0_is_min,
    }


def iter_raw_sources(raw_dir: Path):
    """
    Tự động duyệt các tệp .RAW từ:
    - Các tệp nén *.zip trong raw_dir (đọc tuần tự theo header_offset để tránh seek thrashing HDD), hoặc
    - Các tệp *.RAW* trực tiếp trong raw_dir (khi không có file .zip).
    """
    zip_files = sorted(raw_dir.glob("*.zip"))
    if zip_files:
        for zpath in zip_files:
            with zipfile.ZipFile(zpath, "r") as zf:
                infos = sorted(
                    [
                        zi for zi in zf.infolist()
                        if not zi.is_dir() and ".RAW" in os.path.basename(zi.filename).upper()
                    ],
                    key=lambda zi: zi.header_offset,
                )
                for zi in infos:
                    bname = os.path.basename(zi.filename)
                    try:
                        with zf.open(zi, "r") as fp:
                            buf = fp.read(8192)
                        yield bname, buf, None
                    except Exception as exc:
                        yield bname, None, exc
    else:
        raw_files = sorted(
            p for p in raw_dir.rglob("*") if p.is_file() and ".RAW" in p.name.upper()
        )
        for rpath in raw_files:
            try:
                with open(rpath, "rb") as fp:
                    buf = fp.read(8192)
                yield rpath.name, buf, None
            except Exception as exc:
                yield rpath.name, None, exc


def compute_transitions(records, gap_threshold_sec: int = 900):
    """Tính thống kê chuyển trạng thái (A->B, B->A, A->A, B->B) theo thứ tự thời gian thực tế."""
    records_sorted = sorted(records, key=lambda r: (r["ts_epoch"], r["filename"]))
    dup_ts = sum(
        1 for i in range(1, len(records_sorted))
        if records_sorted[i]["ts_epoch"] == records_sorted[i - 1]["ts_epoch"]
    )

    buckets = {
        "all_consecutive": Counter(),
        "continuous_le_15m": Counter(),
        "gap_gt_15m": Counter(),
    }
    dts = {
        scope: {"A->B": [], "B->A": [], "A->A": [], "B->B": []}
        for scope in buckets
    }

    for i in range(1, len(records_sorted)):
        prev_r, curr_r = records_sorted[i - 1], records_sorted[i]
        dt_sec = curr_r["ts_epoch"] - prev_r["ts_epoch"]
        trans = f"{prev_r['state']}->{curr_r['state']}"
        scope = "continuous_le_15m" if dt_sec <= gap_threshold_sec else "gap_gt_15m"

        buckets["all_consecutive"][trans] += 1
        buckets[scope][trans] += 1
        if trans in dts["all_consecutive"]:
            dts["all_consecutive"][trans].append(dt_sec)
            dts[scope][trans].append(dt_sec)

    rows = []
    for scope in ("all_consecutive", "continuous_le_15m", "gap_gt_15m"):
        cnt = buckets[scope]
        tot_pairs = sum(cnt.values())
        for trans in ("A->B", "B->A", "A->A", "B->B"):
            c = cnt.get(trans, 0)
            pct = round(100.0 * c / tot_pairs, 4) if tot_pairs else 0.0
            vals = dts[scope][trans]
            med_sec = round(statistics.median(vals), 1) if vals else ""
            rows.append({
                "Scope": scope,
                "Transition": trans,
                "Count": c,
                "Scope_Total_Pairs": tot_pairs,
                "Percent": pct,
                "Median_Delta_Sec": med_sec,
            })
        alt = cnt.get("A->B", 0) + cnt.get("B->A", 0)
        same = cnt.get("A->A", 0) + cnt.get("B->B", 0)
        rows.append({
            "Scope": scope,
            "Transition": "ALTERNATING_TOTAL (A->B + B->A)",
            "Count": alt,
            "Scope_Total_Pairs": tot_pairs,
            "Percent": round(100.0 * alt / tot_pairs, 4) if tot_pairs else 0.0,
            "Median_Delta_Sec": "",
        })
        rows.append({
            "Scope": scope,
            "Transition": "SAME_STATE_TOTAL (A->A + B->B)",
            "Count": same,
            "Scope_Total_Pairs": tot_pairs,
            "Percent": round(100.0 * same / tot_pairs, 4) if tot_pairs else 0.0,
            "Median_Delta_Sec": "",
        })

    return rows, dup_ts


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm chứng metadata nhị phân SIGMET/IRIS (cờ UTC Bit 11, Sweep 0, cấu hình quét và ma trận chuyển trạng thái)."
    )
    parser.add_argument(
        "--raw-dir",
        required=True,
        help="Đường dẫn thư mục chứa các tệp nén .zip hoặc các tệp radar .RAW gốc.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="Thư mục xuất 2 tệp CSV tổng hợp (mặc định: ../data).",
    )
    parser.add_argument(
        "--gap-threshold-sec",
        type=int,
        default=900,
        help="Ngưỡng tách khoảng gián đoạn thời gian tính bằng giây (mặc định: 900s = 15 phút).",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {raw_dir}")

    t_start = time.time()
    records = []
    monthly_stats = defaultdict(lambda: Counter())
    total_errors = 0

    for bname, buf, io_err in iter_raw_sources(raw_dir):
        if io_err is not None or buf is None:
            total_errors += 1
            monthly_stats["UNKNOWN"]["errors"] += 1
            continue
        try:
            rec = audit_single_buffer(bname, buf)
            records.append(rec)
            ms = monthly_stats[rec["month"]]
            ms["total"] += 1
            ms[f"state_{rec['state']}"] += 1
            if rec["is_utc"]:
                ms["utc"] += 1
            if rec["ts_match"]:
                ms["ts_match"] += 1
            if rec["sweep0_is_min"]:
                ms["sweep0_min"] += 1
        except Exception:
            total_errors += 1
            monthly_stats["UNKNOWN"]["errors"] += 1

    if not records:
        raise RuntimeError(f"Không tìm thấy tệp .RAW hợp lệ nào trong {raw_dir}")

    monthly_rows = []
    for month_key in sorted(k for k in monthly_stats if k != "UNKNOWN"):
        ms = monthly_stats[month_key]
        tot = ms["total"]
        n_a = ms["state_A"]
        n_b = ms["state_B"]
        n_other = ms["state_OTHER"]
        monthly_rows.append({
            "Month": month_key,
            "Total_RAW": tot,
            "Config_A_300km_4sw": n_a,
            "Config_A_Pct": round(100.0 * n_a / tot, 2),
            "Config_B_120km_8sw": n_b,
            "Config_B_Pct": round(100.0 * n_b / tot, 2),
            "Other_Configs": n_other,
            "Errors": ms["errors"],
            "UTC_Flag_Count": ms["utc"],
            "Timestamp_Match_Count": ms["ts_match"],
            "Sweep0_Min_Angle_Count": ms["sweep0_min"],
        })

    tot_all = len(records) + total_errors
    tot_a = sum(r["Config_A_300km_4sw"] for r in monthly_rows)
    tot_b = sum(r["Config_B_120km_8sw"] for r in monthly_rows)
    tot_other = sum(r["Other_Configs"] for r in monthly_rows)
    tot_utc = sum(r["UTC_Flag_Count"] for r in monthly_rows)
    tot_ts = sum(r["Timestamp_Match_Count"] for r in monthly_rows)
    tot_s0 = sum(r["Sweep0_Min_Angle_Count"] for r in monthly_rows)

    monthly_rows.append({
        "Month": "TOTAL",
        "Total_RAW": tot_all,
        "Config_A_300km_4sw": tot_a,
        "Config_A_Pct": round(100.0 * tot_a / tot_all, 2),
        "Config_B_120km_8sw": tot_b,
        "Config_B_Pct": round(100.0 * tot_b / tot_all, 2),
        "Other_Configs": tot_other,
        "Errors": total_errors,
        "UTC_Flag_Count": tot_utc,
        "Timestamp_Match_Count": tot_ts,
        "Sweep0_Min_Angle_Count": tot_s0,
    })

    trans_rows, dup_ts = compute_transitions(records, gap_threshold_sec=args.gap_threshold_sec)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly_csv = out_dir / "raw_metadata_audit_monthly.csv"
    trans_csv = out_dir / "raw_metadata_transitions.csv"

    with open(monthly_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(monthly_rows[0].keys()))
        writer.writeheader()
        writer.writerows(monthly_rows)

    with open(trans_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trans_rows)

    print(
        f"Audit completed in {time.time() - t_start:.1f}s | Total={tot_all:,} | "
        f"A(300km/4sw)={tot_a:,} | B(120km/8sw)={tot_b:,} | UTC={tot_utc:,}/{tot_all:,} | "
        f"Sweep0_min={tot_s0:,}/{tot_all:,} | Errors={total_errors} | DupTS={dup_ts}",
        flush=True,
    )
    print(f"Saved monthly summary : {monthly_csv}")
    print(f"Saved transition stats: {trans_csv}")


if __name__ == "__main__":
    main()
