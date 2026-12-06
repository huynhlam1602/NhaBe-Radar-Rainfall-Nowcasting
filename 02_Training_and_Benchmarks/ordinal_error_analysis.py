# -*- coding: utf-8 -*-
"""
Phân tích mức độ nghiêm trọng của lỗi phân loại theo thứ tự cấp mưa (Ordinal Error Analysis)
tại hạn dự báo trọng tâm T+2H trên tập Kiểm thử Độc lập (5.258 mẫu — Test_Set_6M.csv).

Các chỉ số đánh giá:
1. MAE_class: Sai lệch cấp độ trung bình (0..4)
2. Within-1-class Rate (%): Tỷ lệ dự đoán đúng hoặc lệch tối đa 1 cấp
3. Severe Error: Số lượng và tỷ lệ (%) sai lệch từ 2 cấp trở lên
4. R_under (%): Tỷ lệ mẫu thực tế nhóm nguy hiểm (>= Mưa to, 1.162 ca) bị dự đoán xuống <= Mưa vừa

Áp dụng đủ 5 điều kiện khóa kiểm chứng ma trận nhầm lẫn:
  (1) Tổng từng hàng khớp đúng [167, 2249, 1680, 1128, 34]
  (2) Tổng toàn ma trận = 5.258
  (3) Đường chéo chính tái tạo đúng Accuracy đã công bố
  (4) Precision, Recall, F1 từng lớp và Macro-F1 tái tạo khớp bảng kết quả
  (5) R_under tính chính xác trên đúng 1.162 mẫu Heavy + Very Heavy

Tác giả: Nguyễn Huỳnh Lâm (MSSV: 2411841) — ĐHBK ĐHQG-HCM
"""

import os
import numpy as np
import pandas as pd

CLASSES_EN = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
C2I = {c: i for i, c in enumerate(CLASSES_EN)}
EXPECTED_SUPPORT = np.array([167, 2249, 1680, 1128, 34], dtype=int)

# Giá trị Accuracy (%) và Macro-F1 (%) đối chứng đã công bố trong báo cáo thực nghiệm
EXPECTED_METRICS = {
    "Persistence Baseline": (58.81, 43.52),
    "ResNet-50 Baseline": (76.53, 60.57),
    "ConvNeXt-Small": (86.19, 74.87),
    "ConvNeXt-Base (Raw)": (86.82, 78.02),
    "ConvNeXt-Base + Smoothing": (87.54, 76.32),
}

# Đối chứng Precision / Recall / F1 (%) từng lớp (1 chữ số thập phân) khớp Bảng 4.2 trong báo cáo
EXPECTED_PER_CLASS_PRF1 = {
    "ResNet-50 Baseline": [
        (71.7, 42.5, 53.4),  # Clear
        (80.4, 88.0, 84.0),  # Light rain
        (71.2, 65.2, 68.1),  # Moderate rain
        (76.5, 77.5, 77.0),  # Heavy rain
        (33.3, 14.7, 20.4),  # Very heavy rain
    ],
    "ConvNeXt-Small": [
        (66.3, 69.5, 67.8),  # Clear
        (89.7, 90.6, 90.1),  # Light rain
        (82.8, 82.7, 82.7),  # Moderate rain
        (87.9, 86.6, 87.2),  # Heavy rain
        (59.1, 38.2, 46.4),  # Very heavy rain
    ],
    "ConvNeXt-Base (Raw)": [
        (68.4, 72.5, 70.3),  # Clear (exact 70.35% = 242/344 -> 70.3% at 1 decimal)
        (90.6, 90.7, 90.7),  # Light rain
        (82.9, 83.9, 83.4),  # Moderate rain
        (88.2, 86.8, 87.5),  # Heavy rain
        (76.2, 47.1, 58.2),  # Very heavy rain
    ],
}

# Đối chứng Recall (%) từng lớp khớp Bảng 4.7 (sau lọc mượt) trong báo cáo
EXPECTED_SMOOTH_RECALL = [63.5, 92.3, 83.8, 88.9, 35.3]

# Đối chứng số ca đánh giá thấp (R_under_Count) và tỷ lệ R_under (%) trên đúng 1.162 mẫu nguy hiểm (Bảng 4.8)
EXPECTED_R_UNDER = {
    "Persistence Baseline": (498, 42.86),
    "ResNet-50 Baseline": (247, 21.26),
    "ConvNeXt-Small": (143, 12.31),
    "ConvNeXt-Base (Raw)": (144, 12.39),
    "ConvNeXt-Base + Smoothing": (123, 10.59),
}

# Ma trận nhầm lẫn đếm số mẫu nguyên (tập Test N = 5.258) trích từ các ảnh CM chuẩn hóa kèm số đếm
SAVED_TEST_CMS = {
    "ResNet-50 Baseline": np.array([
        [71, 88, 7, 1, 0],
        [28, 1978, 223, 20, 0],
        [0, 362, 1096, 222, 0],
        [0, 32, 212, 874, 10],
        [0, 1, 2, 26, 5],
    ], dtype=int),
    "ConvNeXt-Small": np.array([
        [116, 50, 0, 1, 0],
        [56, 2037, 152, 4, 0],
        [2, 179, 1389, 110, 0],
        [0, 5, 137, 977, 9],
        [1, 0, 0, 20, 13],
    ], dtype=int),
    "ConvNeXt-Base (Raw)": np.array([
        [121, 45, 1, 0, 0],
        [54, 2040, 153, 2, 0],
        [2, 158, 1409, 111, 0],
        [0, 8, 136, 979, 5],
        [0, 0, 0, 18, 16],
    ], dtype=int),
    "ConvNeXt-Base + Smoothing": np.array([
        [106, 60, 1, 0, 0],
        [40, 2075, 130, 4, 0],
        [1, 166, 1407, 106, 0],
        [0, 3, 120, 1003, 2],
        [0, 0, 0, 22, 12],
    ], dtype=int),
}


def persistence_cm_from_csv(test_csv_path: str) -> np.ndarray:
    """Tính trực tiếp ma trận nhầm lẫn Persistence Baseline (Label_0H -> Label_2H) theo từng dòng ID."""
    df = pd.read_csv(test_csv_path)
    y_true = df["Label_2H"].map(C2I).to_numpy()
    y_pred = df["Label_0H"].map(C2I).to_numpy()
    cm = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1
    return cm


def verify_and_compute_metrics(name: str, cm: np.ndarray) -> dict:
    """Thực hiện đủ 5 điều kiện kiểm chứng ma trận và tính bộ 4 chỉ số Ordinal Error."""
    # Điều kiện 1 & 2: Tổng hàng khớp [167, 2249, 1680, 1128, 34] và tổng ma trận = 5.258
    row_sums = cm.sum(axis=1)
    assert np.array_equal(row_sums, EXPECTED_SUPPORT), f"[{name}] Sai support từng hàng: {row_sums}"
    n_total = int(cm.sum())
    assert n_total == 5258, f"[{name}] Sai tổng N: {n_total}"

    # Điều kiện 3 & 4: Tái tạo Accuracy, Precision, Recall, F1 từng lớp và Macro-F1
    acc = float(np.trace(cm) / n_total * 100.0)
    tp = np.diag(cm).astype(float)
    prec = tp / cm.sum(axis=0)
    rec = tp / cm.sum(axis=1)
    f1 = 2.0 * prec * rec / (prec + rec)
    macro_f1 = float(np.mean(f1) * 100.0)

    exp_acc, exp_mf1 = EXPECTED_METRICS[name]
    assert abs(round(acc, 2) - exp_acc) < 1e-9, f"[{name}] Sai lệch Acc: {acc:.4f} vs {exp_acc}"
    assert abs(round(macro_f1, 2) - exp_mf1) < 1e-9, f"[{name}] Sai lệch Macro-F1: {macro_f1:.4f} vs {exp_mf1}"

    # Điều kiện 4 (chi tiết từng lớp): Assert Precision, Recall, F1 khớp bảng kết quả công bố
    if name in EXPECTED_PER_CLASS_PRF1:
        for i, (exp_p, exp_r, exp_f) in enumerate(EXPECTED_PER_CLASS_PRF1[name]):
            got_p = round(float(prec[i] * 100.0), 1)
            got_r = round(float(rec[i] * 100.0), 1)
            got_f = round(float(f1[i] * 100.0), 1)
            assert abs(got_p - exp_p) < 1e-9, f"[{name}][{CLASSES_EN[i]}] Sai Precision: {got_p} vs {exp_p}"
            assert abs(got_r - exp_r) < 1e-9, f"[{name}][{CLASSES_EN[i]}] Sai Recall: {got_r} vs {exp_r}"
            assert abs(got_f - exp_f) < 1e-9, f"[{name}][{CLASSES_EN[i]}] Sai F1: {got_f} vs {exp_f}"
    elif name == "ConvNeXt-Base + Smoothing":
        for i, exp_r in enumerate(EXPECTED_SMOOTH_RECALL):
            got_r = round(float(rec[i] * 100.0), 1)
            assert abs(got_r - exp_r) < 1e-9, f"[{name}][{CLASSES_EN[i]}] Sai Recall sau lọc mượt: {got_r} vs {exp_r}"

    # Tính bộ 4 chỉ số Ordinal Error
    r_idx, c_idx = np.indices((5, 5))
    dist = np.abs(r_idx - c_idx)
    mae_class = float(np.sum(cm * dist) / n_total)
    within_1_count = int(np.sum(cm[dist <= 1]))
    within_1_rate = float(within_1_count / n_total * 100.0)
    severe_count = int(np.sum(cm[dist >= 2]))
    severe_rate = float(severe_count / n_total * 100.0)

    # Điều kiện 5: R_under trên đúng 1.162 mẫu Heavy + Very Heavy và khớp số ca/tỷ lệ công bố
    risk_total = int(cm[3:, :].sum())
    assert risk_total == 1162, f"[{name}] Sai mẫu nhóm nguy hiểm: {risk_total}"
    under_count = int(cm[3:, :3].sum())
    r_under = float(under_count / risk_total * 100.0)
    exp_under_cnt, exp_under_pct = EXPECTED_R_UNDER[name]
    assert under_count == exp_under_cnt, f"[{name}] Sai số ca R_under: {under_count} vs {exp_under_cnt}"
    assert abs(round(r_under, 2) - exp_under_pct) < 1e-9, f"[{name}] Sai tỷ lệ R_under: {r_under:.4f} vs {exp_under_pct}"

    # Phân tích thêm lỗi chi tiết theo hướng Over vs Under (>= 1 cấp)
    under_any = int(cm[c_idx < r_idx].sum())
    over_any = int(cm[c_idx > r_idx].sum())

    return {
        "Model": name,
        "Accuracy_Pct": round(acc, 2),
        "Macro_F1_Pct": round(macro_f1, 2),
        "MAE_class": round(mae_class, 4),
        "Within_1_Rate_Pct": round(within_1_rate, 2),
        "Severe_Error_Count": severe_count,
        "Severe_Error_Rate_Pct": round(severe_rate, 2),
        "R_under_Count": under_count,
        "Risk_Total": risk_total,
        "R_under_Pct": round(r_under, 2),
        "Under_Any_Count": under_any,
        "Over_Any_Count": over_any,
        "F1_VeryHeavy_Pct": round(float(f1[4] * 100.0), 2),
        "Recall_VeryHeavy_Pct": round(float(rec[4] * 100.0), 1),
    }


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_csv = os.path.join(base_dir, "data", "Test_Set_6M.csv")
    out_csv = os.path.join(base_dir, "data", "ordinal_error_summary_2h.csv")

    all_cms = {"Persistence Baseline": persistence_cm_from_csv(test_csv)}
    all_cms.update(SAVED_TEST_CMS)

    rows = []
    for name in [
        "Persistence Baseline",
        "ResNet-50 Baseline",
        "ConvNeXt-Small",
        "ConvNeXt-Base (Raw)",
        "ConvNeXt-Base + Smoothing",
    ]:
        rows.append(verify_and_compute_metrics(name, all_cms[name]))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("=" * 92)
    print("ORDINAL ERROR ANALYSIS AT T+2H (N = 5,258 TEST SAMPLES — ALL 5 LOCK CONDITIONS PASSED)")
    print("=" * 92)
    print(res_df[[
        "Model", "Accuracy_Pct", "Macro_F1_Pct", "MAE_class",
        "Within_1_Rate_Pct", "Severe_Error_Count", "Severe_Error_Rate_Pct",
        "R_under_Count", "R_under_Pct", "Recall_VeryHeavy_Pct"
    ]].to_string(index=False))
    print(f"\nSaved summary CSV: {out_csv}")


if __name__ == "__main__":
    main()
