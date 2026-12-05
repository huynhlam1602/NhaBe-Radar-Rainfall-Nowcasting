# -*- coding: utf-8 -*-
"""
Script đánh giá toàn chuỗi (End-to-End) cho Thuật toán Lọc mượt Xác suất theo Thời gian
và đo Tần suất dao động nhãn (Label Flip Rate) trên toàn bộ 52.579 lượt quét 6 tháng.

Quy trình tách bạch 3 phạm vi đánh giá khớp 100% Mục 4.3 của báo cáo:
  1. Tái lập dòng thời gian liên tục (52.579 mẫu từ data/all_6m_labels.csv.gz sắp theo Datetime)
     và chạy suy diễn nhân quả + lọc mượt cửa sổ tối đa 4 khung với cơ chế Fallback khi gap > 15 phút.
  2. Chấm điểm Accuracy, Macro-F1, Ma trận nhầm lẫn và bộ chỉ số Ordinal Error nghiêm ngặt trên
     đúng 5.258 mẫu thuộc Split == 'Test'.
  3. Đo Label Flip Rate (Raw vs Smoothed) dọc theo toàn bộ chuỗi thời gian 52.579 lượt quét.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
import timm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Bổ sung đường dẫn để tái sử dụng transform chuẩn và hàm lọc mượt trong repo
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "02_Training_and_Benchmarks"))
sys.path.insert(0, os.path.join(REPO_ROOT, "03_Temporal_Smoothing_and_XAI"))

from radar_dataset import get_transforms
from temporal_smoothing import apply_temporal_smoothing, compute_flip_rate

CLASS_NAMES_EN = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
C2I = {c: i for i, c in enumerate(CLASS_NAMES_EN)}


class ChronologicalImageDataset(Dataset):
    def __init__(self, stems, img_dir, transform):
        self.stems = list(stems)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        p = os.path.join(self.img_dir, f"{self.stems[idx]}.png")
        img = Image.open(p).convert("RGB")
        return self.transform(img)


def main():
    parser = argparse.ArgumentParser(description="End-to-End Temporal Smoothing & Flip Rate Evaluation (52,579 scans)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Đường dẫn best_convnext_base_2h.pth")
    parser.add_argument("--img_dir", type=str, required=True, help="Thư mục chứa 52.739 ảnh PNG 224x224")
    parser.add_argument("--labels_gz", type=str, default=os.path.join(REPO_ROOT, "data", "all_6m_labels.csv.gz"))
    parser.add_argument("--model_name", type=str, default="convnext_base.fb_in22k_ft_in1k")
    parser.add_argument("--horizon", type=str, default="Label_2H")
    parser.add_argument("--max_gap_min", type=float, default=15.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--out_csv", type=str, default="temporal_smoothing_predictions_test.csv")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {args.checkpoint}")
    if not os.path.isdir(args.img_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh PNG: {args.img_dir}")
    if not os.path.exists(args.labels_gz):
        raise FileNotFoundError(f"Không tìm thấy file nhãn tổng hợp: {args.labels_gz}")

    df = pd.read_csv(args.labels_gz, compression="gzip")
    df["Datetime_dt"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime_dt").reset_index(drop=True)
    print(f"Đã nạp trục thời gian liên tục: {len(df):,} lượt quét.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_transform = get_transforms(img_size=224)
    ds = ChronologicalImageDataset(df["stem"].values, args.img_dir, val_transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = timm.create_model(args.model_name, pretrained=False, in_chans=3, num_classes=5).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict(ckpt)
    model.eval()

    all_raw_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            with autocast(enabled=(device.type == "cuda")):
                logits = model(batch)
                probs = torch.softmax(logits, dim=1)
            all_raw_probs.append(probs.cpu().numpy())
    raw_probs = np.concatenate(all_raw_probs, axis=0)
    raw_preds = np.argmax(raw_probs, axis=1)

    # Lọc mượt nhân quả theo cửa sổ tối đa 4 khung + Fallback khi khoảng nghỉ > max_gap_min
    dts = df["Datetime_dt"].values
    smooth_probs = np.zeros_like(raw_probs)
    window = []
    for i in range(len(df)):
        if i > 0:
            gap_min = float((dts[i] - dts[i - 1]) / np.timedelta64(1, "m"))
            if gap_min > args.max_gap_min:
                window = []
        window.append(raw_probs[i])
        if len(window) > 4:
            window = window[-4:]
        p_sm, _ = apply_temporal_smoothing(window)
        smooth_probs[i] = p_sm
    smooth_preds = np.argmax(smooth_probs, axis=1)

    # Phạm vi 3: Đo Flip Rate dọc chuỗi thời gian 52.579 lượt quét
    flip_raw = compute_flip_rate(raw_preds)
    flip_smooth = compute_flip_rate(smooth_preds)
    flip_reduction = (flip_raw - flip_smooth) / flip_raw * 100.0

    # Phạm vi 2: Đánh giá phân loại nghiêm ngặt trên Split == 'Test' (5.258 mẫu)
    test_mask = (df["Split"] == "Test").to_numpy()
    y_true_test = df.loc[test_mask, args.horizon].map(C2I).to_numpy()
    y_raw_test = raw_preds[test_mask]
    y_sm_test = smooth_preds[test_mask]

    acc_raw = accuracy_score(y_true_test, y_raw_test) * 100.0
    acc_sm = accuracy_score(y_true_test, y_sm_test) * 100.0
    f1_raw = f1_score(y_true_test, y_raw_test, average="macro") * 100.0
    f1_sm = f1_score(y_true_test, y_sm_test, average="macro") * 100.0

    risk_mask = y_true_test >= 3
    r_under_raw = np.sum(risk_mask & (y_raw_test <= 2)) / np.sum(risk_mask) * 100.0
    r_under_sm = np.sum(risk_mask & (y_sm_test <= 2)) / np.sum(risk_mask) * 100.0

    print("=" * 78)
    print(f"KẾT QUẢ ĐÁNH GIÁ TOÀN CHUỖI ({len(df):,} LƯỢT QUÉT) & TEST SET ({int(test_mask.sum()):,} MẪU)")
    print("=" * 78)
    print(f"  Accuracy (Test):      Raw = {acc_raw:.2f}%  |  Smoothed = {acc_sm:.2f}%")
    print(f"  Macro-F1 (Test):      Raw = {f1_raw:.2f}%  |  Smoothed = {f1_sm:.2f}%")
    print(f"  R_under (Test >=3):   Raw = {r_under_raw:.2f}%  |  Smoothed = {r_under_sm:.2f}%")
    print(f"  Flip Rate (52,579):   Raw = {flip_raw:.2f}%  |  Smoothed = {flip_smooth:.2f}%  (Giảm {flip_reduction:.1f}%)")
    print("\nConfusion Matrix (Smoothed, Test Set):")
    print(confusion_matrix(y_true_test, y_sm_test, labels=[0, 1, 2, 3, 4]))

    out_df = df.loc[test_mask, ["stem", "Datetime", args.horizon]].copy()
    out_df["y_true"] = y_true_test
    out_df["y_pred_raw"] = y_raw_test
    out_df["y_pred_smooth"] = y_sm_test
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nĐã lưu dự đoán theo từng ID tập Test tại: {args.out_csv}")


if __name__ == "__main__":
    main()
