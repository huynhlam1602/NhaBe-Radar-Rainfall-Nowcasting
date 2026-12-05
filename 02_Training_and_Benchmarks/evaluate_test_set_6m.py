# -*- coding: utf-8 -*-
"""
Đánh giá mô hình 6 tháng (RGB 3 kênh) trên Tập Kiểm thử Độc lập (Test_Set_6M.csv — 5.258 mẫu).
Xuất Classification Report, Ma trận nhầm lẫn chuẩn hóa kèm số đếm nguyên và bộ 4 chỉ số Ordinal Error.
"""

import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
import timm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from radar_dataset import RadarNowcastingDataset, get_transforms

CLASS_NAMES_EN = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
CLASS_NAMES_VI = ["Không mưa", "Mưa nhỏ", "Mưa vừa", "Mưa to", "Mưa rất to"]


def compute_ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    diff = np.abs(y_true - y_pred)
    mae_class = float(np.mean(diff))
    within_1 = float(np.mean(diff <= 1) * 100.0)
    severe_count = int(np.sum(diff >= 2))
    severe_rate = float(severe_count / len(y_true) * 100.0)

    risk_mask = y_true >= 3
    risk_total = int(np.sum(risk_mask))
    under_count = int(np.sum(risk_mask & (y_pred <= 2)))
    r_under = float(under_count / risk_total * 100.0) if risk_total > 0 else 0.0
    return {
        "MAE_class": mae_class,
        "Within_1_Pct": within_1,
        "Severe_Count": severe_count,
        "Severe_Pct": severe_rate,
        "R_under_Count": under_count,
        "Risk_Total": risk_total,
        "R_under_Pct": r_under,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate 6-Month RGB Radar Model on Test_Set_6M.csv (5,258 samples)")
    parser.add_argument("--model_name", type=str, default="convnext_base.fb_in22k_ft_in1k")
    parser.add_argument("--checkpoint", type=str, required=True, help="Đường dẫn file trọng số .pth đã huấn luyện")
    parser.add_argument("--test_csv", type=str, default=os.path.join("data", "Test_Set_6M.csv"))
    parser.add_argument("--img_dir", type=str, default="radar_images_224")
    parser.add_argument("--horizon", type=str, default="Label_2H", choices=["Label_1H", "Label_2H", "Label_3H"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out_dir", type=str, default="eval_outputs")
    args = parser.parse_args()

    # Kiểm tra nghiêm ngặt sự tồn tại của checkpoint và tập Test (không chạy trọng số ngẫu nhiên)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Không tìm thấy file trọng số checkpoint: {args.checkpoint}")
    if not os.path.exists(args.test_csv):
        raise FileNotFoundError(f"Không tìm thấy tệp kiểm thử: {args.test_csv}")
    if not os.path.isdir(args.img_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh PNG 224x224: {args.img_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device} | Model: {args.model_name} | Horizon: {args.horizon}")

    _, val_transform = get_transforms(img_size=224)
    test_dataset = RadarNowcastingDataset(args.test_csv, args.img_dir, target_horizon=args.horizon, transform=val_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = timm.create_model(args.model_name, pretrained=False, in_chans=3, num_classes=5).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict(ckpt)
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            with autocast(enabled=(device.type == "cuda")):
                outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    y_true = np.asarray(all_targets, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)

    print("=" * 72)
    print(f"BÁO CÁO ĐÁNH GIÁ TẬP KIỂM THỬ 6 THÁNG ({args.horizon} | N = {len(y_true):,} mẫu)")
    print("=" * 72)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES_EN, digits=4))

    ord_m = compute_ordinal_metrics(y_true, y_pred)
    print(
        f"Ordinal Error -> MAE_class: {ord_m['MAE_class']:.4f} | "
        f"Within-1: {ord_m['Within_1_Pct']:.2f}% | "
        f"Severe (>=2): {ord_m['Severe_Count']} ({ord_m['Severe_Pct']:.2f}%) | "
        f"R_under: {ord_m['R_under_Count']}/{ord_m['Risk_Total']} ({ord_m['R_under_Pct']:.2f}%)"
    )

    cm_raw = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    cm_norm = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(cm_raw, dtype=object)
    for r in range(5):
        for c in range(5):
            annot[r, c] = f"{cm_norm[r, c]*100:.1f}%\n({cm_raw[r, c]})"

    plt.figure(figsize=(8.5, 6.8), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=CLASS_NAMES_VI,
        yticklabels=CLASS_NAMES_VI,
    )
    plt.title(f"Ma Trận Nhầm Lẫn — {args.model_name.split('.')[0]} ({args.horizon})", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Dự Đoán Của AI", fontsize=11, fontweight="bold")
    plt.ylabel("Thực Tế", fontsize=11, fontweight="bold")
    plt.tight_layout()
    cm_out = os.path.join(args.out_dir, f"cm_{args.model_name.split('.')[0]}_{args.horizon.lower()}.png")
    plt.savefig(cm_out, dpi=300)
    plt.close()
    print(f"Đã lưu ma trận nhầm lẫn tại: {cm_out}")


if __name__ == "__main__":
    main()
