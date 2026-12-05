# -*- coding: utf-8 -*-
"""
Huấn luyện và Tinh chỉnh (Fine-tuning) mạng ConvNeXt / ResNet-50 trên dữ liệu Radar Nhà Bè 6 tháng.
Hỗ trợ:
  - Huấn luyện gốc mốc T+2H: 20 epochs, AdamW (lr=1e-4, wd=1e-2), CosineAnnealingLR, FP16, Focal Loss (alpha=None, gamma=2.0, LS=0.05).
  - Tinh chỉnh chuyển giao (Transfer Learning) cho T+1H / T+3H: truyền --resume_ckpt <checkpoint_T+2H.pth> --epochs 5.
"""

import argparse
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import timm
from sklearn.metrics import accuracy_score, f1_score

from radar_dataset import RadarNowcastingDataset, get_transforms
from focal_loss import FocalLossWithSmoothing


def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()

        with autocast(enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            with autocast(enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    val_loss = running_loss / len(loader.dataset)
    val_acc = accuracy_score(all_targets, all_preds)
    val_macro_f1 = f1_score(all_targets, all_preds, average="macro")
    return val_loss, val_acc, val_macro_f1


def main():
    parser = argparse.ArgumentParser(
        description="Train or Fine-tune 6-Month Radar Nowcasting Model (20 epochs base / 5 epochs transfer)"
    )
    parser.add_argument("--train_csv", type=str, default="Train_Set_6M.csv")
    parser.add_argument("--val_csv", type=str, default="Val_Set_6M.csv")
    parser.add_argument("--img_dir", type=str, default="radar_images_224")
    parser.add_argument("--horizon", type=str, default="Label_2H", choices=["Label_1H", "Label_2H", "Label_3H"])
    parser.add_argument("--model_name", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--epochs", type=int, default=20, help="20 cho huấn luyện T+2H; 5 cho fine-tuning T+1H/T+3H")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--drop_path_rate", type=float, default=0.2)
    parser.add_argument("--resume_ckpt", type=str, default="", help="Đường dẫn checkpoint T+2H khi fine-tune T+1H/T+3H")
    parser.add_argument("--save_path", type=str, default="", help="Đường dẫn lưu trọng số tốt nhất (.pth)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Cố định seed tái lập
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not os.path.exists(args.train_csv) or not os.path.exists(args.val_csv):
        raise FileNotFoundError(
            f"Không tìm thấy CSV huấn luyện ({args.train_csv} / {args.val_csv}). "
            "Có thể trích xuất lại danh sách phân chia từ data/all_6m_labels.csv.gz (cột Split)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device} | Model: {args.model_name} | Horizon: {args.horizon} | Epochs: {args.epochs}")

    train_transform, val_transform = get_transforms()
    train_dataset = RadarNowcastingDataset(args.train_csv, args.img_dir, target_horizon=args.horizon, transform=train_transform)
    val_dataset = RadarNowcastingDataset(args.val_csv, args.img_dir, target_horizon=args.horizon, transform=val_transform)

    use_pin = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_pin)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=use_pin)

    # Khởi tạo backbone RGB 3 kênh (bảo toàn thang màu dBZ)
    model_kwargs = {"pretrained": not bool(args.resume_ckpt), "in_chans": 3, "num_classes": 5}
    if "convnext" in args.model_name.lower():
        model_kwargs["drop_path_rate"] = args.drop_path_rate
    model = timm.create_model(args.model_name, **model_kwargs).to(device)

    # Nạp trọng số T+2H nếu chạy fine-tuning chuyển giao sang T+1H hoặc T+3H
    if args.resume_ckpt:
        if not os.path.exists(args.resume_ckpt):
            raise FileNotFoundError(f"Không tìm thấy checkpoint chuyển giao: {args.resume_ckpt}")
        ckpt = torch.load(args.resume_ckpt, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        model.load_state_dict(ckpt)
        print(f"Đã nạp trọng số chuyển giao (Transfer Learning) từ: {args.resume_ckpt}")

    criterion = FocalLossWithSmoothing(alpha=None, gamma=2.0, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    horizon_tag = args.horizon.replace("Label_", "").lower()
    save_path = args.save_path or f"best_{args.model_name.split('.')[0]}_{horizon_tag}.pth"
    best_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] - Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val Macro F1: {val_f1*100:.2f}%"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"  -> Lưu checkpoint tốt nhất ({save_path}): Val Macro-F1 = {best_f1*100:.2f}%")


if __name__ == "__main__":
    main()
