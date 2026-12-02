# -*- coding: utf-8 -*-
"""
Radar Dataset & Transform Pipeline
Chuẩn hóa theo Le Hong Trang et al. (2025)
"""

import os
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image, ImageFilter
import pandas as pd
import numpy as np

# 1. Custom Transform: Median Blur lọc nhiễu hạt địa hình (giữ lại để tương thích ngược)
class MedianBlur5x5(object):
    def __call__(self, img):
        return img.filter(ImageFilter.MedianFilter(size=5))

# Giá trị Mean & Std chuẩn của 3 kênh RGB đo thực tế trên bộ ảnh Radar Nhà Bè 6 tháng (nền trắng)
RADAR_RGB_MEAN = [0.9613, 0.9801, 0.9149]
RADAR_RGB_STD = [0.1209, 0.0673, 0.2247]

# 2. Bộ Transforms bảo toàn vật lý radar cho Train và Validation/Testing
def get_transforms(img_size=224):
    resize_op = [T.Resize((img_size, img_size))] if img_size != 224 else []
    train_transform = T.Compose(resize_op + [
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15, fill=(255, 255, 255)),
        T.RandomAffine(degrees=0, translate=(0.04, 0.04), fill=(255, 255, 255)),
        T.ToTensor(),
        T.Normalize(mean=RADAR_RGB_MEAN, std=RADAR_RGB_STD)
    ])
    
    val_transform = T.Compose(resize_op + [
        T.ToTensor(),
        T.Normalize(mean=RADAR_RGB_MEAN, std=RADAR_RGB_STD)
    ])
    return train_transform, val_transform

# 3. PyTorch Dataset
class RadarNowcastingDataset(Dataset):
    def __init__(self, csv_file, image_dir, target_horizon='Label_2H', transform=None):
        self.df = pd.read_csv(csv_file)
        self.data = self.df  # Alias để tương thích
        self.image_dir = image_dir
        self.target_horizon = target_horizon
        self.transform = transform
        
        self.label_to_idx = {
            "Clear": 0,
            "Light rain": 1,
            "Moderate rain": 2,
            "Heavy rain": 3,
            "Very heavy rain": 4
        }
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_name = row['File_Name']
        
        # Đọc ảnh PNG 224x224 hệ 3 kênh RGB (giữ nguyên thang màu dBZ của Py-ART)
        img_name = os.path.splitext(file_name)[0] + '.png'
        img_path = os.path.join(self.image_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback nền trắng nếu thiếu file (khớp với nền mặc định của đồ thị radar)
            image = Image.new('RGB', (224, 224), color=(255, 255, 255))
            
        if self.transform:
            image = self.transform(image)
        else:
            image = T.ToTensor()(image)
            
        val = row[self.target_horizon]
        if isinstance(val, str):
            label_idx = self.label_to_idx.get(val, 0)
        else:
            label_idx = int(val)
        return image, torch.tensor(label_idx, dtype=torch.long)
