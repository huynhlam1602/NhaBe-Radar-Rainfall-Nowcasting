# -*- coding: utf-8 -*-
"""
Script: Merge_6Months_Dataset.py
Mục đích:
  Hợp nhất dữ liệu 6 tháng liên tục (Tháng 05 -> Tháng 10 năm 2025) thành trục thời gian duy nhất.
  Thực hiện Time-Shifting chuẩn xác (pd.merge_asof, dung sai <= 5 phút) cho cả:
  - Nhãn phân loại 5 cấp độ: Label_0H, Label_1H, Label_2H, Label_3H
  - Giá trị hồi quy phản hồi liên tục: dBZ_0H, dBZ_1H, dBZ_2H, dBZ_3H (Phục vụ mô hình Multi-Task)
  Phân chia Stratified Split 80% Train / 10% Val / 10% Test với Seed cố định (random_state=42).
"""

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_DIR = r"d:\Rainfall Nowcasting Data\Đồ án cơ sở_AnGra\Code\Data_CSVs"

MONTH_FILES = {
    'T05': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_5.csv'),
    'T06': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_6.csv'),
    'T07': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_7.csv'),
    'T08': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_8.csv'),
    'T09': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_9.csv'),
    'T10': os.path.join(CSV_DIR, 'Ketqua_Nowcasting_Thang_10.csv'),
}


def create_horizon_targets(df, hours_offset):
    """
    Khớp dữ liệu tương lai tại mốc (T + hours_offset) sử dụng tìm kiếm nhị phân
    gần nhất trên trục thời gian với dung sai tối đa 5 phút.
    """
    if hours_offset == 0:
        return df['Label'], df['Average_dBZ']

    target_df = df[['Datetime', 'Label', 'Average_dBZ']].copy()
    target_df['Lookup_Time'] = target_df['Datetime'] - pd.Timedelta(hours=hours_offset)
    target_df = target_df.sort_values('Lookup_Time')

    merged = pd.merge_asof(
        df[['Datetime']],
        target_df[['Lookup_Time', 'Label', 'Average_dBZ']],
        left_on='Datetime',
        right_on='Lookup_Time',
        direction='nearest',
        tolerance=pd.Timedelta('5min')
    )
    return merged['Label'], merged['Average_dBZ']


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    print("=" * 72)
    print("HỢP NHẤT DỮ LIỆU 6 THÁNG MÙA MƯA (T05 -> T10/2025) & TIME-SHIFTING")
    print("=" * 72)

    df_list = []
    for month_tag, path in MONTH_FILES.items():
        if os.path.exists(path):
            df_temp = pd.read_csv(path)
            if 'Datetime' not in df_temp.columns:
                df_temp['Datetime'] = pd.to_datetime(
                    df_temp['File_Name'].str.extract(r'NHB(\d{12})')[0],
                    format='%y%m%d%H%M%S'
                )
            else:
                df_temp['Datetime'] = pd.to_datetime(df_temp['Datetime'])
            df_temp = df_temp[['File_Name', 'Datetime', 'Average_dBZ', 'Label']]
            print(f"  + {month_tag}: {len(df_temp):,} mẫu")
            df_list.append(df_temp)
        else:
            print(f"  ! [THIẾU] Chưa có file: {path}")

    if len(df_list) < 6:
        print("\n[CẢNH BÁO] Chưa đủ 6 file tháng! Vui lòng hoàn tất gán nhãn trước khi chạy merge.")

    df_full = pd.concat(df_list, ignore_index=True)
    df_full = df_full.drop_duplicates(subset=['File_Name']).drop_duplicates(subset=['Datetime'])
    df_full = df_full.sort_values('Datetime').reset_index(drop=True)
    print(f"\n-> Tổng số bản ghi hợp lệ sau gộp & loại trùng: {len(df_full):,} mẫu")

    # Gán nhãn đa mốc (0H, 1H, 2H, 3H) cả Phân loại (Label) lẫn Hồi quy (dBZ)
    for h in [0, 1, 2, 3]:
        lbl_col, dbz_col = create_horizon_targets(df_full, h)
        df_full[f'Label_{h}H'] = lbl_col
        df_full[f'dBZ_{h}H'] = dbz_col

    # Loại bỏ các dòng thiếu dữ liệu tương lai ở cuối chuỗi hoặc lúc bảo trì đài
    df_clean = df_full.dropna(subset=['Label_1H', 'Label_2H', 'Label_3H']).reset_index(drop=True)
    print(f"-> Số mẫu hoàn chỉnh có đủ nhãn 0H, 1H, 2H, 3H: {len(df_clean):,} mẫu")

    # Thống kê phân bố nhãn mục tiêu 2H
    print("\n--- PHÂN BỐ 5 CẤP ĐỘ MƯA (NHÃN MỤC TIÊU T+2H) ---")
    counts = df_clean['Label_2H'].value_counts()
    props = df_clean['Label_2H'].value_counts(normalize=True) * 100
    for cls_name in ['Clear', 'Light rain', 'Moderate rain', 'Heavy rain', 'Very heavy rain']:
        cnt = counts.get(cls_name, 0)
        pct = props.get(cls_name, 0.0)
        print(f"  - {cls_name:16s}: {cnt:6,} mẫu ({pct:5.2f}%)")

    # Chia Stratified Split 80 / 10 / 10 với Seed cố định = 42
    train_df, temp_df = train_test_split(
        df_clean, test_size=0.2, random_state=42, stratify=df_clean['Label_2H']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df['Label_2H']
    )

    train_out = os.path.join(CSV_DIR, 'Train_Set_6M.csv')
    val_out = os.path.join(CSV_DIR, 'Val_Set_6M.csv')
    test_out = os.path.join(CSV_DIR, 'Test_Set_6M.csv')

    train_df.to_csv(train_out, index=False, encoding='utf-8')
    val_df.to_csv(val_out, index=False, encoding='utf-8')
    test_df.to_csv(test_out, index=False, encoding='utf-8')

    print("\n--- KẾT QUẢ CHIA TẬP (SEED = 42) ---")
    print(f"  - Train_Set_6M.csv : {len(train_df):,} mẫu ({len(train_df)/len(df_clean)*100:.1f}%)")
    print(f"  - Val_Set_6M.csv   : {len(val_df):,} mẫu ({len(val_df)/len(df_clean)*100:.1f}%)")
    print(f"  - Test_Set_6M.csv  : {len(test_df):,} mẫu ({len(test_df)/len(df_clean)*100:.1f}%)")
    print("\nHoàn tất xuất dữ liệu 6 tháng thành công!")


if __name__ == "__main__":
    main()
