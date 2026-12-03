# -*- coding: utf-8 -*-
"""
Đánh giá Mô hình Dự báo Quán tính (Persistence Baseline) trên Tập Kiểm thử Độc lập (Test_Set_6M.csv).
Lấy trực tiếp trạng thái hiện tại (Label_0H) làm dự đoán cho các khung giờ tương lai (T+1H, T+2H, T+3H).
"""

import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_csv = os.path.join(base_dir, "data", "Test_Set_6M.csv")
    df = pd.read_csv(test_csv)

    print("=" * 65)
    print(f"PERSISTENCE BASELINE EVALUATION (N = {len(df):,} samples)")
    print("=" * 65)
    for horizon in ["Label_1H", "Label_2H", "Label_3H"]:
        acc = accuracy_score(df[horizon], df["Label_0H"]) * 100.0
        macro_f1 = f1_score(df[horizon], df["Label_0H"], average="macro") * 100.0
        weighted_f1 = f1_score(df[horizon], df["Label_0H"], average="weighted") * 100.0
        print(
            f"  Label_0H -> {horizon:8s} | Accuracy: {acc:6.2f}% | "
            f"Macro-F1: {macro_f1:6.2f}% | Weighted-F1: {weighted_f1:6.2f}%"
        )


if __name__ == "__main__":
    main()
