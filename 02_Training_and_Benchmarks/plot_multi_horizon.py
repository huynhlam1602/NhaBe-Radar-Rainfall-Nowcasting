# -*- coding: utf-8 -*-
"""
Vẽ biểu đồ Đánh giá Năng lực Dự báo Đa hạn (Multi-Horizon Rainfall Nowcasting)
cho mô hình ConvNeXt-Small trên Tập Kiểm thử Độc lập 6 Tháng (5.258 mẫu — Test_Set_6M.csv).

Toàn bộ số liệu đã đối chiếu khớp 100% với ma trận nhầm lẫn các mốc T+1H, T+2H, T+3H
và Bảng 4.2 / Bảng 4.4 trong báo cáo cuối cùng.
"""

import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assets_dir = os.path.join(base_dir, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    horizons = ["T+1H\n(Sau 1 giờ)", "T+2H\n(Sau 2 giờ — Trọng tâm)", "T+3H\n(Sau 3 giờ)"]
    x = np.arange(len(horizons))

    # --- PANEL 1: OVERALL METRICS (VERIFIED FROM TEST CONFUSION MATRICES) ---
    acc = [85.87, 86.19, 81.08]
    macro_f1 = [73.43, 74.87, 67.34]
    weighted_f1 = [85.74, 86.15, 80.88]
    vh_cov = [100.00, 97.06, 96.55]  # 36/36, 33/34, 28/29
    vh_labels = ["100.0% (36/36)", "97.1% (33/34)", "96.6% (28/29)"]

    ax1.plot(x, acc, marker="o", linewidth=2.5, markersize=8, color="#1f77b4", label="Accuracy (Độ chính xác)")
    ax1.plot(x, weighted_f1, marker="^", linewidth=2.0, markersize=7, linestyle="-.", color="#2ca02c", label="Weighted F1-Score")
    ax1.plot(x, macro_f1, marker="s", linewidth=2.5, markersize=8, color="#ff7f0e", label="Macro F1-Score")
    ax1.plot(
        x, vh_cov, marker="D", linewidth=2.3, markersize=7.5, color="#d62728", linestyle="--",
        label="Tỷ lệ ca Very Heavy dự báo ≥ Heavy",
    )

    for i, val in enumerate(acc):
        ax1.annotate(f"{val:.2f}%", (x[i], val + 1.1), fontsize=9.5, ha="center", weight="bold", color="#1f77b4")
    for i, val in enumerate(macro_f1):
        ax1.annotate(f"{val:.2f}%", (x[i], val - 2.4), fontsize=9.5, ha="center", weight="bold", color="#ff7f0e")
    for i, txt in enumerate(vh_labels):
        y_off = 1.2 if i != 0 else 1.2
        ax1.annotate(txt, (x[i], vh_cov[i] + y_off), fontsize=9.0, ha="center", weight="bold", color="#d62728")

    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Điểm số (%)", fontsize=11.5, fontweight="bold")
    ax1.set_title("(A) Biến Thiên Hiệu Năng Theo Thời Gian Dẫn (Lead-Time)", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_ylim(58, 107)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, facecolor="white", fontsize=9.2)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # --- PANEL 2: CLASS-WISE F1 SCORES (EXACT MATCH WITH TABLE 4.4 & CM) ---
    classes = ["Không mưa", "Mưa nhỏ", "Mưa vừa", "Mưa to", "Mưa rất to"]
    f1_1h = [74.03, 90.51, 81.08, 86.25, 35.29]
    f1_2h = [67.84, 90.13, 82.73, 87.23, 46.43]
    f1_3h = [62.99, 87.26, 74.95, 81.06, 30.43]

    width = 0.25
    x_cls = np.arange(len(classes))

    rects1 = ax2.bar(x_cls - width, f1_1h, width, label="T+1H (5 ep FT)", color="#3498db", alpha=0.92, edgecolor="black", linewidth=0.5)
    rects2 = ax2.bar(x_cls, f1_2h, width, label="T+2H (20 ep)", color="#2ecc71", alpha=0.92, edgecolor="black", linewidth=0.5)
    rects3 = ax2.bar(x_cls + width, f1_3h, width, label="T+3H (5 ep FT)", color="#e74c3c", alpha=0.92, edgecolor="black", linewidth=0.5)

    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                rotation=45,
            )

    ax2.set_xticks(x_cls)
    ax2.set_xticklabels(classes, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("F1-Score (%)", fontsize=11.5, fontweight="bold")
    ax2.set_title("(B) So Sánh F1-Score Từng Cấp Độ Mưa Qua Các Mốc Dự Báo", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, facecolor="white", fontsize=9.5)
    ax2.grid(True, linestyle="--", alpha=0.6, axis="y")

    fig.suptitle(
        "ĐÁNH GIÁ NĂNG LỰC DỰ BÁO ĐA HẠN (MULTI-HORIZON RAINFALL NOWCASTING)\n"
        "Mạng ConvNeXt-Small trên Tập Kiểm Thử Độc Lập 6 Tháng (N = 5.258 mẫu)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    png_path = os.path.join(assets_dir, "multi_horizon_degradation_curve.png")
    pdf_path = os.path.join(assets_dir, "multi_horizon_degradation_curve.pdf")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved verified Multi-Horizon charts:\n - {png_path}\n - {pdf_path}")


if __name__ == "__main__":
    main()
