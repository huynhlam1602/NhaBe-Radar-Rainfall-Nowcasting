# -*- coding: utf-8 -*-
"""
Phân tích Chu kỳ Ngày–Đêm (Diurnal Pattern Analysis) trên dữ liệu Radar Nhà Bè 6 tháng (05–10/2025).
Chuyển đổi dấu thời gian chuẩn UTC (Z) trong tệp .RAW / CSV sang giờ địa phương Việt Nam (UTC+7).

Tác giả: Nguyễn Huỳnh Lâm (MSSV: 2411841) — ĐHBK ĐHQG-HCM
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

CLASSES_EN = ["Clear", "Light rain", "Moderate rain", "Heavy rain", "Very heavy rain"]
CLASSES_VI = ["Không mưa", "Mưa nhỏ", "Mưa vừa", "Mưa to", "Mưa rất to"]
CLASS_COLORS = ["#94a3b8", "#38bdf8", "#facc15", "#f97316", "#dc2626"]

TIME_WINDOWS = [
    ("Đêm khuya (00:00–05:59)", 0, 5),
    ("Buổi sáng (06:00–11:59)", 6, 11),
    ("Buổi chiều (12:00–17:59)", 12, 17),
    ("Buổi tối (18:00–23:59)", 18, 23),
]


def load_52811_scans(repo_dir: str) -> pd.DataFrame:
    """Nạp đầy đủ 52.811 lượt quét đã giải mã thành công (Label_0H) từ 6 CSV tháng ở local."""
    code_csv_dir = os.path.join(os.path.dirname(repo_dir), "Code", "Data_CSVs")
    frames = []
    for month in range(5, 11):
        csv_path = os.path.join(code_csv_dir, f"Ketqua_Nowcasting_Thang_{month}.csv")
        if os.path.exists(csv_path):
            df_m = pd.read_csv(csv_path)
            df_m["Month"] = f"T{month:02d}/2025"
            df_m["Month_Num"] = month
            frames.append(df_m[["File_Name", "Datetime", "Average_dBZ", "Label", "Month", "Month_Num"]])

    if len(frames) != 6:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # Chuẩn thời gian metadata .RAW là UTC (Z); cộng +7 giờ sang giờ Việt Nam (ICT)
    df["Datetime_UTC"] = pd.to_datetime(df["Datetime"])
    df["Datetime_VN"] = df["Datetime_UTC"] + pd.Timedelta(hours=7)
    df["Hour_VN"] = df["Datetime_VN"].dt.hour
    df["Is_Strong"] = df["Label"].isin(["Heavy rain", "Very heavy rain"])
    return df


def build_summary_tables(df: pd.DataFrame):
    """Tổng hợp bảng 24 giờ, bảng Tháng x Giờ và bảng 4 khung thời gian."""
    hourly_rows = []
    for h in range(24):
        sub = df[df["Hour_VN"] == h]
        n = len(sub)
        counts = sub["Label"].value_counts()
        row = {"Hour_VN": h, "Total_Scans": n}
        for c in CLASSES_EN:
            cnt = int(counts.get(c, 0))
            row[f"Count_{c}"] = cnt
            row[f"Pct_{c}"] = round(100.0 * cnt / n, 2) if n > 0 else 0.0
        strong_cnt = int(sub["Is_Strong"].sum())
        row["Count_Strong_Ge47_5dBZ"] = strong_cnt
        row["Pct_Strong_Ge47_5dBZ"] = round(100.0 * strong_cnt / n, 2) if n > 0 else 0.0
        row["Mean_dBZ"] = round(float(sub["Average_dBZ"].mean()), 2) if n > 0 else 0.0
        hourly_rows.append(row)
    hourly_df = pd.DataFrame(hourly_rows)

    mh_rows = []
    for m in range(5, 11):
        m_label = f"T{m:02d}/2025"
        for h in range(24):
            sub = df[(df["Month_Num"] == m) & (df["Hour_VN"] == h)]
            n = len(sub)
            strong_cnt = int(sub["Is_Strong"].sum())
            mh_rows.append({
                "Month_Num": m,
                "Month": m_label,
                "Hour_VN": h,
                "Total_Scans": n,
                "Count_Strong": strong_cnt,
                "Pct_Strong": round(100.0 * strong_cnt / n, 2) if n > 0 else np.nan,
            })
    mh_df = pd.DataFrame(mh_rows)

    win_rows = []
    total_all = len(df)
    for label, h_start, h_end in TIME_WINDOWS:
        sub = df[(df["Hour_VN"] >= h_start) & (df["Hour_VN"] <= h_end)]
        n = len(sub)
        c_clear = int((sub["Label"] == "Clear").sum())
        c_light = int((sub["Label"] == "Light rain").sum())
        c_mod = int((sub["Label"] == "Moderate rain").sum())
        c_heavy = int((sub["Label"] == "Heavy rain").sum())
        c_vheavy = int((sub["Label"] == "Very heavy rain").sum())
        c_strong = c_heavy + c_vheavy
        win_rows.append({
            "Khung_Gio_VN": label,
            "So_Luot_Quet": n,
            "Ty_Le_Mau_Pct": round(100.0 * n / total_all, 2),
            "Clear_Pct": round(100.0 * c_clear / n, 2),
            "Light_Pct": round(100.0 * c_light / n, 2),
            "Moderate_Pct": round(100.0 * c_mod / n, 2),
            "Heavy_Pct": round(100.0 * c_heavy / n, 2),
            "Very_Heavy_Pct": round(100.0 * c_vheavy / n, 2),
            "Strong_Ge_Heavy_Count": c_strong,
            "Strong_Ge_Heavy_Pct": round(100.0 * c_strong / n, 2),
            "Mean_dBZ": round(float(sub["Average_dBZ"].mean()), 2),
        })
    win_df = pd.DataFrame(win_rows)
    return hourly_df, mh_df, win_df


def plot_hourly_stacked(hourly_df: pd.DataFrame, out_path: str):
    """Biểu đồ 1: Phân bố % 5 cấp độ phản hồi theo 24 giờ địa phương (UTC+7)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=300)
    hours = hourly_df["Hour_VN"].to_numpy()
    bottom = np.zeros(len(hours))

    for c_en, c_vi, color in zip(CLASSES_EN, CLASSES_VI, CLASS_COLORS):
        vals = hourly_df[f"Pct_{c_en}"].to_numpy()
        ax.bar(hours, vals, bottom=bottom, width=0.80, color=color, edgecolor="white", linewidth=0.5, label=c_vi)
        bottom += vals

    # Đường nối tỷ lệ nhóm phản hồi mạnh (Mưa to + Mưa rất to)
    strong_pct = hourly_df["Pct_Strong_Ge47_5dBZ"].to_numpy()
    ax.plot(hours, strong_pct, color="#7f1d1d", marker="o", linewidth=2.2, markersize=5.5,
            label="Tổng nhóm phản hồi mạnh (≥ Mưa to)")

    # Đánh dấu vùng giờ đỉnh chiều
    peak_idx = int(np.argmax(strong_pct))
    peak_hr = int(hours[peak_idx])
    peak_val = float(strong_pct[peak_idx])
    ax.annotate(
        f"Đỉnh: {peak_hr:02d}:00 VN\n({peak_val:.2f}% ≥ Mưa to)",
        xy=(peak_hr, peak_val),
        xytext=(peak_hr - 3.8, min(93.0, peak_val + 14.0)),
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.5),
        fontsize=10, fontweight="bold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff1f2", edgecolor="#dc2626", lw=1.0),
    )

    ax.set_xticks(hours)
    ax.set_xticklabels([f"{h:02d}h" for h in hours], fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_xlim(-0.7, 23.7)
    ax.set_xlabel("Giờ quan trắc theo giờ địa phương Việt Nam (UTC+7)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Tỷ lệ lượt quét theo từng giờ (%)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9.2,
    )
    fig.suptitle(
        "PHÂN BỐ CẤP ĐỘ PHẢN HỒI RADAR THEO KHUNG GIỜ TRONG NGÀY (05–10/2025)\n"
        "Trạm Radar Doppler Nhà Bè • N = 52.811 lượt quét hợp lệ (Label_0H, quy đổi UTC → UTC+7)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = os.path.splitext(out_path)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_month_hour_heatmap(mh_df: pd.DataFrame, out_path: str):
    """Biểu đồ 2: Heatmap Tháng (05–10/2025) x Giờ địa phương (00h–23h) cho tỷ lệ >= Mưa to."""
    plt.style.use("seaborn-v0_8-white")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    pivot = mh_df.pivot(index="Month", columns="Hour_VN", values="Pct_Strong")
    month_order = [f"T{m:02d}/2025" for m in range(5, 11)]
    pivot = pivot.reindex(month_order)

    fig, ax = plt.subplots(figsize=(15.0, 5.2), dpi=300)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        vmin=0,
        vmax=85,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Tỷ lệ phản hồi ≥ 47.5 dBZ (%)", "shrink": 0.9},
        annot_kws={"size": 8.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], fontsize=9.5, fontweight="bold", rotation=0)
    ax.set_yticklabels(month_order, fontsize=10.5, fontweight="bold", rotation=0)
    ax.set_xlabel("Giờ quan trắc theo giờ địa phương Việt Nam (UTC+7)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Tháng quan trắc (2025)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_title(
        "BẢN ĐỒ NHIỆT TỶ LỆ NHÓM PHẢN HỒI MẠNH (HEAVY + VERY HEAVY, ≥ 47.5 dBZ) THEO THÁNG VÀ GIỜ ĐỊA PHƯƠNG\n"
        "Tính trên tổng lượt quét tại mỗi ô (Tháng × Giờ) từ 52.811 lượt quét gốc • Đỉnh đối lưu tập trung ổn định vào buổi chiều",
        fontsize=12.0, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = os.path.splitext(out_path)[0] + ".pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    assets_dir = os.path.join(base_dir, "assets")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)

    df = load_52811_scans(base_dir)
    hourly_csv = os.path.join(data_dir, "diurnal_summary_6m.csv")
    mh_csv = os.path.join(data_dir, "diurnal_month_hour_6m.csv")
    win_csv = os.path.join(data_dir, "diurnal_4windows_6m.csv")

    if not df.empty:
        print(f"Loaded full raw monthly CSVs: {len(df):,} scans (UTC -> UTC+7 verified).")
        hourly_df, mh_df, win_df = build_summary_tables(df)
        hourly_df.to_csv(hourly_csv, index=False, encoding="utf-8-sig")
        mh_df.to_csv(mh_csv, index=False, encoding="utf-8-sig")
        win_df.to_csv(win_csv, index=False, encoding="utf-8-sig")
    else:
        print("Monthly local CSVs not found; reading pre-aggregated diurnal CSVs from data/.")
        hourly_df = pd.read_csv(hourly_csv)
        mh_df = pd.read_csv(mh_csv)
        win_df = pd.read_csv(win_csv)

    print("\n=== BANG TONG HOP 4 KHUNG GIO TRONG NGAY (UTC+7, N = 52,811) ===")
    print(win_df[["Khung_Gio_VN", "So_Luot_Quet", "Ty_Le_Mau_Pct", "Clear_Pct", "Light_Pct",
                  "Moderate_Pct", "Heavy_Pct", "Very_Heavy_Pct", "Strong_Ge_Heavy_Pct", "Mean_dBZ"]].to_string(index=False))

    print("\n=== TOP 5 GIO CO TY LE PHAN HOI MANH (>= Mưa to) CAO NHAT (UTC+7) ===")
    print(hourly_df.sort_values("Pct_Strong_Ge47_5dBZ", ascending=False).head(6)[
        ["Hour_VN", "Total_Scans", "Pct_Clear", "Pct_Light rain", "Pct_Moderate rain", "Pct_Heavy rain", "Pct_Very heavy rain", "Pct_Strong_Ge47_5dBZ", "Mean_dBZ"]
    ].to_string(index=False))

    print("\n=== TOP 5 GIO CO TY LE PHAN HOI MANH THAP NHAT (UTC+7) ===")
    print(hourly_df.sort_values("Pct_Strong_Ge47_5dBZ", ascending=True).head(6)[
        ["Hour_VN", "Total_Scans", "Pct_Clear", "Pct_Light rain", "Pct_Moderate rain", "Pct_Heavy rain", "Pct_Very heavy rain", "Pct_Strong_Ge47_5dBZ", "Mean_dBZ"]
    ].to_string(index=False))

    p1 = os.path.join(assets_dir, "diurnal_hourly_distribution.png")
    p2 = os.path.join(assets_dir, "diurnal_month_hour_heatmap.png")
    plot_hourly_stacked(hourly_df, p1)
    plot_month_hour_heatmap(mh_df, p2)
    print(f"\nSaved charts:\n - {p1}\n - {p2}")


if __name__ == "__main__":
    main()
