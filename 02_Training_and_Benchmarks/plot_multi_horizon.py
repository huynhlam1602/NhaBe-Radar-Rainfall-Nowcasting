import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

horizons = ['T+1H\n(1 Giờ)', 'T+2H\n(2 Giờ - Trọng tâm)', 'T+3H\n(3 Giờ)']
x = np.arange(len(horizons))

# --- PANEL 1: OVERALL METRICS ---
acc = [85.87, 86.19, 81.08]
macro_f1 = [73.43, 74.87, 67.34]
weighted_f1 = [85.74, 86.18, 80.88]
alert_rate = [100.0, 97.06, 96.55]

ax1.plot(x, acc, marker='o', linewidth=2.5, markersize=8, color='#1f77b4', label='Accuracy (Độ chính xác)')
ax1.plot(x, macro_f1, marker='s', linewidth=2.5, markersize=8, color='#ff7f0e', label='Macro F1-Score')
ax1.plot(x, weighted_f1, marker='^', linewidth=2.5, markersize=8, color='#2ca02c', label='Weighted F1-Score')
ax1.plot(x, alert_rate, marker='D', linewidth=2.5, markersize=8, color='#d62728', linestyle='--', label='Storm Alert Recall (Bắt trúng dông bão)')

# Annotate points
for i, txt in enumerate(acc):
    ax1.annotate(f"{txt:.2f}%", (x[i], acc[i]+0.8), fontsize=10, ha='center', weight='bold', color='#1f77b4')
for i, txt in enumerate(macro_f1):
    ax1.annotate(f"{txt:.2f}%", (x[i], macro_f1[i]-1.8), fontsize=10, ha='center', weight='bold', color='#ff7f0e')
for i, txt in enumerate(alert_rate):
    ax1.annotate(f"{txt:.1f}%", (x[i], alert_rate[i]+0.8), fontsize=10, ha='center', weight='bold', color='#d62728')

ax1.set_xticks(x)
ax1.set_xticklabels(horizons, fontsize=11, fontweight='bold')
ax1.set_ylabel('Điểm số (%)', fontsize=12, fontweight='bold')
ax1.set_title('(A) Quy Luật Suy Giảm Hiệu Năng Theo Thời Gian Dự Báo (Lead-Time)', fontsize=13, fontweight='bold', pad=12)
ax1.set_ylim(60, 105)
ax1.legend(loc='lower left', frameon=True, framealpha=0.9, facecolor='white', fontsize=10)
ax1.grid(True, linestyle='--', alpha=0.6)

# --- PANEL 2: CLASS-WISE F1 SCORES ---
classes = ['Không mưa', 'Mưa nhỏ', 'Mưa vừa', 'Mưa to', 'Mưa rất to']
f1_1h = [74.03, 90.51, 81.08, 86.25, 35.29]
f1_2h = [67.84, 90.49, 81.79, 87.89, 46.43]
f1_3h = [62.99, 87.26, 74.95, 81.06, 30.43]

width = 0.25
x_cls = np.arange(len(classes))

rects1 = ax2.bar(x_cls - width, f1_1h, width, label='T+1H', color='#3498db', alpha=0.9, edgecolor='black', linewidth=0.5)
rects2 = ax2.bar(x_cls, f1_2h, width, label='T+2H (Gốc)', color='#2ecc71', alpha=0.9, edgecolor='black', linewidth=0.5)
rects3 = ax2.bar(x_cls + width, f1_3h, width, label='T+3H', color='#e74c3c', alpha=0.9, edgecolor='black', linewidth=0.5)

# Value labels on bars
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        ax2.annotate(f"{h:.1f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, rotation=45)

ax2.set_xticks(x_cls)
ax2.set_xticklabels(classes, fontsize=11, fontweight='bold')
ax2.set_ylabel('F1-Score (%)', fontsize=12, fontweight='bold')
ax2.set_title('(B) So Sánh F1-Score Từng Cấp Độ Mưa Qua Các Mốc Dự Báo', fontsize=13, fontweight='bold', pad=12)
ax2.set_ylim(0, 105)
ax2.legend(loc='upper right', frameon=True, framealpha=0.9, facecolor='white', fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.6, axis='y')

plt.suptitle('ĐÁNH GIÁ NĂNG LỰC DỰ BÁO ĐA HẠN (MULTI-HORIZON RAINFALL NOWCASTING)\nMạng ConvNeXt-Small trên Tập Kiểm Thử Độc Lập 6 Tháng (5,258 mẫu)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

save_path = 'Ho_So_Ket_Qua_Phase_1/images/multi_horizon_degradation_curve.png'
plt.savefig(save_path, bbox_inches='tight', dpi=300)
print(f"Chart saved successfully to {save_path}!")
