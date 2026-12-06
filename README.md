# Phân Loại Trạng Thái Mưa và Cảnh Báo Hạn Cực Ngắn Từ Dữ Liệu Radar Thời Tiết Nhà Bè

**Đồ án Cơ sở ngành Khoa học Dữ liệu (Chủ đề 12)**  
**Sinh viên thực hiện:** Nguyễn Huỳnh Lâm — MSSV: `2411841`  
**Đơn vị:** Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa — ĐHQG-HCM  
**GVHD:**
* GS. Phan Thành An (Trường Đại học Bách Khoa — ĐHQG-HCM)
* ThS. Nguyễn Văn Gia Thịnh (Trường Đại học Bách Khoa — ĐHQG-HCM)
* ThS. Lê Đình Quyết (Đài Khí tượng Thủy văn Khu vực Nam Bộ)

**Bài báo tham chiếu:** Le Hong Trang, Nguyen Hoang Anh Thu, Nguyen Manh Dan, Nguyen Huy Hoang, Phan Thanh An, Pham Tran Vu (2025). *Radar Image Classification for Rainfall Nowcasting*, SSRN Preprint, doi: 10.2139/ssrn.5139080.

---

## 1. Ứng Dụng Web Demo Trực Tuyến

* **Đường dẫn ứng dụng (Streamlit Community Cloud):** [https://nhabe-radar-nowcasting-huynhlam.streamlit.app/](https://nhabe-radar-nowcasting-huynhlam.streamlit.app/)

Các chức năng chính của ứng dụng:
1. Chuyển đổi trực tiếp giữa 4 mô hình đã huấn luyện: `ConvNeXt-Base (T+2H)` và `ConvNeXt-Small (T+1H, T+2H, T+3H)`.
2. Hỗ trợ lựa chọn nhanh 6 ca thời tiết mẫu (đầy đủ 5 cấp độ mưa kèm chuỗi 4 khung ảnh lịch sử liên tiếp) hoặc tải ảnh radar từ máy tính cá nhân.
3. Đối chiếu song song kết quả **[AI Dự Báo]** với **[Kết Quả Thực Tế]** từ tập dữ liệu 6 tháng và hiển thị phân bố xác suất trên 5 cấp độ mưa.
4. Trực quan hóa vùng kích hoạt không gian bằng **Grad-CAM (XAI)** và kiểm chứng **Bộ lọc mượt xác suất theo thời gian**.

---

## 2. Tóm Tắt Kết Quả Thực Nghiệm (Tập Kiểm Thử Độc Lập — 5.258 Mẫu)

### 2.1. Chuẩn hóa và Mở rộng Dữ liệu
* Mở rộng tập dữ liệu từ 3 tháng (26.405 mẫu) lên trọn vẹn **6 tháng mùa mưa (05–10/2025)** tại trạm radar Doppler Nhà Bè.
* Giải mã toàn bộ **52.811 tệp `.RAW`** bằng thư viện `Py-ART`, kết xuất **52.739 ảnh phản hồi vô tuyến RGB $224 \times 224$** ở góc quét thấp nhất `Sweep 0` ($0.5^\circ$, đủ $100\%$ ảnh cho tập mẫu sử dụng) và gán nhãn đa hạn $(T+1H, T+2H, T+3H)$.
* Rà soát phần đầu nhị phân chuẩn SIGMET/IRIS (Vaisala `M211318EN`) trên **100% toàn bộ 52.811 tệp `.RAW`** (`01_Preprocessing_and_Labeling/audit_sigmet_raw_headers.py`, `0` lỗi, `0` mốc trùng): chi tiết tại Mục 2.6 bên dưới (`data/raw_metadata_audit_monthly.csv` và `data/raw_metadata_transitions.csv`).
* Sau khi loại bỏ 232 bản ghi thiếu nhãn tương lai tại các khoảng gián đoạn/cuối kỳ, thu được **52.579 mẫu hợp lệ**, phân tầng theo tỷ lệ `Train (80%) / Validation (10%) / Test (10%)` (lưu ý: phép chia ngẫu nhiên theo khung ảnh có thể tồn tại tương quan thời gian giữa các lượt quét kề nhau).

### 2.2. Đối chứng Kiến trúc và Lọc Mượt Xác Suất (Hạn Dự Báo T+2H)

| Mô hình / Phương pháp | Accuracy (%) | Macro-F1 (%) | Bao phủ nhóm nguy hiểm ($\ge$ Mưa to) | Flip Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50** (Baseline) | 76.53% | 60.57% | 91.2% (31/34) | — |
| **ConvNeXt-Small** (Cân bằng hiệu năng/chi phí) | 86.19% | 74.87% | 97.1% (33/34) | — |
| **ConvNeXt-Base** (Đơn ảnh thô) | 86.82% | **78.02%** | **100%** (34/34) | 32.99% |
| **ConvNeXt-Base + Lọc mượt xác suất theo thời gian** | **87.54%** | 76.32% | **100%** (34/34) | **24.16%** |

*Ghi chú: Độ chính xác và Macro-F1 được đánh giá trên 5.258 mẫu Test (`Test_Set_6M.csv`); tỷ lệ dao động nhãn (Flip Rate) được đo dọc theo chuỗi thời gian 52.579 lượt quét khi tái lập luồng suy diễn liên tục trên `ConvNeXt-Base (T+2H)` (giảm 26.8% dao động, trong khi Recall riêng của lớp `Very heavy rain` thay đổi từ 47.1% còn 35.3% do co cụm biên).*

### 2.3. Dự báo Đa Khung Giờ (Multi-Horizon ConvNeXt-Small)

| Khung giờ dự báo | Accuracy (%) | Macro-F1 (%) | Ca `Very Heavy` dự báo $\ge$ `Heavy` |
| :--- | :---: | :---: | :---: |
| **$T+1H$** (Sau 1 giờ, fine-tune 5 epochs) | 85.87% | 73.43% | **100.0%** (36/36) |
| **$T+2H$** (Sau 2 giờ, huấn luyện 20 epochs) | **86.19%** | **74.87%** | 97.1% (33/34) |
| **$T+3H$** (Sau 3 giờ, fine-tune 5 epochs) | 81.08% | 67.34% | 96.6% (28/29) |

### 2.4. Phân tích Chu kỳ Ngày–Đêm ($N = 52.811$ lượt quét `Label_0H`, quy đổi `UTC → UTC+7`)
* Tỷ lệ nhóm phản hồi mạnh ($\ge 47.5\text{ dBZ}$) tập trung cao vào **buổi chiều `12:00–17:59` (`54.94%`)**, đạt đỉnh lúc **`15:00` (`63.29%`)**, so với `6.67%` (`00–05h`) và `9.08%` (`06–11h`).
* Với lớp cực đoan `Very heavy rain` (`342` ca), khung `01:00–09:59` sáng không ghi nhận trường hợp nào (`0` ca), trong khi khung `12:00–18:59` chiếm **`324/342` (`94.74%`)**.

### 2.5. Phân tích Sai lệch Thứ tự Cấp Mưa tại $T+2H$ ($N = 5.258$ mẫu Test)

| Mô hình / Phương pháp | $\text{MAE}_{\text{class}}$ | Within-1-class | Severe Error ($\ge 2$ cấp) | $R_{\text{under}}$ (`1.162` ca $\ge$ Mưa to) |
| :--- | :---: | :---: | :---: | :---: |
| **Persistence Baseline** | `0.4587` | 95.76% | 223 (4.24%) | 42.86% (498) |
| **ResNet-50 Baseline** | `0.2471` | 98.80% | 63 (1.20%) | 21.26% (247) |
| **ConvNeXt-Small** | `0.1411` | 99.75% | 13 (0.25%) | 12.31% (143) |
| **ConvNeXt-Base (Raw)** | `0.1343` | 99.75% | 13 (0.25%) | 12.39% (144) |
| **ConvNeXt-Base + Smoothing** | **`0.1263`** | **`99.83%`** | **`9` (`0.17%`)** | **`10.59%` (`123`)** |

*Ghi chú: `Persistence Baseline` tính trực tiếp trên `Test_Set_6M.csv`; 4 mô hình học sâu tổng hợp từ các ma trận nhầm lẫn đếm số nguyên đã kiểm chứng khớp 5 điều kiện khóa. Lọc mượt giúp giảm `21` ca đánh giá thấp ($R_{\text{under}}: 12.39\% \rightarrow 10.59\%$) với đánh đổi Recall riêng lớp `Very heavy rain` giảm từ `47.1%` xuống `35.3%`.*

### 2.6. Raw Metadata Audit (Kiểm Chứng Toàn Phần `52.811` Tệp `.RAW`)

Script độc lập `01_Preprocessing_and_Labeling/audit_sigmet_raw_headers.py` đọc trực tiếp cấu trúc phần đầu nhị phân chuẩn **SIGMET/IRIS** (tài liệu *Vaisala IRIS Programmer's Manual*, `M211318EN`; các vị trí byte offset đã được đối chiếu xác nhận với `pyart.io.sigmet.SigmetFile` trên các tệp `.RAW` mẫu, sau đó quét trực tiếp toàn bộ `52.811` tệp bằng bộ đọc nhị phân thuần Python không cần tải `66,8 GB` dữ liệu thô lên GitHub):

* **Kiểm tra cờ UTC trực tiếp (thuộc tính dấu thời gian header, độc lập với góc quét):** Đọc **Bit 11** (*Time is UTC*) trong trường `ymds_time.milliseconds` (`bool(ms_flags & (1 << 11))`) — **`52.811 / 52.811` (`100%`)** bật cờ UTC.
* **Kiểm tra chéo dấu thời gian:** Đối chiếu thời gian trong header nhị phân với mã tên tệp `NHBYYMMDDHHMMSS` — **`52.811 / 52.811` (`100%`)** trùng khớp, `0` mốc trùng lặp.
* **Kiểm tra góc nâng `Sweep 0` (lát cắt duy nhất pipeline sử dụng):** **`52.811 / 52.811` (`100%`)** có `Sweep 0` là góc nâng thấp nhất $\approx 0.5^\circ$ (`0.4999°`).
* **Phân loại cấu hình khoảng cách quét & chuyển trạng thái:** Ghi nhận đúng 2 cấu hình đều có `500` range bins (`0` ngoại lệ, `0` lỗi): **Cấu hình A** (`4` góc nâng, `Sweep 0 ≈ 0.5°`, cự ly cấu hình `300 km`, bước `600 m/gate`, tâm gate cuối `299.40 km`) và **Cấu hình B** (`8` góc nâng, `Sweep 0 ≈ 0.5°`, cự ly cấu hình `120 km`, bước `240 m/gate`, tâm gate cuối `119.76 km`). Trên `52.810` cặp liên tiếp theo thời gian, tỷ lệ chuyển trạng thái luân phiên đạt **`52.805 / 52.810` (`99.9905%`)** (`A→B: 26.403`, trung vị `176 s`; `B→A: 26.402`, trung vị `424 s`; `A→A: 2`; `B→B: 3`; riêng `52.801` cặp liên tục $\Delta t \le 15$ phút đạt **`99.9981%`**).

| Tháng | Tổng `.RAW` | Cấu hình A (`300 km`, `4` sweeps) | Cấu hình B (`120 km`, `8` sweeps) | `UTC` & `Sweep 0 ≈ 0.5°` | Lỗi / Khác |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2025-05 | 8.897 | 4.449 (50.01%) | 4.448 (49.99%) | 100% | 0 |
| 2025-06 | 8.640 | 4.320 (50.00%) | 4.320 (50.00%) | 100% | 0 |
| 2025-07 | 8.885 | 4.442 (49.99%) | 4.443 (50.01%) | 100% | 0 |
| 2025-08 | 8.916 | 4.458 (50.00%) | 4.458 (50.00%) | 100% | 0 |
| 2025-09 | 8.549 | 4.274 (49.99%) | 4.275 (50.01%) | 100% | 0 |
| 2025-10 | 8.924 | 4.462 (50.00%) | 4.462 (50.00%) | 100% | 0 |
| **Tổng cộng** | **52.811** | **26.405 (50.00%)** | **26.406 (50.00%)** | **100%** | **0** |

```bash
# Chạy tái lập trên thư mục chứa các tệp nén .zip hoặc tệp .RAW bất kỳ:
python 01_Preprocessing_and_Labeling/audit_sigmet_raw_headers.py --raw-dir /path/to/raw_data --out-dir data
```

---

## 3. Trực Quan Hóa Kết Quả

### 3.1. Phân bố chu kỳ ngày–đêm và Bản đồ nhiệt Tháng × Giờ (`UTC+7`)
| Phân bố 5 cấp độ theo 24 giờ (`UTC+7`) | Bản đồ nhiệt Tháng × Giờ (`≥ 47.5 dBZ`) |
| :---: | :---: |
| ![Diurnal Hourly Distribution](assets/diurnal_hourly_distribution.png) | ![Diurnal Month Hour Heatmap](assets/diurnal_month_hour_heatmap.png) |

### 3.2. Bản đồ giải thích Grad-CAM qua 5 cấp độ thời tiết
![Grad-CAM XAI Visualization](assets/grad_cam_visualization_base_2h.png)

### 3.3. Suy giảm hiệu năng đa khung giờ và Ma trận nhầm lẫn sau Lọc mượt
| Dự báo đa khung giờ (1H → 3H) | Ma trận nhầm lẫn (ConvNeXt-Base + Lọc mượt) |
| :---: | :---: |
| ![Multi-Horizon Curve](assets/multi_horizon_degradation_curve.png) | ![Confusion Matrix Smoothed](assets/confusion_matrix_temporal_smooth_base_2h.png) |

---

## 4. Cấu Trúc Mã Nguồn

```text
NhaBe-Radar-Rainfall-Nowcasting/
├── app.py                              # Ứng dụng Web Demo (Streamlit, Grad-CAM, Lọc mượt xác suất)
├── requirements.txt                    # Danh sách thư viện triển khai ứng dụng web
├── 01_Preprocessing_and_Labeling/      # Pipeline 6M (Py-ART, gộp 6 tháng), kiểm chứng RAW & Diurnal
│   ├── Process_Zip_Months_T05_T09_T10.py
│   ├── Merge_6Months_Dataset.py
│   ├── audit_sigmet_raw_headers.py     # Kiểm chứng 100% metadata SIGMET/IRIS (Bit 11 UTC, Sweep 0, chuyển trạng thái)
│   └── diurnal_pattern_analysis.py
├── 02_Training_and_Benchmarks/         # Pipeline huấn luyện 6M (20+5 ep), đánh giá & Ordinal Error
│   ├── radar_dataset.py
│   ├── focal_loss.py
│   ├── train_convnext.py               # Hỗ trợ --epochs 20 và --resume_ckpt (fine-tune 5 epochs)
│   ├── evaluate_test_set_6m.py         # Đánh giá RGB 3 kênh trên Test_Set_6M.csv (5.258 mẫu)
│   ├── evaluate_persistence_baseline.py
│   ├── ordinal_error_analysis.py
│   ├── plot_multi_horizon.py
│   └── Colab_Phase1_Training.ipynb     # Notebook thử nghiệm mở rộng (5-Fold CV + TTA, không dùng tạo kết quả chính)
├── 03_Temporal_Smoothing_and_XAI/      # Lọc mượt xác suất, đánh giá toàn chuỗi Flip Rate & Grad-CAM
│   ├── temporal_smoothing.py
│   ├── evaluate_temporal_smoothing_6m.py
│   └── grad_cam_xai.py
├── legacy_3m_phase0/                   # Lưu giữ mã nguồn lịch sử giai đoạn 3 tháng (T06–T08/2025)
├── data/                               # Test_Set_6M.csv, all_6m_labels.csv.gz, Diurnal, Ordinal & RAW Audit CSVs
├── samples/                            # 6 ca thời tiết mẫu (24 ảnh PNG) phục vụ Web Demo
├── assets/                             # Biểu đồ kết quả, chu kỳ giờ, ma trận nhầm lẫn và ảnh giao diện Web Demo
└── docs/                               # Tài liệu báo cáo và slide thuyết trình
```

---

## 5. Phạm Vi Tái Lập và Phân Loại Mã Nguồn

* **Phân biệt rõ 3 nhóm mã nguồn:**
  1. **Pipeline 6 tháng chính thức (tạo kết quả báo cáo):** Các script trong `01_Preprocessing_and_Labeling/`, `02_Training_and_Benchmarks/` (`train_convnext.py`, `evaluate_test_set_6m.py`, `evaluate_persistence_baseline.py`, `ordinal_error_analysis.py`, `plot_multi_horizon.py`), `03_Temporal_Smoothing_and_XAI/` và `app.py`.
  2. **Pipeline thử nghiệm mở rộng:** `Colab_Phase1_Training.ipynb` (mô tả cấu hình thử nghiệm 5-Fold CV + TTA 25 epochs, tham chiếu file ngoài gói, không phải quy trình sinh bộ kết quả 20+5 epochs Single-Split trong báo cáo).
  3. **Lưu trữ lịch sử giai đoạn 3 tháng:** Thư mục `legacy_3m_phase0/` (`standardize_and_stratified_split.py`, `Export_Radar_Images_224.py`, `evaluate_test_set.py`).
* **Dữ liệu và trọng số:** Tệp `data/all_6m_labels.csv.gz` lưu đầy đủ nhãn và cột `Split` của toàn bộ **52.579 mẫu** (`Train: 42.063`, `Val: 5.258`, `Test: 5.258`). Do giới hạn dung lượng lưu trữ trên GitHub, kho mã nguồn **không đóng gói trực tiếp** toàn bộ $52.739$ ảnh PNG đầu vào và các tệp trọng số `.pth`; tuy nhiên `app.py` tích hợp sẵn liên kết tải tự động 4 checkpoint ConvNeXt từ Google Drive thông qua `gdown` để chạy Web Demo trực tiếp.

---

## 6. Hướng Dẫn Chạy Cục Bộ

```bash
pip install -r requirements.txt
streamlit run app.py
```
