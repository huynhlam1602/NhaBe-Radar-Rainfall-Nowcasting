# Phân Loại Trạng Thái Mưa và Cảnh Báo Hạn Cực Ngắn Từ Dữ Liệu Radar Thời Tiết Nhà Bè

**Đồ án Cơ sở ngành Khoa học Dữ liệu (Chủ đề 12)**  
**Sinh viên thực hiện:** Nguyễn Huỳnh Lâm — MSSV: `2411841`  
**Đơn vị:** Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách Khoa — ĐHQG-HCM  
**GVHD:**
* GS. Phan Thành An (Trường Đại học Bách Khoa — ĐHQG-HCM)
* ThS. Nguyễn Văn Gia Thịnh (Trường Đại học Bách Khoa — ĐHQG-HCM)
* ThS. Lê Đình Quyết (Đài Khí tượng Thủy văn Khu vực Nam Bộ)

**Bài báo tham chiếu:** Le Hong Trang, Nguyen Hoang Anh Thu, Nguyen Minh Dan, Nguyen Hoang Hoang, Pham Tan An, Phan Thanh Vu (2025). *Radar Image Classification for Rainfall Nowcasting*, SSRN Preprint, doi: 10.2139/ssrn.5139080.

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
* Xử lý **52.739 tệp `.RAW`** bằng thư viện `Py-ART`, trích xuất ảnh phản hồi vô tuyến RGB $224 \times 224$ ở góc quét $0.5^\circ$ và gán nhãn đa hạn $(T+1H, T+2H, T+3H)$.
* Thu được **52.579 mẫu hợp lệ**, phân tầng độc lập theo tỷ lệ `Train (80%) / Validation (10%) / Test (10%)`.

### 2.2. Đối chứng Kiến trúc và Lọc Mượt Xác Suất (Hạn Dự Báo T+2H)

| Mô hình / Phương pháp | Accuracy (%) | Macro-F1 (%) | Tỷ lệ bắt dông bão | Flip Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50** (Baseline) | 76.53% | 60.57% | 91.2% (31/34) | — |
| **ConvNeXt-Small** (Mô hình đề xuất) | 86.19% | 74.87% | 97.1% (33/34) | — |
| **ConvNeXt-Base** (Đơn ảnh thô) | 86.82% | **78.02%** | **100%** (34/34) | 32.99% |
| **ConvNeXt-Base + Lọc mượt xác suất theo thời gian** | **87.54%** | 76.32% | **100%** (34/34) | **24.16%** |

*Ghi chú: Thử nghiệm đánh giá tần suất dao động nhãn (Flip Rate) và làm mượt xác suất theo thời gian được thực hiện chuyên biệt trên mô hình chuẩn `ConvNeXt-Base (T+2H)` (giảm 26.8% Flip Rate so với suy diễn đơn ảnh).*

### 2.3. Dự báo Đa Khung Giờ (Multi-Horizon ConvNeXt-Small)

| Khung giờ dự báo | Accuracy (%) | Macro-F1 (%) |
| :--- | :---: | :---: |
| **$T+1H$** (Sau 1 giờ) | 85.87% | 73.43% |
| **$T+2H$** (Sau 2 giờ) | **86.19%** | **74.87%** |
| **$T+3H$** (Sau 3 giờ) | 81.08% | 67.34% |

---

## 3. Trực Quan Hóa Kết Quả

### 3.1. Bản đồ giải thích Grad-CAM qua 5 cấp độ thời tiết
![Grad-CAM XAI Visualization](assets/grad_cam_visualization_base_2h.png)

### 3.2. Suy giảm hiệu năng đa khung giờ và Ma trận nhầm lẫn sau Lọc mượt
| Dự báo đa khung giờ (1H → 3H) | Ma trận nhầm lẫn (ConvNeXt-Base + Lọc mượt) |
| :---: | :---: |
| ![Multi-Horizon Curve](assets/multi_horizon_degradation_curve.png) | ![Confusion Matrix Smoothed](assets/confusion_matrix_temporal_smooth_base_2h.png) |

---

## 4. Cấu Trúc Mã Nguồn

```text
NhaBe-Radar-Rainfall-Nowcasting/
├── app.py                              # Ứng dụng Web Demo (Streamlit, Grad-CAM, Lọc mượt xác suất)
├── requirements.txt                    # Danh sách thư viện triển khai ứng dụng web
├── 01_Preprocessing_and_Labeling/      # Tiền xử lý Py-ART (.RAW -> PNG 224x224) và phân chia tập dữ liệu
├── 02_Training_and_Benchmarks/         # Dataset, Focal Loss, huấn luyện và đối chứng mô hình
├── 03_Temporal_Smoothing_and_XAI/      # Thuật toán lọc mượt xác suất theo thời gian và Grad-CAM
├── data/                               # Tập kiểm thử Test_Set_6M.csv, bảng nhãn nén và thống kê 6 tháng
├── samples/                            # 6 ca thời tiết mẫu (4 khung liên tiếp/ca) phục vụ Web Demo
├── assets/                             # Biểu đồ kết quả thực nghiệm và ma trận nhầm lẫn
└── docs/                               # Báo cáo tổng kết và tài liệu thuyết trình
```

---

## 5. Hướng Dẫn Chạy Cục Bộ

```bash
pip install -r requirements.txt
streamlit run app.py
```
