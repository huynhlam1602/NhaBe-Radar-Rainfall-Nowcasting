# Phân Loại Trạng Thái Mưa & Cảnh Báo Hạn Cực Ngắn Từ Dữ Liệu Radar Thời Tiết Nhà Bè

> **Đồ án Cơ sở ngành Khoa học Dữ liệu (Chủ đề 12)**  
> **Sinh viên thực hiện:** Nguyễn Huỳnh Lâm — MSSV: `2411841`  
> **Đơn vị:** Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách Khoa — ĐHQG-HCM  
> **Cán bộ hướng dẫn:** ThS. Lê Đình Quyết (Đài KTTV Nam Bộ) & ThS. Nguyễn Văn Gia Thịnh (ĐHBK ĐHQG-HCM)

---

## 🌐 Ứng Dụng Web Demo & Video Minh Họa

* 🚀 **Web Demo trực tuyến (Streamlit Community Cloud):** [https://nhabe-radar-nowcasting-huynhlam.streamlit.app/](https://nhabe-radar-nowcasting-huynhlam.streamlit.app/)
* 🎬 **Video Demo vận hành thời gian thực:** *(Sẽ cập nhật link sau khi quay màn hình)*

Ứng dụng Web cho phép:
1. Chuyển đổi linh hoạt giữa **4 mô hình đã huấn luyện**: `ConvNeXt-Base (T+2H)`, `ConvNeXt-Small (T+1H, T+2H, T+3H)`.
2. Chọn nhanh **6 ca thời tiết mẫu** (đầy đủ 5 cấp độ mưa, mỗi ca kèm sẵn 4 khung ảnh lịch sử liên tiếp) hoặc tải ảnh từ máy tính.
3. Đối chiếu song song **[AI Dự Báo]** với **[Kết Quả Thực Tế]** từ `Test_Set_6M.csv` và xem **chi tiết % xác suất 5 cấp độ**.
4. Khám phá vùng chú ý của AI qua **Bản đồ nhiệt Grad-CAM (XAI)** và kiểm chứng **Bộ lọc mượt xác suất theo thời gian**.

---

## 📊 Tóm Tắt Kết Quả Nghiên Cứu (Tập Kiểm Thử Độc Lập 6 Tháng — 5.258 Mẫu)

### 1. Chuẩn hóa & Mở rộng Dữ liệu (Phase 0)
* Mở rộng từ 3 tháng (26.405 mẫu) lên trọn vẹn **6 tháng mùa mưa (05–10/2025)** tại trạm radar Doppler Nhà Bè.
* Xử lý **52.739 file `.RAW`** bằng thư viện `Py-ART`, xuất ảnh RGB $224 \times 224$ góc quét $0.5^\circ$, gán nhãn đa hạn $(T+1H, T+2H, T+3H)$.
* Chốt **52.579 mẫu hợp lệ (0 ảnh thiếu)**, chia phân tầng độc lập `Train (80%) / Val (10%) / Test (10%)`.

### 2. Đối chứng Kiến trúc & Lọc Mượt Xác Suất (Hạn Dự Báo T+2H)

| Mô hình / Phương pháp | Accuracy (%) | Macro-F1 (%) | Tỷ lệ bắt dông bão | Flip Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50** (Baseline cổ điển) | 76.53% | 60.57% | — | — |
| **ConvNeXt-Small** (Mô hình Đề xuất — nhẹ hơn 44%) | 86.19% | 74.87% | 97.1% (33/34) | — |
| **ConvNeXt-Base** (Dự đoán đơn ảnh thô) | 86.82% | **78.02%** | **100%** (34/34) | 32.99% |
| **ConvNeXt-Base + Lọc mượt xác suất** *(Đóng góp mới)* | **87.54%** | — | **100%** (34/34) | **24.16%** *(Giảm 26.8%)* |

### 3. Dự báo Đa Khung Giờ (Multi-Horizon ConvNeXt-Small)
* **$T+1H$:** Accuracy = **85.87%** | Macro-F1 = **73.43%**
* **$T+2H$:** Accuracy = **86.19%** | Macro-F1 = **74.87%** *(Khung giờ vàng cân bằng)*
* **$T+3H$:** Accuracy = **81.08%** | Macro-F1 = **67.34%**

---

## 🖼️ Trực Quan Hóa Kết Quả Nổi Bật

### Bản đồ giải thích Grad-CAM qua 5 cấp độ thời tiết
![Grad-CAM XAI Visualization](assets/grad_cam_visualization_base_2h.png)

### Đường cong suy giảm theo khung giờ & Ma trận nhầm lẫn sau Lọc mượt
| Dự báo đa khung giờ (1H → 3H) | Ma trận nhầm lẫn (ConvNeXt-Base + Lọc mượt) |
| :---: | :---: |
| ![Multi-Horizon Curve](assets/multi_horizon_degradation_curve.png) | ![Confusion Matrix Smoothed](assets/confusion_matrix_temporal_smooth_base_2h.png) |

---

## 📁 Cấu Trúc Mã Nguồn

```text
NhaBe-Radar-Rainfall-Nowcasting/
├── app.py                              # Ứng dụng Web Demo (Streamlit + Grad-CAM + Lọc mượt)
├── requirements.txt                    # Thư viện tối ưu cho Streamlit Community Cloud
├── 01_Preprocessing_and_Labeling/      # Code Py-ART đọc .RAW, trích xuất ảnh 224x224 & chia tập 6M
├── 02_Training_and_Benchmarks/         # Dataset, Focal Loss, Train/Eval ConvNeXt & Multi-Horizon
├── 03_Temporal_Smoothing_and_XAI/      # Thuật toán Lọc mượt xác suất & Grad-CAM XAI
├── data/                               # Test_Set_6M.csv & bảng thống kê dữ liệu 6 tháng
├── samples/                            # 6 ca thời tiết mẫu (4 khung liên tiếp/ca) cho Web Demo
├── assets/                             # Biểu đồ kết quả & ma trận nhầm lẫn
└── docs/                               # Báo cáo đồ án & Slide bảo vệ
```

---

## 💻 Chạy Ứng Dụng Cục Bộ Trên Máy Tính

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Các file trọng số `.pth` sẽ được tự động tải từ Google Drive vào thư mục `models_cache/` ở lần chạy đầu tiên).*
