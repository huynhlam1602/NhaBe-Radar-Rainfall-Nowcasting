# Lưu Trữ Mã Nguồn Giai Đoạn 0 (Dữ Liệu 3 Tháng — Phase 0 Legacy)

Thư mục này lưu giữ lại nguyên bản các tệp mã nguồn thuộc **giai đoạn thử nghiệm ban đầu trên tập dữ liệu 3 tháng (T06, T07, T08/2025; 26.405 mẫu; 2.634 mẫu Test)** nhằm bảo toàn lịch sử phát triển của đồ án, tách biệt rõ ràng với pipeline chính thức 6 tháng (`52.811` tệp `.RAW` / `52.579` mẫu hợp lệ, RGB 3 kênh):

1. `standardize_and_stratified_split.py`: Gộp dữ liệu và chia Stratified Split cho 3 tháng T06–T08 (đã được thay thế bởi `01_Preprocessing_and_Labeling/Merge_6Months_Dataset.py`).
2. `Export_Radar_Images_224.py`: Kết xuất ảnh PPI `224x224` cho tập dữ liệu 3 tháng T06–T08 (3 tháng bổ sung T05, T09, T10 được xử lý bởi `01_Preprocessing_and_Labeling/Process_Zip_Months_T05_T09_T10.py`).
3. `evaluate_test_set.py`: Script đánh giá cũ (sử dụng `in_chans=1`, `Test_Set.csv` 2.634 mẫu), đã được thay thế bởi `02_Training_and_Benchmarks/evaluate_test_set_6m.py` (RGB 3 kênh, `Test_Set_6M.csv` 5.258 mẫu).
