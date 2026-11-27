# Nhật ký tinh chỉnh (tuning log)

Mục đích: chứng minh các mô hình được tinh chỉnh với **ngân sách ngang nhau**. Ghi mỗi lần chạy tìm tham số.

> Cập nhật 2026-11-27. File này từng bị xóa khỏi repo và được khôi phục. Mục 1 là luật chung hiện tại; mục 2 là
> nhật ký (dòng cũ giữ nguyên nội dung, chỉ sửa cột "Ở đâu" sang đường dẫn hiện tại); mục 3 ghi các lần thử
> **không** theo luật chung, để không ai trích nhầm chúng như kết quả chính.

## 1. Luật chung (áp dụng cho mọi mô hình có siêu tham số)

- Mỗi mô hình (mỗi biến thể) có đúng **6 cấu hình**, cố định trước khi chạy test.
- Ở **mỗi** mùa test (11 fold) và **mỗi** tầm (h = 1, 2, 4): học từng cấu hình trên tập học trừ 3 mùa cuối, chấm MSE
  trên 3 mùa cuối (validation), lấy cấu hình MSE nhỏ nhất rồi **học lại trên toàn bộ tập học**. Tổng 33 lần chọn mỗi biến thể.
- Không bao giờ dùng mùa test để chọn.
- Bản "_w7" (chỉ học 7 mùa gần nhất) dùng **cùng lưới và cùng cách chọn**: 4 mùa đầu để fit, 3 mùa cuối để validation.
- Code: hàm `pick_config` trong `src/<Model>/<prefix>_protocol.py` (mỗi thư mục có bản riêng, cùng logic; có test).

## 2. Nhật ký

| Ngày | Mô hình | Lưới tham số đã thử | Số tổ hợp | Cách chọn | Kết quả chọn / Ở đâu |
|---|---|---|:-:|---|---|
| 2026-10-31 | GAM (pyGAM: s(doy) + l(a_t) + l(a_t−1), mục tiêu anomaly) | (n_splines, lam) ∈ {(6; 0,1), (6; 1), (8; 0,6), (8; 5), (12; 1), (12; 10)} | 6 | Luật chung | 33 lần chọn: (6; 1) 16 lần, (12; 1) 10, (8; 0,6) 5, (6; 0,1) 2. `results/GAM/tables/gam_chosen_configs.csv` (kèm MSE validation của cả 6 cấu hình); code `src/GAM/gam_model.py` |
| 2026-10-31 | LightGBM (3 biến thể khai báo trước: raw, anomaly, noclim) | (num_leaves, n_estimators, learning_rate) ∈ {(4, 200, 0,05), (4, 100, 0,05), (8, 200, 0,05), (4, 400, 0,03), (2, 300, 0,05), (8, 100, 0,1)}; cố định min_child_samples = 10, subsample = 0,8, seed = 0 | 6 mỗi biến thể | Luật chung | `lgbm_raw`, seed 0: (2, 300, 0,05) 12 lần, (4, 400, 0,03) 8, (4, 200, 0,05) 7, (4, 100, 0,05) 6. `results/LightGBM/tables/lightgbm_chosen_configs.csv`; code `src/LightGBM/lightgbm_model.py` |
| 2026-10-31 | Chronos-2 (zero-shot), AnomAR1, Persistence, Clim5 | Không có siêu tham số | 0 | Không áp dụng | `amazon/chronos-2`, chronos-forecasting 2.3.2, phân vị 0,5, ngữ cảnh = anomaly của mùa đang dự báo (bước 1..t) |
| 2026-11-03 | ARX (OLS, anomaly ~ p trễ anomaly + K cặp sin/cos ngày đích) | (p, K) ∈ {1, 2, 3} × {1, 2} | 6 | Luật chung | **Đã bỏ khỏi phạm vi cuối** (11-26); số còn trong lịch sử, commit `db99215^` |
| 2026-11-03 | Ridge có trễ (p = 3, K = 2, chuẩn hóa chỉ từ dòng huấn luyện) | alpha ∈ {0,01; 0,1; 1; 10; 100; 1000} | 6 | Luật chung | **Đã bỏ khỏi phạm vi cuối** (11-26) |
| 2026-11-03 | Random Forest (3 biến thể raw, anomaly, noclim; đúng đặc trưng của LightGBM) | (max_depth, min_samples_leaf, max_features) ∈ {(4, 5, 1,0), (8, 5, 1,0), (None, 5, 1,0), (None, 10, 1,0), (8, 5, 0,5), (None, 5, 0,5)}; cố định 300 cây, seed = 0 | 6 mỗi biến thể | Luật chung | **Không còn là mô hình so sánh.** Chỉ dùng làm đối chứng cho LightGBM ở tầm 16 ngày: `results/LightGBM/tables/lightgbm_vs_rf_fixed_configs_h2.csv` (RF tốt nhất ≈ 1.388 km², LightGBM 1.256–1.315) |
| 2026-11-08 | LightGBM, độ ổn định theo seed | Cùng lưới 6 cấu hình, seed 0–9 | 6 × 10 seed | Luật chung, chọn lại cho từng seed | Độ lệch chuẩn RMSE 0,4–1,7%; `lgbm_raw` thấp hơn AnomAR1 ở 10/10 seed tại 8 và 16 ngày, 7/10 tại 32 ngày. `lightgbm_seed_summary.csv` |
| 2026-11-27 | LightGBM 7 mùa (`lgbm_raw_w7`, `lgbm_anomaly_w7`, `lgbm_noclim_w7`) | Cùng lưới LightGBM | 6 mỗi biến thể | Luật chung trên 7 mùa | Dự báo trong `results/LightGBM/tables/predictions.csv`; so sánh `lightgbm_w7_vs_anom_ar1_w7.csv`. Khớp lần chạy 11-03 tới 1e-12 km² |
| 2026-11-27 | GAM 7 mùa (`gam_w7`) | Cùng lưới GAM | 6 | Luật chung trên 7 mùa | `results/GAM/tables/gam_w7_vs_anom_ar1_w7.csv` |

## 3. Các lần thử ngoài luật chung (chỉ thăm dò, không vào bảng chính)

| Ngày | Mô hình | Đã thử | Vì sao ngoài luật | Kết quả / Ở đâu |
|---|---|---|---|---|
| 2026-11-26 | Chronos-2 fine-tune | Fine-tune toàn bộ (50 bước, lr 1e-6) và LoRA (50 bước, lr 1e-5), học lại cho từng mùa test chỉ từ các mùa trước nó, trên GPU | 2 cấu hình, chọn **sau khi** đã thử trên mùa 2020 (có nhìn mùa test); không đủ 6 cấu hình | RMSE 8/16/32 ngày: toàn bộ 1.121 / 1.403 / 1.758; LoRA 1.185 / 1.501 / 1.939 (zero-shot 1.116 / 1.412 / 1.788). Không đổi kết luận. `results/Chronos-2/tables/finetune_check.csv` |
| 2026-11-27 | GAM bóc tách | Thay s(doy) bằng đường thẳng; chỉ giữ β0 + β1·a_t | Thiết kế sau khi xem kết quả test | 1.091 / 1.350 / 1.647 và 1.080 / 1.337 / 1.635 (GAM 1.096 / 1.372 / 1.688). `results/GAM/tables/gam_ablation_rmse.csv` |
| 2026-11-27 | AnomAR1 φ trực tiếp | φ ước lượng riêng cho từng tầm (hồi quy a(t+h) theo a(t)) thay φ^h | Độ nhạy, không phải siêu tham số; định nghĩa φ^h chốt trước | 1.088 / 1.356 / 1.675. `results/AnomAR1/tables/phi_direct_sensitivity.csv` |
