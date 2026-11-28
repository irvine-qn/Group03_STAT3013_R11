# Nhật ký quyết định

Ghi mỗi quyết định kỹ thuật ảnh hưởng đến kết quả: định nghĩa biến mục tiêu, cách gộp lưới, cách chia train/test,
loại mô hình, cách kiểm định. Quyết định mới ghi thêm dòng ở cuối bảng; quyết định bị thay thì **không xóa**, mà ghi
trạng thái ở mục 1.

Cột "Người quyết": **đề xuất** nghĩa là chưa được cả nhóm xác nhận; **nhóm** nghĩa là đã merge vào `dev` qua
Pull Request; **chờ nhóm** nghĩa là đã làm trên `dev` nhưng nhóm chưa duyệt.

> Cập nhật 2026-11-27. File này từng bị xóa khỏi repo (commit `2979256`, `d35c8aa`) và được khôi phục, bổ sung
> các quyết định từ 11-05 đến nay. Đường dẫn trong các dòng cũ (`floodbench`, `results/tables/`) là cấu trúc cũ;
> bảng đối chiếu sang đường dẫn hiện tại ở mục 3.

## 1. Trạng thái các quyết định cũ (đến 2026-11-03)

| Ngày | Quyết định cũ | Trạng thái hiện tại |
|---|---|---|
| 10-28 | Dùng Vu et al. (2022) làm dữ liệu chính | **Giữ.** Bảng kiểm chứng mực nước khôi phục ở `results/AnomAR1/tables/waterlevel_validation.csv` |
| 10-28 | Quy lưới 232 m → 500 m bằng mean | **Giữ.** `level1_series.csv` hiện tại dựng bằng mean; code dựng lại từ ảnh gốc đã gỡ (cần `data/raw/`) |
| 10-28 | Giữ mọi ảnh, gắn cờ `imputed`, `duplicate`, `grid_500m` | **Giữ.** Không mô hình nào bỏ hàng bị gắn cờ |
| 10-28 | Độ nhạy cấp dữ liệu | **Giữ**, khôi phục ở `results/AnomAR1/tables/data_sensitivity.csv`. Độ nhạy cấp mô hình (bỏ ảnh gắn cờ khi đánh giá) **chưa làm** |
| 10-28 | Định nghĩa AnomAR1 chung | **Giữ.** Đã chốt thêm: cần ≥ 3 mùa trước (MIN_PRIOR = 3), gốc đầu t = 3, φ^h (không dùng φ riêng từng tầm) |
| 10-28 | Chronos-2; hoãn TabPFN; không Kronos | **Giữ Chronos-2. TabPFN bỏ hẳn** (không đưa vào phạm vi cuối) |
| 10-28 | Cấu trúc `src/floodbench/` | **Thay** bằng cấu trúc mỗi mô hình một thư mục (dòng 11-25) |
| 10-31 | Kết quả thăm dò đầu tiên, Holm 30 phép | **Thay** bởi họ chính 9 phép (dòng 11-27). Số RMSE không đổi |
| 10-31 | Cỡ lũ lẫn với lượng dữ liệu học | **Giữ**, có thêm bằng chứng từ bản LightGBM 7 mùa (dòng 11-27) |
| 10-31 | Giữ φ^h; 1.602 chưa tái lập | **Giữ φ^h.** 1.602 đã truy vết (dòng 11-27) |
| 11-03 | Thêm ARX, Ridge, Random Forest; Holm 42 phép | **Thay.** Phạm vi cuối chỉ 4 mô hình (dòng 11-26); RF chỉ còn làm đối chứng trong chẩn đoán LightGBM |

## 2. Nhật ký

| Ngày | Quyết định | Lý do | Người quyết |
|---|---|---|---|
| 2026-10-28 | Dùng bộ Vu et al. (2022) làm dữ liệu chính, tạm dừng tìm dataset khác | Chuỗi diện tích ngập khớp với mực nước Tân Châu 2000–2016: r = 0,87 (thô) và 0,67 (sau khi bỏ xu hướng, khoảng tin cậy 95% xấp xỉ 0,28–0,87, n = 17); chênh lệch giữa hai năm liên tiếp tương quan 0,68–0,86. Chỉ kiểm được ở cấp năm. Xem `results/tables/waterlevel_validation.csv` | Phu Hung (đề xuất) |
| 2026-10-28 | Quy lưới 232 m → 500 m bằng **mean** (`floodbench.data.build_series`); bản nearest-neighbor chỉ giữ ở `data/interim/mekong/legacy/` để so sánh | Mean không bỏ sót pixel. Dựng lại từ 565 ảnh gốc cho đúng bảng `series_mean.csv` (sai khác tối đa 0,01 km² do làm tròn) | Phu Hung (đề xuất) |
| 2026-10-28 | Giữ mọi ảnh trong bảng Level 1 nhưng gắn cờ: `imputed` (2 ảnh thiếu: 2013-233, 2019-257, nội suy tuyến tính trong mùa), `duplicate` (15 ảnh giống hệt từng byte một ảnh sớm hơn, giữ bản đầu, nghi bản sau là bản sao), `grid_500m` | Không tự ý xóa dữ liệu; để độ nhạy "bỏ các ảnh này, kết luận có đổi không" chạy được. Mùa 2016 có 5/27 ảnh nghi bản sao, trong đó 3 ảnh cuối (ngày 345, 353, 361) giống hệt cùng ngày của 2015. Mùa 2017 chỉ 5 ảnh cuối (ngày 329–361) ở lưới 500 m | Phu Hung (đề xuất) |
| 2026-10-28 | Độ nhạy ở cấp dữ liệu: xu hướng đỉnh lũ −314 km²/năm (cả 21 mùa) và −306 (12 mùa chỉ lưới 232 m); tương quan với mực nước không đổi (0,67). Bỏ ảnh nội suy hoặc nghi bản sao không đổi các thống kê dựa trên đỉnh | Các thống kê này không dùng những hàng bị gắn cờ, nên **chưa** nói gì về sai số dự báo 8 ngày. Độ nhạy của mô hình phải chạy lại khi có khung đánh giá. Xem `results/tables/data_sensitivity.csv` | Phu Hung (đề xuất) |
| 2026-10-28 | Mốc thống kê (AnomAR1), định nghĩa chung cho mọi mô hình: mức bình thường = trung bình 5 mùa liền trước tại cùng bước; dự báo = mức bình thường tại bước đích + φ^h × (lệch hôm nay so với mức bình thường), φ ước lượng chỉ từ các mùa huấn luyện | Các lần chạy thăm dò trước dùng định nghĩa khác nhau nên người dẫn đầu ở 32 ngày đổi. Cách xử lý các mùa đầu (chưa đủ 5 mùa trước) và biến thể φ riêng cho từng tầm sẽ chốt khi viết test ở khung đánh giá | Phu Hung (đề xuất) |
| 2026-10-28 | Dùng Chronos-2 làm mô hình foundation chuỗi thời gian; **hoãn TabPFN** cho đến khi có API key Prior Labs và đã đọc giấy phép; không dùng Kronos | TabPFN yêu cầu đăng nhập và chấp nhận giấy phép nghiên cứu. Kronos được huấn luyện trên dữ liệu nến tài chính, khó biện minh cho chuỗi lũ | Phu Hung (chờ nhóm xác nhận) |
| 2026-10-28 | Cấu trúc repo: mỗi bộ dữ liệu thô một thư mục trong `data/raw/`; logic trong `src/floodbench/` (`data/`, `validation/`); cấu hình vùng ở `configs/regions/`; kết quả do code sinh ở `results/tables/`; PDF bài báo ở `reports/references/papers/` và không commit | Khớp quy ước trong README và AGENTS.md; thêm vùng mới chỉ cần thêm YAML | Phu Hung (đề xuất) |
| 2026-10-31 | Thử nghiệm đầu tiên (11 mùa test 2010–2020, h = 8/16/32 ngày): chưa mô hình nào hơn AnomAR1 có ý nghĩa. LightGBM thô tốt nhất về số học ở 8–16 ngày (RMSE ratio 0,965 / 0,934; p thô 0,41 / 0,14; CI của chênh MSE chứa 0). Chronos-2 kém hơn ở 32 ngày (ratio 1,060; p thô 0,005, sau Holm 0,10). GAM tương đương AnomAR1 trong biên ±5% RMSE ở 8 ngày (TOST p = 0,002) | Số sinh từ `results/tables/probe_*.csv`. Holm tính trong họ 30 phép so sánh (10 mô hình/baseline × 3 tầm), nên chặt hơn báo cáo thăm dò trước (18 phép) | Phu Hung (đề xuất) |
| 2026-10-31 | Cỡ lũ và lượng dữ liệu học bị lẫn nhau: với cửa sổ học cố định 7 mùa, ưu thế của LightGBM ở mùa lũ nhỏ biến mất (1.523 so với AnomAR1 1.466 km² ở 16 ngày) và nó kém hơn ở mùa lũ lớn (1.468 so với 1.245). Với toàn bộ dữ liệu học, LightGBM tốt hơn ở lũ nhỏ (1.261 so với 1.488) | Các mùa lũ nhỏ đều là những năm cuối (có nhiều mùa học hơn). Không kết luận "ML tốt ở lũ nhỏ" mà phải nói "ML cần nhiều mùa học hơn mới có lợi thế" | Phu Hung (đề xuất) |
| 2026-10-31 | Định nghĩa AnomAR1 giữ nguyên φ^h. Biến thể φ ước lượng trực tiếp cho từng tầm cho RMSE thấp hơn nhẹ (1.088 / 1.356 / 1.675 so với 1.090 / 1.375 / 1.687); chưa dùng để không đổi baseline sau khi xem kết quả, ghi nhận như một độ nhạy | Chưa tái lập được 1.602 ở 32 ngày của báo cáo thăm dò trước (mình tính ra 1.687); nguyên nhân chưa xác định, có thể do cách tính climatology hoặc φ trong mã cũ không còn | Phu Hung (đề xuất) |
| 2026-11-03 | Thêm nhóm ARX (ARX OLS, Ridge có trễ) và nhóm Random Forest (3 biến thể) vào cùng benchmark, cùng 11 mùa test, cùng 6 cấu hình tinh chỉnh. Không đổi các mô hình đã chạy (dự báo cũ giữ nguyên, lệch < 1e-9). ARX/Ridge ≈ AnomAR1 (tỉ lệ RMSE 0,98–1,00 ở cả ba tầm, không khác có ý nghĩa; TOST ±5% đạt ở 8 ngày với ARX, GAM, Ridge, và với ARX ở 16 ngày, p chưa hiệu chỉnh). Random Forest thô kém LightGBM thô ở 16 ngày (1.391 so với 1.284 km²); RF anomaly bám sát AnomAR1 (tốt nhất về số học ở 32 ngày, 1.673, CI chứa 0) | Ridge và ARX dùng đặc trưng anomaly (a_t, a_t-1, a_t-2, Fourier ngày đích): cùng thông tin với biến thể anomaly của LightGBM/RF (thêm a_t-2), nên chênh lệch giữa họ tuyến tính và cây không do đặc trưng. Họ so sánh Holm lớn hơn (14 mô hình/baseline × 3 tầm = 42 phép), nên p Holm của các mô hình cũ tăng (Chronos-2 ở 32 ngày: 0,10 → 0,18); đây là hệ quả của việc thêm mô hình sau khi đã xem kết quả đợt đầu, cần nói rõ khi báo cáo | Phu Hung (đề xuất) |
| 2026-11-05 | Phân công theo mô hình: AnomAR1 – Quỳnh, GAM – Bình, LightGBM – Thiện, còn lại và khung đánh giá – Phu Hung. Mỗi người chạy lại, hiểu và viết report cho mô hình của mình, **không** đổi giao thức chung | Để bảng so sánh cuối còn công bằng; xem `docs/tong_hop_du_an.md` mục 1 | Phu Hung (ghi trong tổng hợp ngày 11-05) |
| 2026-11-07 | Dựng bảng Level 3 (một dòng một mùa: đỉnh, ngày đỉnh, trung bình mùa, diện tích 7 lớp đất) cho EDA và hồi quy đỉnh lũ theo cơ cấu đất | Outline môn yêu cầu phần hồi quy. Bảng có trong lịch sử (`level3_yearly.csv`, commit `d35c8aa^`); **hồi quy chưa từng chạy**. Xem dòng 11-27 về Level 3 | theo phân công: Quỳnh (bảng), Bình (hồi quy, chưa làm) |
| 2026-11-14 | Gỡ `src/floodbench/validation/` và các module báo cáo cũ khỏi `dev` | Dọn cấu trúc trước khi tách theo mô hình. Hệ quả: mất bảng kiểm chứng dữ liệu đến 11-27 | nhóm (PR #25) |
| 2026-11-25 | **Mỗi mô hình một thư mục tự chứa**: `src/<Model>/`, `tests/<Model>/`, `results/<Model>/`, `notebooks/<Model>/`; không import chéo; tên file có tiền tố (`anomar1_`, `gam_`, `lightgbm_`, `chronos2_`) và có test kiểm tra | Mỗi thành viên đọc và giải thích được trọn phần của mình; đổi một mô hình không làm vỡ mô hình khác. Giá phải trả: mỗi thư mục có bản sao luật chơi riêng, nên phải có test bảo đảm các bản sao cho cùng kết quả (`baseline_check.csv`) | nhóm (PR #26–#29) |
| 2026-11-26 | **Phạm vi cuối: 4 mô hình** (AnomAR1 làm mốc; GAM, LightGBM, Chronos-2). Bỏ khỏi báo cáo: ARX, Ridge, Random Forest, seasonal naive, climatology mọi năm | Mỗi thành viên một mô hình, đủ ba họ (thống kê, ML, foundation). Số của các mô hình bị bỏ còn trong lịch sử (`results/tables/probe_*.csv` ở commit `db99215^`); RF vẫn dùng làm đối chứng trong `lightgbm_diag.py` | nhóm |
| 2026-11-26 | Chronos-2: zero-shot là bản chính; kiểm tra fine-tune (toàn bộ 50 bước lr 1e-6; LoRA 50 bước lr 1e-5) chỉ là **thăm dò** | Hai cấu hình fine-tune chọn sau khi đã thử trên mùa 2020 (có nhìn mùa test), không theo luật 6 cấu hình. Kết quả không đổi kết luận (`finetune_check.csv`) | nhóm (PR #27) |
| 2026-11-26 | Chronos-2: tách sai số theo gốc t ≤ 20 / t ≥ 21 là phân tích **sau khi xem hình**, chỉ mô tả | Tránh trình bày như giả thuyết kiểm định trước | nhóm (PR #27) |
| 2026-11-27 | **Năm bảng chuẩn** cho mọi mô hình: `predictions.csv` (7 cột), `rmse.csv`, `vs_anom_ar1.csv`, `rmse_by_phase.csv` (rising/peak/falling theo ngày đích: < 257, 257–297, ≥ 298), `rmse_by_size.csv` (small/medium/large: tam phân vị đỉnh của 11 mùa test). Bỏ `rmse_by_magnitude.csv`, các bảng `*_h2` | Để `src/Comparison/` gộp được mà không sửa từng thư mục | chờ nhóm |
| 2026-11-27 | **Họ chính cho Holm = 9 phép so**: 3 bản chính khai báo trước (`gam`, `lgbm_raw`, `chronos2`) × 3 tầm, so với `anom_ar1`; p tính lại từ `predictions.csv`, không làm tròn. Biến thể và mốc đơn giản là phân tích phụ, Holm trong thư mục của chúng | Họ 42 phép cũ gồm cả các mô hình đã bỏ và các biến thể, làm p Holm của câu hỏi chính phụ thuộc vào số mô hình phụ. Với họ 9 phép: Chronos-2 32 ngày p Holm = 0,045 (họ 30 phép: 0,10; họ 42 phép: 0,18). Bảng: `results/Comparison/tables/vs_anom_ar1_main.csv` | chờ nhóm |
| 2026-11-27 | Gốc dự báo đầu tiên t = 3 cho mọi mô hình (để có y_{t−2}); 748 dự báo mỗi mô hình | Mọi mô hình cùng tập cặp dự báo | chờ nhóm |
| 2026-11-27 | **Giải thích 1.602** (`results/AnomAR1/tables/trace_1602.csv`): lấy gốc đầu t = 1 thì Persistence (1.299 / 2.002 / 3.322) và Clim5 (1.768 / 1.788 / 1.845) khớp báo cáo cũ; AnomAR1 ra 1.628 ở 32 ngày. Phần còn lại (≈ 26 km²) do cách ước lượng φ của mã cũ (không còn) | Số chính thức là 1.687 (t = 3), vì mọi mô hình dùng cùng tập gốc. Đóng mục 12.1 của `tong_hop_du_an.md` | chờ nhóm |
| 2026-11-27 | **Không cắt dự báo âm về 0** (AnomAR1 8 dự báo âm, Chronos-2 15, GAM 6, lgbm_anomaly 5, gam_w7 3, anom_ar1_w7 2) | Cắt chỉ giúp mô hình hay đoán âm, làm lệch so sánh; ghi là hạn chế | chờ nhóm |
| 2026-11-27 | GAM: bảng bóc tách (`gam_ablation_rmse.csv`) là phân tích **sau khi xem test**, không vào bảng chính | Bản đơn giản nhất (β0 + β1·a_t) cho RMSE thấp hơn GAM gốc; muốn dùng làm bản chính phải khai báo trước và chạy lại cho cả nhóm | chờ nhóm |
| 2026-11-27 | Thêm R² gộp (`results/Comparison/tables/r2_all.csv`), SST tính quanh trung bình `y_target` của từng tầm | Thước đo dễ hiểu cho người đọc ngoài ngành; không thay RMSE làm thước đo chính | chờ nhóm |
| 2026-11-27 | **Khôi phục LightGBM 7 mùa** (`lgbm_raw_w7`, `lgbm_anomaly_w7`, `lgbm_noclim_w7`) trong `lightgbm_forecast.py`; so với `anom_ar1_w7` ở bảng riêng `lightgbm_w7_vs_anom_ar1_w7.csv`, Holm riêng 9 phép | Câu hỏi "lượng dữ liệu học" cần cả hai phía. Chạy lại khớp dự báo cũ trong lịch sử tới 1e-12 km². Kết quả: `lgbm_raw_w7` 1.100 / 1.446 / 1.829 so với `anom_ar1_w7` 1.084 / 1.355 / 1.682; không vào họ chính nên p Holm họ chính không đổi | chờ nhóm |
| 2026-11-27 | **Khôi phục kiểm chứng dữ liệu** vào `src/AnomAR1/anomar1_validation.py`; hai bảng giữ bản sinh ngày 10-28 vì dữ liệu thủy văn gốc không có trong repo | Có test kiểm tra các cột không cần dữ liệu trạm (số mùa, độ dốc đỉnh) vẫn khớp `level1_series.csv` hiện tại | chờ nhóm |
| 2026-11-27 | **Level 3 (hồi quy đỉnh lũ theo cơ cấu đất): chưa đưa vào**, chờ nhóm chốt | Chạy thử (n = 21, OLS HC3): đỉnh ~ năm cho R² 0,77; thêm thủy sản và lúa 3 vụ chỉ lên 0,776 (R² hiệu chỉnh giảm 0,758 → 0,737), hai biến đất không có ý nghĩa (p 0,62 và 0,75), VIF của năm 5,7. Không đổi kết quả dự báo nào. Nếu giữ: chỉ là phần mô tả, nói "phù hợp với", không nhân quả | chờ nhóm |

## 3. Đường dẫn cũ → hiện tại

| Cũ | Hiện tại |
|---|---|
| `results/tables/waterlevel_validation.csv`, `data_sensitivity.csv` | `results/AnomAR1/tables/` (code: `src/AnomAR1/anomar1_validation.py`) |
| `results/tables/probe_predictions.csv` | `results/<Model>/tables/predictions.csv` (mỗi thư mục chỉ chứa mô hình của nó và các mốc) |
| `results/tables/probe_rmse.csv`, `probe_tests.csv` | `results/<Model>/tables/rmse.csv`, `vs_anom_ar1.csv`; gộp ở `results/Comparison/tables/` |
| `results/tables/probe_window7.csv` | `rmse.csv` của AnomAR1, GAM, LightGBM (dòng `*_w7`); so sánh cùng lượng dữ liệu ở `gam_w7_vs_anom_ar1_w7.csv`, `lightgbm_w7_vs_anom_ar1_w7.csv` |
| `src/floodbench/models/baselines.py` (AnomAR1, Clim5, Persistence) | `src/AnomAR1/anomar1_protocol.py` (mỗi thư mục mô hình có bản sao AnomAR1 riêng) |
| `src/floodbench/models/stat.py` (GAM) | `src/GAM/gam_model.py` |
| `src/floodbench/models/ml.py` (LightGBM, Chronos-2) | `src/LightGBM/lightgbm_model.py`, `src/Chronos-2/chronos2_model.py` |
| `src/floodbench/models/forest.py` (Random Forest) | lưới RF trong `src/LightGBM/lightgbm_model.py`, chỉ dùng trong `lightgbm_diag.py` |
| `src/floodbench/tuning.py` (`pick_config`) | `pick_config` trong `*_protocol.py` của từng mô hình |
| `results/probe_report.md` | `docs/REPORT.md` (báo cáo đầy đủ) |
