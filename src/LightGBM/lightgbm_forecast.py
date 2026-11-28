"""Bước 1 – Sinh dự báo LightGBM (3 biến thể, seed 0) và mốc AnomAR1 cho 11 mùa test.

Hai lượt, cùng 11 mùa test và cùng gốc dự báo:
  - học trên mọi mùa trước mùa test: lgbm_raw, lgbm_anomaly, lgbm_noclim, anom_ar1;
  - chỉ học 7 mùa gần nhất (hậu tố "_w7", như gam_w7 và anom_ar1_w7): để xem mô hình cần
    bao nhiêu dữ liệu. Đây là biến thể phụ, so với anom_ar1_w7 (cùng lượng dữ liệu).

Chạy:  python src/LightGBM/lightgbm_forecast.py
Ghi:   results/LightGBM/tables/predictions.csv   season, t, doy_target, y_target, model, h, pred
(cùng cột với bảng của mọi mô hình trong nhóm). Bước 2 là lightgbm_evaluate.py.
Độ ổn định theo seed, độ quan trọng đặc trưng... nằm ở lightgbm_diag.py.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from lightgbm_data import REPO_ROOT, TABLES, load_config, load_flood_matrix
from lightgbm_model import lgbm_anomaly, lgbm_noclim, lgbm_raw
from lightgbm_protocol import HORIZONS, anom_ar1, build_rows, rolling_origin

COLUMNS = ["season", "t", "doy_target", "y_target", "model", "h", "pred"]
MODELS = {"lgbm_raw": lgbm_raw, "lgbm_anomaly": lgbm_anomaly, "lgbm_noclim": lgbm_noclim,
          "anom_ar1": anom_ar1}
WINDOW = 7  # biến thể "_w7": chỉ học 7 mùa gần nhất (cùng số với AnomAR1 và GAM)


def run(Y: np.ndarray, config: dict, models: dict = MODELS, window: int | None = None,
        suffix: str = "") -> pd.DataFrame:
    """Dự báo của mọi mô hình trong `models` (tên -> hàm (train, test, h)) trên 11 mùa test.

    window: chỉ học `window` mùa gần nhất; suffix: thêm vào tên mô hình (ví dụ "_w7").
    """
    preds = []
    for fold in rolling_origin(config, window=window):
        for h in HORIZONS:
            train = build_rows(Y, config, fold.train_seasons, h)
            test = build_rows(Y, config, [fold.test_season], h)
            keep = test[["season", "t", "doy_target", "y_target"]]
            for name, model in models.items():
                preds.append(keep.assign(model=name + suffix, h=h, pred=model(train, test, h)))
        print(f"  season {fold.test_season}{suffix}: done", flush=True)
    return pd.concat(preds, ignore_index=True)[COLUMNS]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config("mekong")
    Y = load_flood_matrix(config)
    pred = pd.concat([run(Y, config), run(Y, config, window=WINDOW, suffix="_w7")],
                     ignore_index=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "predictions.csv"
    pred.to_csv(path, index=False)
    print(f"{len(pred)} forecasts -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
