"""Kiểm chứng dữ liệu (phụ, không phải mô hình): chuỗi diện tích ngập có đáng tin không?

Hai bảng, cấp mùa (một số mỗi năm):
  waterlevel_validation.csv  tương quan giữa diện tích ngập (suy ra từ ảnh MODIS) và mực nước
                             thực đo ở trạm Tân Châu, Mỹ Thuận
  data_sensitivity.csv       xu hướng đỉnh lũ và tương quan với mực nước có đổi không khi bỏ các
                             ảnh bị gắn cờ (nội suy, nghi bản sao, lưới 500 m)

Mực nước chỉ có theo năm, nên chỉ kiểm được ở cấp mùa, không kiểm được động lực từng bước 8 ngày.
Vì cả diện tích lẫn mực nước đều giảm theo năm, tương quan thô bị thổi phồng bởi xu hướng chung;
phải báo thêm tương quan sau khi bỏ xu hướng và tương quan của chênh lệch giữa hai năm liên tiếp.

Cần dữ liệu thủy văn gốc (không commit, xem data/raw/README.md):
  data/raw/mekong_hydrology/fm996rrfyz-3.zip   sheet WL_TanChau (1980–2016), WL_MyThuan (1980–2015)
Không có file này thì script dừng và giữ nguyên hai bảng đã có trong results/AnomAR1/tables/.

Chạy:  python src/AnomAR1/anomar1_validation.py
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from anomar1_data import REPO_ROOT, TABLES, load_config, load_level1

GAUGE_ZIP = REPO_ROOT / "data" / "raw" / "mekong_hydrology" / "fm996rrfyz-3.zip"
GAUGE_SHEETS = {"TanChau": "WL_TanChau", "MyThuan": "WL_MyThuan"}
PAIRS = [  # (chỉ số diện tích, chỉ số mực nước)
    ("peak_km2", "Max. WL (m)"),
    ("peak_km2", "High-flow WL (m)"),
    ("mean_km2", "High-flow WL (m)"),
    ("mean_km2", "Mean WL (m)"),
]
VARIANTS = ("default", "drop_imputed", "drop_suspected_copies", "only_232m_seasons")


# ---------- Đối chiếu với mực nước ----------

def season_summary(level1: pd.DataFrame) -> pd.DataFrame:
    """Đỉnh và trung bình diện tích ngập (km²) của mỗi mùa."""
    return (
        level1.groupby("season")["target_km2"]
        .agg(peak_km2="max", mean_km2="mean")
        .reset_index()
    )


def read_gauge_levels(zip_path: Path, sheet: str) -> pd.DataFrame:
    """Đọc một sheet mực nước theo năm (cột Year -> season) từ zip thủy văn Mê Kông."""
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        frame = pd.read_excel(io.BytesIO(z.read(name)), sheet_name=sheet)
    frame = frame.dropna(subset=["Year"]).rename(columns={"Year": "season"})
    frame["season"] = frame["season"].astype(int)
    return frame


def _detrend(values: np.ndarray, years: np.ndarray) -> np.ndarray:
    slope, intercept = np.polyfit(years, values, 1)
    return values - (slope * years + intercept)


def _fisher_ci(r: float, n: int, z_crit: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy 95% xấp xỉ cho hệ số tương quan (biến đổi Fisher, cần n > 3)."""
    if n <= 3 or abs(r) >= 1:
        return (float("nan"), float("nan"))
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))


def compare_to_gauge(area: pd.DataFrame, gauge: pd.DataFrame, area_col: str, gauge_col: str) -> dict:
    """Tương quan giữa một chỉ số diện tích theo mùa và một chỉ số mực nước theo năm.

    r_levels: tương quan thô · r_detrended: sau khi mỗi chuỗi bỏ xu hướng tuyến tính theo năm ·
    r_first_diff: tương quan của chênh lệch giữa hai năm liên tiếp. Chỉ dùng các năm có ở cả hai.
    """
    both = area[["season", area_col]].merge(gauge[["season", gauge_col]], on="season").dropna()
    both = both.sort_values("season")
    years = both["season"].to_numpy(dtype=float)
    x, y = both[area_col].to_numpy(), both[gauge_col].to_numpy()

    r_detrended = float(stats.pearsonr(_detrend(x, years), _detrend(y, years))[0])
    consecutive = np.diff(years) == 1
    dx, dy = np.diff(x)[consecutive], np.diff(y)[consecutive]
    ci = _fisher_ci(r_detrended, len(both))
    return {
        "n": len(both),
        "first_season": int(years[0]),
        "last_season": int(years[-1]),
        "r_levels": float(stats.pearsonr(x, y)[0]),
        "rho_levels": float(stats.spearmanr(x, y)[0]),
        "r_detrended": r_detrended,
        "r_detrended_ci_low": ci[0],
        "r_detrended_ci_high": ci[1],
        "r_first_diff": float(stats.pearsonr(dx, dy)[0]) if len(dx) > 2 else float("nan"),
    }


def waterlevel_table(level1: pd.DataFrame, gauges: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Một dòng cho mỗi (trạm, cặp chỉ số)."""
    area = season_summary(level1)
    rows = []
    for station, gauge in gauges.items():
        for area_col, gauge_col in PAIRS:
            rows.append({"station": station, "area_metric": area_col, "gauge_metric": gauge_col,
                         **compare_to_gauge(area, gauge, area_col, gauge_col)})
    return pd.DataFrame(rows)


# ---------- Độ nhạy theo các ảnh bị gắn cờ ----------

def make_variants(level1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Các phiên bản của bảng Level 1: mặc định, bỏ hàng nội suy, bỏ bản sao nghi vấn,
    hoặc chỉ giữ các mùa không có ảnh nào ở lưới 500 m."""
    coarse_seasons = level1.loc[level1["grid_500m"], "season"].unique()
    return {
        "default": level1,
        "drop_imputed": level1[~level1["imputed"]],
        "drop_suspected_copies": level1[~level1["duplicate"]],
        "only_232m_seasons": level1[~level1["season"].isin(coarse_seasons)],
    }


def sensitivity_table(level1: pd.DataFrame, gauge: pd.DataFrame, gauge_col: str) -> pd.DataFrame:
    rows = []
    for name, frame in make_variants(level1).items():
        peaks = season_summary(frame)
        slope = np.polyfit(peaks["season"], peaks["peak_km2"], 1)[0]
        vs_gauge = compare_to_gauge(peaks, gauge, "peak_km2", gauge_col)
        rows.append({
            "variant": name,
            "n_seasons": len(peaks),
            "peak_slope_km2_per_year": slope,
            "n_overlap_with_gauge": vs_gauge["n"],
            "r_levels": vs_gauge["r_levels"],
            "r_detrended": vs_gauge["r_detrended"],
            "r_first_diff": vs_gauge["r_first_diff"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if not GAUGE_ZIP.exists():
        print(f"{GAUGE_ZIP.relative_to(REPO_ROOT)} not found; keeping the existing waterlevel_validation.csv "
              "and data_sensitivity.csv (see data/raw/README.md to download the gauge data)")
        return
    level1 = load_level1(load_config("mekong"))
    gauges = {station: read_gauge_levels(GAUGE_ZIP, sheet) for station, sheet in GAUGE_SHEETS.items()}
    wl = waterlevel_table(level1, gauges).round(3)
    sens = sensitivity_table(level1, gauges["TanChau"], "Max. WL (m)").round(3)
    TABLES.mkdir(parents=True, exist_ok=True)
    wl.to_csv(TABLES / "waterlevel_validation.csv", index=False)
    sens.to_csv(TABLES / "data_sensitivity.csv", index=False)
    print(wl.to_string(index=False), "\n")
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
