"""Test kiểm chứng dữ liệu: đối chiếu mực nước và độ nhạy theo ảnh bị gắn cờ."""
import numpy as np
import pandas as pd
import pytest

from anomar1_data import REPO_ROOT, TABLES
from anomar1_validation import VARIANTS, compare_to_gauge, make_variants, season_summary, sensitivity_table


def test_season_summary_takes_peak_and_mean_per_season():
    level1 = pd.DataFrame({"season": [2000, 2000, 2000, 2001, 2001, 2001],
                           "target_km2": [1.0, 5.0, 3.0, 2.0, 2.0, 8.0]})
    out = season_summary(level1).set_index("season")
    assert out.loc[2000, "peak_km2"] == 5.0
    assert out.loc[2000, "mean_km2"] == pytest.approx(3.0)
    assert out.loc[2001, "peak_km2"] == 8.0


def test_shared_noise_survives_detrending():
    rng = np.random.default_rng(0)
    years = np.arange(2000, 2020)
    noise = rng.normal(size=years.size)
    area = pd.DataFrame({"season": years, "peak_km2": -300 * (years - 2000) + 1000 * noise})
    gauge = pd.DataFrame({"season": years, "level": -0.1 * (years - 2000) + 0.5 * noise})
    res = compare_to_gauge(area, gauge, "peak_km2", "level")
    assert res["n"] == 20
    assert res["r_levels"] > 0.9 and res["r_detrended"] > 0.9 and res["r_first_diff"] > 0.9


def test_shared_trend_only_is_exposed_by_detrending():
    rng = np.random.default_rng(1)
    years = np.arange(2000, 2020)
    area = pd.DataFrame({"season": years, "peak_km2": -300 * (years - 2000) + 150 * rng.normal(size=20)})
    gauge = pd.DataFrame({"season": years, "level": -0.1 * (years - 2000) + 0.05 * rng.normal(size=20)})
    res = compare_to_gauge(area, gauge, "peak_km2", "level")
    assert res["r_levels"] > 0.9
    assert abs(res["r_detrended"]) < 0.6


def test_only_overlapping_seasons_are_used():
    area = pd.DataFrame({"season": [2000, 2001, 2002, 2003], "peak_km2": [1.0, 2.0, 3.0, 4.5]})
    gauge = pd.DataFrame({"season": [2001, 2002, 2003, 2004], "level": [2.0, 3.0, 4.0, 9.0]})
    res = compare_to_gauge(area, gauge, "peak_km2", "level")
    assert res["n"] == 3
    assert (res["first_season"], res["last_season"]) == (2001, 2003)


def synthetic_level1():
    rows = []
    for season, peak in {2000: 10.0, 2001: 20.0, 2002: 30.0, 2003: 40.0}.items():
        for step in (1, 2, 3):
            rows.append({"season": season, "step": step, "target_km2": peak if step == 2 else 1.0,
                         "imputed": False, "duplicate": False, "grid_500m": False})
    df = pd.DataFrame(rows)
    df.loc[(df.season == 2001) & (df.step == 2), "duplicate"] = True  # đỉnh 2001 là bản sao
    df.loc[(df.season == 2003) & (df.step == 2), "imputed"] = True    # đỉnh 2003 là nội suy
    df.loc[df.season == 2002, "grid_500m"] = True                      # 2002 ở lưới 500 m
    return df


def test_variants_drop_exactly_what_they_name():
    variants = make_variants(synthetic_level1())
    assert set(variants) == set(VARIANTS)
    assert len(variants["default"]) == 12
    assert not variants["drop_imputed"]["imputed"].any() and len(variants["drop_imputed"]) == 11
    assert not variants["drop_suspected_copies"]["duplicate"].any()
    assert sorted(variants["only_232m_seasons"]["season"].unique()) == [2000, 2001, 2003]


def test_sensitivity_table_has_one_row_per_variant_with_known_peak_slope():
    gauge = pd.DataFrame({"season": [2000, 2001, 2002, 2003], "Max. WL (m)": [1.0, 2.0, 3.0, 4.0]})
    table = sensitivity_table(synthetic_level1(), gauge, "Max. WL (m)").set_index("variant")
    assert list(table.index) == list(VARIANTS)
    assert table.loc["default", "peak_slope_km2_per_year"] == pytest.approx(10.0)
    assert table.loc["default", "n_seasons"] == 4
    assert table.loc["only_232m_seasons", "n_seasons"] == 3


def test_saved_sensitivity_table_matches_current_data_where_no_gauge_is_needed():
    """Bảng đã lưu (cần dữ liệu trạm) phải khớp dữ liệu hiện tại ở các cột không cần trạm."""
    saved = pd.read_csv(TABLES / "data_sensitivity.csv").set_index("variant")
    level1 = pd.read_csv(REPO_ROOT / "data" / "processed" / "level1_series.csv")
    for name, frame in make_variants(level1).items():
        peaks = season_summary(frame)
        slope = np.polyfit(peaks["season"], peaks["peak_km2"], 1)[0]
        assert saved.loc[name, "n_seasons"] == len(peaks)
        assert saved.loc[name, "peak_slope_km2_per_year"] == pytest.approx(slope, abs=1e-3)
