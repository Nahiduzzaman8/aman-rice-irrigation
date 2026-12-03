"""Compare the AWD water-balance irrigation with BRRI CROPWAT net irrigation
requirement for BRRI dhan49 (Yesmin et al., 2021, Bangladesh Rice Journal 25(2): 11-20).

Usage:
    python cropwat_check.py <ET0 csv> <rain station folder>

The two inputs are the extracted Mendeley datasets that the main notebook
downloads (ET0: xbb2g3snnb, ET0_PET_SolarRadiation_1961-2023_v1.csv;
rain: tbrhznpwg9, the "Station Wise Data" folder).
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import labels_core10 as lc

et0_csv, rain_dir = sys.argv[1], sys.argv[2]

# CROPWAT net irrigation requirement (mm), Yesmin et al. (2021)
Y = pd.DataFrame([("Ishurdi", "07-15", 65.3), ("Ishurdi", "08-01", 130), ("Ishurdi", "08-15", 199.7),
    ("Jessore", "07-15", 0), ("Jessore", "08-01", 63), ("Jessore", "08-15", 132.6),
    ("Bogra", "07-15", 0), ("Bogra", "08-01", 0), ("Bogra", "08-15", 61),
    ("Rangpur", "07-15", 0), ("Rangpur", "08-01", 0), ("Rangpur", "08-15", 60.1),
    ("Rajshahi", "07-15", 0), ("Rajshahi", "08-01", 65), ("Rajshahi", "08-15", 129.7),
    ("Dinajpur", "07-15", 0), ("Dinajpur", "08-01", 0), ("Dinajpur", "08-15", 62),
    ("Mymensingh", "07-15", 0), ("Mymensingh", "08-01", 0), ("Mymensingh", "08-15", 62)],
    columns=["station", "transplant", "nir_cropwat"])

# season totals of the real-weather labels, 2000-2015
lc.YEARS = range(2000, 2024)
L = lc.build_labels(lc.load_bmd(et0_csv, rain_dir))
seas = L.groupby(["station", "year", "transplant", "soil"]).irr.sum().reset_index()
ours = seas[seas.year <= 2015].groupby(["station", "transplant", "soil"]).irr.agg(["mean", "median"]).reset_index()

# normal-weather run, like CROPWAT: mean daily rain and ET0 per day of year, 1981-2015, 10-day smoothing
lc.YEARS = range(1981, 2024)
wx = lc.load_bmd(et0_csv, rain_dir)
w = wx[wx.date.dt.year.between(1981, 2015)].copy()
w["doy"] = w.date.dt.dayofyear
norm = w.groupby(["station", "doy"])[["rain", "et0"]].mean()
norm = norm.groupby(level=0, group_keys=False).apply(lambda x: x.rolling(10, center=True, min_periods=1).mean())
rows = []
for s in Y.station.unique():
    for tp in lc.TRANSPLANT:
        d0 = pd.Timestamp(f"2001-{tp}").dayofyear
        nn = norm.loc[s].reindex(range(d0, d0 + lc.FIELD_DAYS))
        for soil, perc in lc.SOILS.items():
            rows.append(dict(station=s, transplant=tp, soil=soil,
                             normal_irr=lc.simulate_season(nn.rain.values, nn.et0.values, perc).irr.sum()))
C = Y.merge(ours, on=["station", "transplant"]).merge(pd.DataFrame(rows), on=["station", "transplant", "soil"])
C.to_csv("cropwat_comparison.csv", index=False)

z = C[C.soil == "medium"]
agree = (z.normal_irr > 0) == (z.nir_cropwat > 0)
print("need / no-need agreement:", agree.sum(), "of", len(z))
print("normal-weather vs CROPWAT: Pearson %.2f, MAE %.0f mm"
      % (pearsonr(z.normal_irr, z.nir_cropwat)[0], np.abs(z.normal_irr - z.nir_cropwat).mean()))
print("real seasons / normal-weather season:", round(z["mean"].sum() / max(z.normal_irr.sum(), 1), 2))
