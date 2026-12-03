import numpy as np
import pandas as pd

STATIONS = ["Dinajpur", "Rangpur", "Rajshahi", "Bogra", "Ishurdi", "Mymensingh", "Jessore", "Faridpur", "Chuadanga", "Tangail"]
UNSEEN = ["Chuadanga", "Tangail"]
TRANSPLANT = ["07-15", "08-01", "08-15"]
YEARS = range(2000, 2024)
TRAIN, VAL, TEST = range(2000, 2012), range(2012, 2016), [2016, 2017, 2018, 2019, 2021, 2022, 2023]

FIELD_DAYS = 110
PERC = 4.0
SOILS = {"low": 2.0, "medium": 4.0, "high": 6.0}  # seepage+percolation classes (Dastane, 1967)
HMAX = 150.0
DRY_DAYS = 5
TGT_MAIN, TGT_PI = 50.0, 30.0
PI_DAT, MILK_DAT = 45, 90
STOP_DAT = FIELD_DAYS - 14
H = 7


def kc_curve(n=FIELD_DAYS):
    L = [22, 22, 44, 22]
    k = np.empty(n)
    for d in range(n):
        if d < L[0]:
            k[d] = 1.05
        elif d < L[0] + L[1]:
            k[d] = 1.05 + 0.15 * (d - L[0]) / L[1]
        elif d < L[0] + L[1] + L[2]:
            k[d] = 1.20
        else:
            k[d] = 1.20 - 0.60 * (d - sum(L[:3])) / L[3]
    return k


KC = kc_curve()


def step(state, dat, rain, et0, perc=PERC):
    # one day of the paddy water balance; returns new state, irrigation (mm), runoff (mm)
    h, deficit, dry = state
    water = rain
    if deficit > 0:
        fill = min(water, deficit)
        deficit -= fill
        water -= fill
    h += water
    h -= KC[dat - 1] * et0 + (perc if h > 0 else 0.0)
    if h < 0:
        deficit += -h
        h = 0.0
    runoff = max(h - HMAX, 0.0)
    h = min(h, HMAX)
    dry = dry + 1 if h == 0 else 0

    irr = 0.0
    if dat <= STOP_DAT:
        if dat <= 10:
            need, target = h == 0, TGT_MAIN
        elif dat < PI_DAT or dat > MILK_DAT:
            need, target = dry >= DRY_DAYS, TGT_MAIN
        else:
            need, target = h == 0, TGT_PI
        if need:
            irr = target - h + deficit
            h, deficit, dry = target, 0.0, 0
    return (h, deficit, dry), irr, runoff


def simulate_season(rain, et0, perc=PERC):
    state = (50.0, 0.0, 0)
    rows = []
    for d in range(FIELD_DAYS):
        dat = d + 1
        start = state
        state, irr, ro = step(state, dat, rain[d], et0[d], perc)
        rows.append((dat, *start, irr, ro))
    return pd.DataFrame(rows, columns=["dat", "h0", "deficit0", "dry0", "irr", "runoff"])


def project(state, dat0, rain, et0, perc=PERC):
    # run the same rules forward from a known state with any weather sequence (forecast, climatology, ...)
    irr = np.zeros(len(rain))
    for i in range(len(rain)):
        dat = dat0 + i
        if dat > FIELD_DAYS:
            break
        state, irr[i], _ = step(state, dat, rain[i], et0[i], perc)
    return irr


def load_bmd(et0_csv, rain_dir):
    et = pd.read_csv(et0_csv)
    et["date"] = pd.to_datetime(dict(year=et.Date_year, month=et.Date_month, day=et.Date_day))
    et = et.drop_duplicates(["Station_name", "date"]).rename(columns={"Station_name": "station"})
    et = et[et.station.isin(STATIONS)][["station", "date", "et0"]]
    rain = []
    for s in STATIONS:
        r = pd.read_csv(f"{rain_dir}/{s}.csv")
        r["date"] = pd.to_datetime(dict(year=r.Year, month=r.Month, day=r.Day))
        r["station"] = s
        rain.append(r[["station", "date", "Rainfall"]].rename(columns={"Rainfall": "rain"}))
    df = et.merge(pd.concat(rain), on=["station", "date"])
    return df[df.date.dt.year.between(YEARS[0], YEARS[-1])].sort_values(["station", "date"]).reset_index(drop=True)


def build_labels(wx):
    out = []
    for s in STATIONS:
        g = wx[wx.station == s].set_index("date")
        g = g.reindex(pd.date_range(g.index.min(), g.index.max()))
        for y in YEARS:
            for tp in TRANSPLANT:
                start = pd.Timestamp(f"{y}-{tp}")
                w = g.loc[start:start + pd.Timedelta(days=FIELD_DAYS + H - 1)]
                if len(w) < FIELD_DAYS + H or w[["rain", "et0"]].isna().any().any():
                    continue
                for soil, perc in SOILS.items():
                    sim = simulate_season(w.rain.values[:FIELD_DAYS], w.et0.values[:FIELD_DAYS], perc)
                    sim["date"] = w.index[:FIELD_DAYS]
                    irr = np.r_[sim.irr.values, np.zeros(H)]
                    sim["y_need"] = [int(irr[i:i + H].sum() > 0) for i in range(FIELD_DAYS)]
                    sim["y_mm"] = [irr[i:i + H].sum() for i in range(FIELD_DAYS)]
                    for k in range(H):
                        sim[f"irr_d{k + 1}"] = irr[k:k + FIELD_DAYS]
                    sim["station"], sim["year"], sim["transplant"], sim["soil"], sim["perc"] = s, y, tp, soil, perc
                    out.append(sim[sim.dat <= STOP_DAT])
    lab = pd.concat(out, ignore_index=True)
    unseen = lab.station.isin(UNSEEN)
    lab["split"] = np.select(
        [unseen & lab.year.isin(TEST), unseen, lab.year.isin(TRAIN), lab.year.isin(VAL), lab.year.isin(TEST)],
        ["unseen_station", "unused", "train", "val", "test"], "unused")
    return lab
