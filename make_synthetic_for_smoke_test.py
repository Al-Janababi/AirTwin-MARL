"""SYNTHETIC STAND-IN with the same schema as the UCI Beijing CSVs. ONLY for checking that the code runs. NEVER report results from it."""
import numpy as np, pandas as pd, os, sys
from data import STATIONS
def make(out, hours=24 * 400, seed=0):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
    t = pd.date_range("2013-03-01", periods=hours, freq="h"); wd = list(__import__("data").WD)
    base = 60 + 30 * np.sin(np.arange(hours) / 24 * 2 * np.pi / 365 * 24)
    for k, st in enumerate(STATIONS):
        pm = np.abs(base + rng.normal(0, 25, hours) + 10 * np.sin(np.arange(hours) * 2 * np.pi / 24 + k))
        df = pd.DataFrame(dict(No=np.arange(hours), year=t.year, month=t.month, day=t.day, hour=t.hour, **{"PM2.5": pm, "PM10": pm * 1.3, "SO2": 10.0, "NO2": pm * .6 + rng.normal(0, 8, hours).clip(-20), "CO": 900.0, "O3": 40.0,
              "TEMP": 12 + 12 * np.sin(np.arange(hours) / 24 * 2 * np.pi / 365), "PRES": 1010.0, "DEWP": 0.0, "RAIN": 0.0,
              "wd": rng.choice(wd, hours), "WSPM": np.abs(rng.normal(2, 1.2, hours)), "station": st}))
        df.loc[rng.choice(hours, 200), "PM2.5"] = np.nan
        df.to_csv(os.path.join(out, f"PRSA_Data_{st}_20130301-20170228.csv"), index=False)
if __name__ == "__main__": make(sys.argv[1] if len(sys.argv) > 1 else "synthetic_csv")
