"""Loads UCI 'Beijing Multi-Site Air-Quality Data' (12 stations, hourly, 2013-03-01..2017-02-28) and prepares arrays.
DATA: https://archive.ics.uci.edu/dataset/501  (DOI 10.24432/C5RK5G, CC BY 4.0). Pass --data_dir with the extracted CSVs,
or call download() when the machine has internet access."""
import os, glob, io, zipfile, urllib.request, numpy as np, pandas as pd

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
STATIONS = ["Aotizhongxin","Changping","Dingling","Dongsi","Guanyuan","Gucheng","Huairou","Nongzhanguan","Shunyi","Tiantan","Wanliu","Wanshouxigong"]
# Official station coordinates (lat, lon) from the Beijing monitoring-station list supplied by the author (Beijing_AirQuality_Stations_en.xlsx);
# the dataset's "Changping" station corresponds to "pingchang_aq" in that list.
COORDS = {"Aotizhongxin":(39.982,116.397),"Changping":(40.217,116.230),"Dingling":(40.292,116.220),"Dongsi":(39.929,116.417),
          "Guanyuan":(39.929,116.339),"Gucheng":(39.914,116.184),"Huairou":(40.328,116.628),"Nongzhanguan":(39.937,116.461),
          "Shunyi":(40.127,116.655),"Tiantan":(39.886,116.407),"Wanliu":(39.987,116.287),"Wanshouxigong":(39.878,116.352)}
WD = {"N":0,"NNE":22.5,"NE":45,"ENE":67.5,"E":90,"ESE":112.5,"SE":135,"SSE":157.5,"S":180,"SSW":202.5,"SW":225,"WSW":247.5,"W":270,"WNW":292.5,"NW":315,"NNW":337.5}
SPECIES = ["PM2.5", "NO2"]

def download(dest):
    os.makedirs(dest, exist_ok=True); data = urllib.request.urlopen(URL, timeout=120).read()
    def extract(b):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for n in z.namelist():
                raw = z.read(n)
                if n.lower().endswith(".zip"): extract(raw)
                elif n.lower().endswith(".csv"): open(os.path.join(dest, os.path.basename(n)), "wb").write(raw)
    extract(data); return dest

def load(data_dir, cache="beijing_cache.npz"):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return {k: z[k] for k in z.files}
    series = {}
    for st in STATIONS:
        f = [p for p in glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True) if st in os.path.basename(p)]
        if not f: raise FileNotFoundError(f"CSV for station {st} not found under {data_dir}")
        df = pd.read_csv(f[0]); df["t"] = pd.to_datetime(df[["year","month","day","hour"]]); series[st] = df.set_index("t")
    idx = series[STATIONS[0]].index
    for st in STATIONS: assert series[st].index.equals(idx), "stations must share the hourly index"
    def arr(col): return np.stack([series[s][col].astype(float).interpolate(limit_direction="both", limit=48).ffill().bfill().values for s in STATIONS], 1)
    C = np.stack([arr("PM2.5"), arr("NO2")], -1)                         # [T,12,2] ug/m3
    wd = np.stack([series[s]["wd"].map(WD).astype(float).interpolate(limit_direction="both", limit=48).ffill().bfill().values for s in STATIONS], 1)
    ws = arr("WSPM"); temp = arr("TEMP")
    u = -ws * np.sin(np.deg2rad(wd)); v = -ws * np.cos(np.deg2rad(wd))   # wd = direction the wind blows FROM
    miss = {s: float(series[s][["PM2.5","NO2","WSPM","wd"]].isna().mean().mean()) for s in STATIONS}
    out = dict(C=C.astype(np.float32), u=u.astype(np.float32), v=v.astype(np.float32), temp=temp.astype(np.float32),
               hour=idx.hour.values, time=idx.values.astype("datetime64[h]").astype(str), missing=np.array(list(miss.values())))
    np.savez(cache, **out); return out

def graph(k=3):
    lat = np.array([COORDS[s][0] for s in STATIONS]); lon = np.array([COORDS[s][1] for s in STATIONS])
    y = (lat[:, None] - lat[None, :]) * 111_000.0; x = (lon[:, None] - lon[None, :]) * 111_000.0 * np.cos(np.deg2rad(lat.mean()))
    dx, dy = -x, -y                        # vector from i to j = (pos_j - pos_i)
    d = np.hypot(dx, dy); np.fill_diagonal(d, np.inf)
    A = np.zeros((12, 12), bool)
    for i in range(12): A[i, np.argsort(d[i])[:k]] = True
    A = A | A.T
    ex = np.where(A, dx / np.where(np.isfinite(d), d, 1), 0.0); ey = np.where(A, dy / np.where(np.isfinite(d), d, 1), 0.0)
    return dict(A=A, d=np.where(A, d, np.inf), ex=ex, ey=ey, lat=lat, lon=lon)
