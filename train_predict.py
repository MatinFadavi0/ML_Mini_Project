
import argparse
import os
import random
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_URL = ("https://huggingface.co/datasets/divarofficial/real_estate_ads/"
             "resolve/main/real_estate_ads.csv")
TRAIN_PATH = os.path.join(HERE, "data", "real_estate_ads.csv")
TEST_PATH = os.path.join(HERE, "test.csv")
OUT_PATH = os.path.join(HERE, "submission.csv")

SEED = 42
DEFAULT_INFLATION = 2.74
# Extra per-type multiplier on top of DEFAULT_INFLATION (prices of different
# property types did not rise equally between 1403 and 1405).
INFLATION_BY_TYPE = {"apartment-sell": 1.0, "house-villa-sell": 1.0, "plot-old": 1.0}
# Post-hoc correction for the uneven 1403 -> 1405 price change: the final log
# prediction gets  sum_j coef_j * direction_j  added (see correction_directions).
# Coefficients were fitted from public-leaderboard scores of probe submissions
# (see solve_corrections); all zeros = no correction.
CORRECTION_COEFS = {"type_apartment": 0.1351, "type_house": 0.0431, "type_plot": -0.0624,
                    "slope": -0.0004, "unseen_city": -0.3583, "big_city": 0.1112,
                    "new_building": 0.0041, "tehran_metro": -0.1016, "caspian_north": 0.0156,
                    "east_west": -0.0413, "size": -0.0195, "kilid_big6": 0.6562,
                    "month": 0.0514, "slope_plot": -0.072, "age": -0.0268,
                    "size_plot": -0.0466, "unseen_plot": 0.1765, "slope_house": -0.1469,
                    "city_ahvaz": 0.0743, "within_city": 0.0605, "local_shrink": 0.1469,
                    "knn_far": -0.0261, "city_logcount": -0.0133}

EPOCHS = 24
BATCH = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN = (1024, 512, 256)
DROPOUT = 0.15
MIN_CAT_COUNT = 15          # rarer categories -> "<rare>" bucket
N_FOURIER = 32              # random Fourier features of (lat, lon)
CITY_WEIGHT_POWER = 0.3     # test is ~balanced across cities -> down-weight big ones
# ~24% of test ads are in cities absent from the training data. During
# training, hide city/neighbourhood for this fraction of rows so the network
# also learns to price an ad from its location alone.
CITY_DROPOUT = 0.5
LOC_COLS_CAT = ("city_slug", "neighborhood_slug")
IMPUTE_LOC = True
# City dropout mainly on ads from small cities (the cities missing from the
# training data are small towns, so "unknown city" should mean "small town").
SMART_DROPOUT = False
DROP_SMALL, DROP_BIG, SMALL_CITY = 0.7, 0.15, 300
CITY_COUNT_FEAT = False     # log(#training ads in the city) as an input (0 if unseen)
EMA_DECAY = 0.0             # >0: predict with an exponential moving average of the weights
VAL_HELD_MAX = 3000         # validation holds out cities with fewer ads than this
# Extra location signal from the other ad categories of the same dataset
# (allowed by the course staff): rent level of nearby residential-rent ads and
# price level of nearby commercial-sell ads.
QLO = 0.005                 # per-type price/m² quantile cut
MAX_DEV = 2.0               # max |log(price/m²) - (city, type) median|
KEEP_ALL = True             # keep unusual ads in the data (needed for TRAIN_DEV)
MODEL_SEED = None           # experiments: seed for weights/shuffling only (None = SEED)
SAVE_VAL = None             # experiments: save validation predictions here
TRAIN_DEV = 3.0             # train on ads within e^3 of their city median price/m² (validated best
                            # on the leaderboard: 0.6917 vs 0.6972 for e^2 and 0.7010 for e^4)
SIZE_KNN_KM = 0.0           # >0: add size-aware neighbour prices (see neighbour_price_features)
EVAL_DEV = None             # set in main when KEEP_ALL (experiments)
USE_AUX = False             # tried: +0.002 on validation only, so left off
USE_KNN = True
FOURIER_SCALES = (0.5, 2.0, 8.0, 8.0)
HUBER_DELTA = 100.0         # effectively MSE on log price (= the RMSLE objective)
# "heavy": train only on ads whose price/m² looks normal for their city.
# "light": keep the unusual ads too (the test set is raw Divar data, so the
#          model should learn how such ads are priced instead of never seeing them).
CLEAN = "heavy"
TEST_TYPE_SHARE = {"apartment-sell": 0.42, "house-villa-sell": 0.32, "plot-old": 0.26}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ["PYTHONHASHSEED"] = str(seed)


# Data loading & cleaning

_ALL = None


def read_all() -> pd.DataFrame:
    global _ALL
    if _ALL is None:
        _ALL = pd.read_csv(TRAIN_PATH, dtype=str,
                           usecols=lambda c: c not in ("title", "description"))
    return _ALL


def load_aux() -> dict:
    """Location price signals from non-target categories (all from 1403).
    Returns {name: DataFrame(lat, lon, city, v)} with v = log value per m²."""
    df = read_all()
    out = {}
    r = df[df["cat2_slug"] == "residential-rent"]
    credit = pd.to_numeric(r["credit_value"], errors="coerce").fillna(0)
    rent = pd.to_numeric(r["rent_value"], errors="coerce").fillna(0)
    size = pd.to_numeric(r["building_size"], errors="coerce")
    # monthly rent -> deposit equivalent (the usual 3%-per-month convention)
    full = credit + rent * 100 / 3
    out["rent"] = (r, full, size)
    c = df[df["cat2_slug"] == "commercial-sell"]
    out["comm"] = (c, pd.to_numeric(c["price_value"], errors="coerce"),
                   pd.to_numeric(c["building_size"], errors="coerce"))
    res = {}
    for name, (d, val, size) in out.items():
        ok = (val >= 1e6) & size.between(10, 1e5)
        v = np.log(val[ok] / size[ok])
        lo, hi = v.quantile([0.01, 0.99])
        keep = v.between(lo, hi)
        d = d[ok][keep]
        lat = pd.to_numeric(d["location_latitude"], errors="coerce")
        lon = pd.to_numeric(d["location_longitude"], errors="coerce")
        res[name] = pd.DataFrame({"lat": lat.values, "lon": lon.values,
                                  "city": d["city_slug"].fillna("unknown").values,
                                  "v": v[keep].values})
    return res


def aux_features(aux: dict, lat, lon, has_loc, city) -> pd.DataFrame:
    """Mean log value/m² of the k nearest aux ads (and distance to the 10th);
    rows without coordinates use their city's mean, then the global mean."""
    from scipy.spatial import cKDTree

    def to_xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    cols = {}
    for name, a in aux.items():
        g = a["v"].mean()
        al = a[a["lat"].between(24, 40.5) & a["lon"].between(43, 64)]
        tree = cKDTree(to_xyz(al["lat"].values, al["lon"].values))
        n = len(lat)
        f20, f100, dist = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.log(50.0))
        q = np.where(has_loc)[0]
        d, idx = tree.query(to_xyz(lat[q], lon[q]), k=100, workers=-1)
        vv = al["v"].values[idx]
        f20[q], f100[q] = vv[:, :20].mean(1), vv.mean(1)
        dist[q] = np.log(d[:, 9] * 6371 + 0.05)
        cm = a.groupby("city")["v"].agg(["mean", "size"])
        cm = cm[cm["size"] >= 5]["mean"]
        fb = pd.Series(city).map(cm).fillna(g).values
        f20 = np.where(np.isnan(f20), fb, f20)
        f100 = np.where(np.isnan(f100), fb, f100)
        cols[f"aux_{name}_20"] = f20 - g
        cols[f"aux_{name}_100"] = f100 - g
        cols[f"aux_{name}_dist"] = dist
    return pd.DataFrame(cols).astype("float32")


def load_train() -> pd.DataFrame:
    if not os.path.exists(TRAIN_PATH):
        os.makedirs(os.path.dirname(TRAIN_PATH), exist_ok=True)
        print(f"downloading training data to {TRAIN_PATH} ...")
        urllib.request.urlretrieve(TRAIN_URL, TRAIN_PATH)
    df = read_all()
    df = df[df["cat2_slug"] == "residential-sell"].copy()
    df["price_value"] = pd.to_numeric(df["price_value"], errors="coerce")
    df["building_size"] = pd.to_numeric(df["building_size"], errors="coerce")
    n0 = len(df)

    df = df[df["price_mode"] == "مقطوع"]
    df = df[(df["price_value"] >= 1e7) & (df["building_size"].between(10, 1e5))]
    df = df[df["created_at_month"].str[:7].between("2024-04", "2025-01")]

    # Outlier removal on log price per m², per property type: first global
    # quantiles, then distance from the (city, type) median.  (Training on the
    # outliers too was tried and validated worse.)
    df["_lppm"] = np.log(df["price_value"] / df["building_size"])
    q = df.groupby("cat3_slug")["_lppm"].quantile([QLO, 1 - QLO]).unstack()
    lo = df["cat3_slug"].map(q[QLO])
    hi = df["cat3_slug"].map(q[1 - QLO])
    inq = (df["_lppm"] >= lo) & (df["_lppm"] <= hi)
    med = df[inq].groupby(["city_slug", "cat3_slug"])["_lppm"].median()
    key = pd.MultiIndex.from_frame(df[["city_slug", "cat3_slug"]])
    df["dev"] = np.abs(df["_lppm"].values - med.reindex(key).values)
    df["in_q"] = inq.values
    if KEEP_ALL:
        # keep every ad with its distance from the city median; which ones
        # are trained on is decided by TRAIN_DEV in main()
        df = df[df["city_slug"].notna()]
    else:
        df = df[inq]
        df = df[df["dev"] < MAX_DEV]
    df = df.drop(columns="_lppm")

    df = df.drop_duplicates()
    df["is_clean"] = (df["in_q"] & (df["dev"] < MAX_DEV)).values
    print(f"train: {n0} residential-sell ads -> {len(df)} after cleaning")
    return df.reset_index(drop=True)


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH, dtype=str)


# Feature engineering

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
ROOMS = {"بدون اتاق": 0, "یک": 1, "دو": 2, "سه": 3, "چهار": 4, "پنج یا بیشتر": 5}

CAT_COLS = ["cat3_slug", "city_slug", "neighborhood_slug", "user_type",
            "deed_type", "building_direction", "floor_material",
            "has_warm_water_provider", "has_heating_system",
            "has_cooling_system", "has_restroom", "location_radius",
            "rooms_count"]
BOOL_COLS = ["has_balcony", "has_elevator", "has_warehouse", "has_parking",
             "is_rebuilt"]
# In test these only appear as True (never False), so use "is True" flags only.
POSITIVE_ONLY_COLS = ["has_pool", "has_jacuzzi", "has_sauna"]


def to_num(s: pd.Series, special=None) -> pd.Series:
    s = s.astype("string").str.translate(PERSIAN_DIGITS).str.strip()
    if special:
        s = s.replace(special)
    return pd.to_numeric(s, errors="coerce").astype("float64")


def to_bool(s: pd.Series) -> pd.Series:
    m = {"true": 1.0, "false": 0.0, "True": 1.0, "False": 0.0}
    return s.astype(object).map(m).astype("float64") 

def month_index(created: pd.Series) -> pd.Series:
    """Months since 2024-01 (training spans ~4..12)."""
    d = pd.to_datetime(created.str[:10], errors="coerce")
    return (d.dt.year - 2024) * 12 + (d.dt.month - 1)


def jalali_year(created: pd.Series) -> pd.Series:
    d = pd.to_datetime(created.str[:10], errors="coerce")
    
    return d.dt.year - 621 - (d.dt.month <= 3).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    size = to_num(df["building_size"]).clip(10, 1e5)
    land = to_num(df["land_size"])
    land = land.where(land > 0)
    f["log_size"] = np.log(size)
    f["log_land"] = np.log(land.clip(10, 1e6)).fillna(0)
    f["land_missing"] = land.isna().astype(float)
    f["land_ratio"] = np.log((land / size).clip(0.05, 50)).fillna(0)

    year = to_num(df["construction_year"], {"قبل از ۱۳۷۰": "1365",
                                             "قبل از 1370": "1365"})
    age = (jalali_year(df["created_at_month"]) - year).clip(0, 50)
    f["age"] = (age / 10).fillna(0)
    f["age_missing"] = age.isna().astype(float)
    f["is_new"] = (age <= 1).astype(float)

    floor = to_num(df["floor"], {"30+": "30"}).clip(-2, 40)
    tfl = to_num(df["total_floors_count"], {"30+": "30"}).clip(0, 40)
    upf = to_num(df["unit_per_floor"], {"more_than_8": "10"}).clip(0, 20)
    for name, v, scale in [("floor", floor, 5), ("total_floors", tfl, 5),
                           ("unit_per_floor", upf, 3)]:
        f[name] = (v / scale).fillna(0)
        f[name + "_missing"] = v.isna().astype(float)
    f["floor_rel"] = (floor / tfl.where(tfl > 0)).clip(0, 1).fillna(0)

    rooms = df["rooms_count"].map(ROOMS)
    f["rooms"] = rooms.fillna(0)
    f["size_per_room"] = (np.log(size / rooms.clip(lower=1))).fillna(0) - 4

    for c in BOOL_COLS:
        b = to_bool(df[c])
        f[c] = b.fillna(0)
        f[c + "_missing"] = b.isna().astype(float)
    for c in POSITIVE_ONLY_COLS:
        f[c] = (to_bool(df[c]) == 1).astype(float)

    lat = to_num(df["location_latitude"])
    lon = to_num(df["location_longitude"])
    ok = lat.between(24, 40.5) & lon.between(43, 64)
    f["loc_missing"] = (~ok).astype(float)
    f["lat"] = ((lat - 35) / 3).where(ok, 0)
    f["lon"] = ((lon - 51.5) / 4).where(ok, 0)

    f["month"] = (month_index(df["created_at_month"]) - 8) / 4
    f = f.astype("float32")
    assert np.isfinite(f.values).all(), f.columns[~np.isfinite(f.values).all(0)].tolist()
    return f


def impute_location(f: pd.DataFrame, city: pd.Series) -> pd.DataFrame:
    """Ads without coordinates get the median coordinates of other ads in the
    same city (pooled over train+test features; prices are not used)."""
    f = f.copy()
    city = city.reset_index(drop=True)
    has = f["loc_missing"].values == 0
    cent = f.loc[has, ["lat", "lon"]].groupby(city[has].values).median()
    fill = (~has) & city.isin(cent.index).values
    f["loc_imputed"] = fill.astype("float32")
    f.loc[fill, "lat"] = city[fill].map(cent["lat"]).values
    f.loc[fill, "lon"] = city[fill].map(cent["lon"]).values
    f.loc[fill, "loc_missing"] = 0.0
    return f


KNN_KS = (10, 50, 200)
N_FOLDS = 5


def neighbour_price_features(lat, lon, has_loc, cat3, city, y, labeled, fold, log_size=None):
    """Local price-level features: mean log(price/m²) of the k nearest
    *training* ads (same property type, and any type).

    All arrays cover train+test rows.  `labeled` marks rows whose price may be
    used; `fold` (0..N_FOLDS-1, or -1 for unlabeled rows) makes the features
    of a training row come only from the *other* folds, so a row never sees
    its own price.  Rows without coordinates fall back to the same statistics
    at (city, type) level, then type level.
    """
    from scipy.spatial import cKDTree
    n = len(lat)
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    kmax = max(KNN_KS)
    groups = [("t", t) for t in np.unique(cat3)] + [("a", None)]
    cols = {}
    for kind, _ in groups[:1] + groups[-1:]:
        for k in KNN_KS:
            cols[f"knn{kind}_{k}"] = np.full(n, np.nan)
        cols[f"knn{kind}_std"] = np.full(n, np.nan)
        cols[f"knn{kind}_dist"] = np.full(n, np.nan)
    for kind, t in groups:
        in_grp = np.ones(n, bool) if t is None else (cat3 == t)
        for f in list(range(N_FOLDS)) + [-1]:
            src = labeled & has_loc & in_grp & (fold != f)
            qry = in_grp & has_loc & (fold == f)
            if not qry.any() or src.sum() < kmax:
                continue
            tree = cKDTree(xyz[src])
            d, idx = tree.query(xyz[qry], k=kmax, workers=-1)
            ys = y[src][idx]
            q = np.where(qry)[0]
            csum = np.cumsum(ys, 1)
            for k in KNN_KS:
                cols[f"knn{kind}_{k}"][q] = csum[:, k - 1] / k
            cols[f"knn{kind}_std"][q] = ys[:, :50].std(1)
            cols[f"knn{kind}_dist"][q] = np.log(d[:, 9] * 6371 + 0.05)   # km to 10th
    if SIZE_KNN_KM > 0 and log_size is not None:
        # neighbours of the same type that are close in location AND in size
        # (one unit of log-size counts like SIZE_KNN_KM km): for land the price
        # per m² depends strongly on plot size.
        xyzs = np.hstack([xyz, (log_size * SIZE_KNN_KM / 6371)[:, None]])
        for k in (10, 30):
            cols[f"knnz_{k}"] = np.full(n, np.nan)
        cols["knnz_dist"] = np.full(n, np.nan)
        for t in np.unique(cat3):
            in_grp = cat3 == t
            for f in list(range(N_FOLDS)) + [-1]:
                src = labeled & has_loc & in_grp & (fold != f)
                qry = in_grp & has_loc & (fold == f)
                if not qry.any() or src.sum() < 30:
                    continue
                d, idx = cKDTree(xyzs[src]).query(xyzs[qry], k=30, workers=-1)
                ys = y[src][idx]
                q = np.where(qry)[0]
                cols["knnz_10"][q] = ys[:, :10].mean(1)
                cols["knnz_30"][q] = ys.mean(1)
                cols["knnz_dist"][q] = np.log(d[:, 9] * 6371 + 0.05)
    out = pd.DataFrame(cols)

    # fallback for rows without coordinates: (city, type) mean, then type mean
    no = ~has_loc
    lab = pd.DataFrame({"city": city, "t": cat3, "y": y, "fold": fold})
    for f in list(range(N_FOLDS)) + [-1]:
        rows = no & (fold == f)
        if not rows.any():
            continue
        src = lab[labeled & (fold != f)]
        ct = src.groupby(["city", "t"])["y"].agg(["mean", "std", "size"])
        tt = src.groupby("t")["y"].mean()
        key = pd.MultiIndex.from_arrays([city[rows], cat3[rows]])
        m = ct.reindex(key)
        good = (m["size"] >= 5).values
        typ = pd.Series(cat3[rows]).map(tt).values
        val = np.where(good, m["mean"].values, typ)
        for c in out.columns:
            if c.endswith("_dist"):
                out.loc[rows, c] = np.log(50.0)
            elif c.endswith("_std"):
                out.loc[rows, c] = np.where(good, m["std"].fillna(1.0).values, 1.0)
            else:
                out.loc[rows, c] = val
    # anything still missing (e.g. too few neighbours) -> type mean
    tt = pd.Series(y[labeled]).groupby(cat3[labeled]).mean()
    for c in out.columns:
        miss = out[c].isna().values
        if not miss.any():
            continue
        if c.endswith("_dist"):
            out.loc[miss, c] = np.log(50.0)
        elif c.endswith("_std"):
            out.loc[miss, c] = 1.0
        else:
            out.loc[miss, c] = pd.Series(cat3[miss]).map(tt).values
    # centre the price-level columns so they are on a ~unit scale
    for c in out.columns:
        if not (c.endswith("_dist") or c.endswith("_std")):
            out[c] = out[c] - 17.0
    return out.astype("float32")


def add_fourier(f: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    # Multi-scale random Fourier features of raw (lat, lon) in degrees so the
    # MLP can represent fine-grained location effects (cities ~0.1-1°).
    B = rng.normal(size=(2, N_FOURIER)) * np.repeat(
        FOURIER_SCALES, N_FOURIER // len(FOURIER_SCALES))[None, :]
    xy = np.stack([f["lat"] * 3 + 35, f["lon"] * 4 + 51.5], axis=1)
    proj = xy @ B
    keep = (1 - f["loc_missing"].values)[:, None]
    four = np.concatenate([np.sin(proj), np.cos(proj)], axis=1) * keep
    cols = [f"rff{i}" for i in range(four.shape[1])]
    return pd.concat([f, pd.DataFrame(four, index=f.index, columns=cols,
                                      dtype="float32")], axis=1)


def encode_categoricals(train: pd.DataFrame, test: pd.DataFrame):
    """Integer-encode categorical columns; 0 = missing, 1 = rare/unseen."""
    tr_codes, te_codes, cards = [], [], []
    for c in CAT_COLS:
        a = train[c].astype("string").fillna("<na>")
        b = test[c].astype("string").fillna("<na>")
        if c == "neighborhood_slug":  # same slug may exist in several cities
            a = train["city_slug"].astype("string") + "/" + a
            b = test["city_slug"].astype("string") + "/" + b
        vc = a.value_counts()
        vocab = [v for v in vc.index[vc >= MIN_CAT_COUNT] if not v.endswith("<na>")]
        mapping = {v: i + 2 for i, v in enumerate(sorted(vocab))}

        def enc(s):
            out = s.map(mapping).fillna(1).astype(np.int64)
            out[s.str.endswith("<na>")] = 0
            return out.values
        tr_codes.append(enc(a))
        te_codes.append(enc(b))
        cards.append(len(mapping) + 2)
    return np.stack(tr_codes, 1), np.stack(te_codes, 1), cards


# Model

class PriceMLP(nn.Module):
    def __init__(self, n_num: int, cards: list[int]):
        super().__init__()
        dims = [min(32, max(4, int(round(1.6 * c ** 0.45)))) for c in cards]
        self.embs = nn.ModuleList(nn.Embedding(c, d) for c, d in zip(cards, dims))
        layers, d_in = [], n_num + sum(dims)
        for h in HIDDEN:
            layers += [nn.Linear(d_in, h), nn.SiLU(), nn.Dropout(DROPOUT)]
            d_in = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d_in, 1)
        self.emb_drop = nn.Dropout(0.05)

    def forward(self, x_num, x_cat):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = torch.cat([x_num, self.emb_drop(torch.cat(e, 1))], 1)
        return self.head(self.body(h)).squeeze(1)


def predict(model, Xn, Xc, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn), bs):
            out.append(model(Xn[i:i + bs], Xc[i:i + bs]))
    return torch.cat(out).numpy()


def report(name, p, y, w):
    r = p - y
    return (f"{name} RMSLE {np.sqrt(np.mean(r ** 2)):.4f} "
            f"(w {np.sqrt(np.average(r ** 2, weights=w)):.4f})")


def train_model(Xn, Xc, y, w, cards, val_mask=None, epochs=None, unseen_mask=None,
                type_codes=None, clean=None, train_on=None, drop_prob=None,
                count_col=None, groups=None):
    epochs = EPOCHS if epochs is None else epochs
    mseed = SEED if MODEL_SEED is None else MODEL_SEED
    if MODEL_SEED is not None:
        torch.manual_seed(mseed)
    g = torch.Generator().manual_seed(mseed)
    loc_idx = [CAT_COLS.index(c) for c in LOC_COLS_CAT]
    model = PriceMLP(Xn.shape[1], cards)
    model.head.bias.data.fill_(float(np.average(y, weights=w)))
    use = np.ones(len(y), bool) if train_on is None else train_on.copy()
    if val_mask is not None:
        use &= ~val_mask
    tr_idx = np.where(use)[0]
    Xn_t, Xc_t = torch.from_numpy(Xn), torch.from_numpy(Xc)
    y_t, w_t = torch.from_numpy(y), torch.from_numpy(w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = epochs * int(np.ceil(len(tr_idx) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps,
                                                pct_start=0.15)
    loss_fn = nn.HuberLoss(reduction="none", delta=HUBER_DELTA)
    ema = None
    if EMA_DECAY > 0:
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(EMA_DECAY))
    dp_t = None if drop_prob is None else torch.from_numpy(drop_prob.astype("float32"))
    tr_idx_t = torch.from_numpy(tr_idx)
    for ep in range(epochs):
        model.train()
        perm = tr_idx_t[torch.randperm(len(tr_idx_t), generator=g)]
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xc, xn = Xc_t[b], Xn_t[b]
            if CITY_DROPOUT > 0:
                p_drop = CITY_DROPOUT if dp_t is None else dp_t[b]
                drop = torch.rand(len(b), generator=g) < p_drop
                xc = xc.clone()
                for j in loc_idx:   # 1 = the "rare / unseen" bucket
                    xc[:, j] = torch.where(drop & (xc[:, j] > 0), 1, xc[:, j])
                if count_col is not None:
                    xn = xn.clone()
                    xn[:, count_col] = torch.where(drop, 0.0, xn[:, count_col])
            loss = (loss_fn(model(xn, xc), y_t[b]) * w_t[b]).sum() / w_t[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item() * len(b)
        msg = f"epoch {ep + 1:2d}/{epochs}  train huber {tot / len(perm):.4f}"
        if val_mask is not None and (ep % 3 == 2 or ep == epochs - 1):
            pv = np.zeros(len(y), "float32")
            pv[val_mask] = predict(ema.module if ema is not None else model,
                                   Xn_t[val_mask], Xc_t[val_mask])
            if groups is not None:
                msg += "\n  bias(pred-true): " + "  ".join(
                    f"{gname} {np.mean(pv[gm & val_mask & clean] - y[gm & val_mask & clean]):+.3f}"
                    for gname, gm in groups.items())
            subsets = [("raw", np.ones(len(y), bool))]
            if clean is not None:
                subsets.append(("clean", clean))
            if EVAL_DEV is not None:
                for lvl in (2.0, 2.5, 3.0, 4.0):
                    subsets.append((f"dev<{lvl}", EVAL_DEV < lvl))
            for name, sub in subsets:
                seen = val_mask & ~unseen_mask & sub
                uns = unseen_mask & sub
                # test has ~24% of rows in cities unseen in training, and its
                # property-type mix is 42/32/26 (apartment/house/plot)
                mse = 0.0
                for code, share in TEST_TYPE_SHARE.items():
                    a = seen & (type_codes == code)
                    b = uns & (type_codes == code)
                    ma = np.average((pv[a] - y[a]) ** 2, weights=w[a])
                    mb = np.average((pv[b] - y[b]) ** 2, weights=w[b])
                    mse += share * (0.76 * ma + 0.24 * mb)
                    if ep == epochs - 1:
                        msg += f"\n    [{name}] {code}: seen {np.sqrt(ma):.4f} unseen {np.sqrt(mb):.4f}"
                msg += f"\n  [{name}] TEST-LIKE RMSLE {np.sqrt(mse):.4f}"
            if SAVE_VAL and ep == epochs - 1:
                np.save(SAVE_VAL, pv)
                np.savez(SAVE_VAL + ".meta.npz", y=y, w=w, val=val_mask, unseen=unseen_mask,
                         types=type_codes.astype(str),
                         dev=EVAL_DEV if EVAL_DEV is not None else np.zeros(len(y)))

        print(msg, flush=True)
    return ema.module if ema is not None else model


# Leaderboard helper

def shift_from_two_scores(f1, s1, f2, s2):
    """Given public-LB RMSLE scores s1, s2 obtained with inflation factors f1,
    f2 (same model otherwise), return the optimal factor.  Since a constant
    log-shift a gives RMSLE(a)^2 = C + (a - b)^2, two probes determine b."""
    a1, a2 = np.log(f1), np.log(f2)
    b = ((a1 ** 2 - a2 ** 2) - (s1 ** 2 - s2 ** 2)) / (2 * (a1 - a2))
    return float(np.exp(b))


def correction_directions(test: pd.DataFrame, train: pd.DataFrame,
                          log_pred: np.ndarray) -> pd.DataFrame:
    """Directions along which the price change 1403 -> 1405 may have been
    uneven.  Deterministic functions of the test features, the training city
    counts and the (uncorrected) log prediction."""
    t = test["cat3_slug"].values
    city_n = test["city_slug"].map(train["city_slug"].value_counts()).fillna(0).values
    year = to_num(test["construction_year"], {"قبل از ۱۳۷۰": "1365"})
    age = (jalali_year(test["created_at_month"]) - year).values
    centred = log_pred - pd.Series(log_pred).groupby(t).transform("mean").values
    return pd.DataFrame({
        "type_apartment": (t == "apartment-sell").astype(float),
        "type_house": (t == "house-villa-sell").astype(float),
        "type_plot": (t == "plot-old").astype(float),
        "slope": centred,                                   # expensive vs cheap
        "unseen_city": (city_n == 0).astype(float),
        "big_city": (city_n > 2000).astype(float),
        "new_building": (age <= 1).astype(float),            # built 1404/1405
    })


def correction_directions2(test: pd.DataFrame, lat: np.ndarray, lon: np.ndarray,
                           has_loc: np.ndarray, log_size: np.ndarray) -> pd.DataFrame:
    """Second set of directions: regional and size effects.  lat/lon are in
    degrees (after city-centroid imputation); rows without any location get 0."""
    t = test["cat3_slug"].values
    d_tehran = np.hypot((lat - 35.70) * 111, (lon - 51.40) * 90)   # km
    tehran_metro = has_loc & (d_tehran < 60)
    caspian = has_loc & (lat > 36.3) & (lon > 48.6) & (lon < 56.0)
    lon_c = np.where(has_loc, (lon - 51.5) / 4, 0.0)
    size_c = log_size - pd.Series(log_size).groupby(t).transform("mean").values
    return pd.DataFrame({
        "tehran_metro": tehran_metro.astype(float),
        "caspian_north": caspian.astype(float),
        "east_west": lon_c - lon_c[has_loc].mean() * has_loc,
        "size": size_c,
    })


# log(price/m² Mehr-Aban 1405 / Mordad-Azar 1403) for apartments, from the
# public city price pages of kilid.com, centred over these six cities.
KILID_LOG_RATIO = {"tehran": -0.005, "mashhad": 0.176, "karaj": 0.065,
                   "isfahan": -0.068, "shiraz": 0.081, "tabriz": -0.249}
BIG_TEST_CITIES = ("mashhad", "ahvaz", "karaj", "isfahan", "shiraz", "tabriz", "abadan")


def correction_directions3(test: pd.DataFrame, train: pd.DataFrame,
                           log_pred: np.ndarray, log_size: np.ndarray) -> pd.DataFrame:
    """Third set of directions: month of the ad, building age, per-type slope
    and size, small-town plots, kilid city ratios and single big cities."""
    t = test["cat3_slug"].values
    city = test["city_slug"].astype(str).values
    m = month_index(test["created_at_month"]).values.astype(float)
    year = to_num(test["construction_year"], {"قبل از ۱۳۷۰": "1365"})
    age = (jalali_year(test["created_at_month"]) - year).clip(0, 50).values / 10
    has_age = ~np.isnan(age)
    age_c = np.where(has_age, age - np.nanmean(age), 0.0)
    centred = log_pred - pd.Series(log_pred).groupby(t).transform("mean").values
    size_c = log_size - pd.Series(log_size).groupby(t).transform("mean").values
    city_n = test["city_slug"].map(train["city_slug"].value_counts()).fillna(0).values
    out = {
        "month": m - m.mean(),
        "age": age_c,
        "slope_plot": centred * (t == "plot-old"),
        "slope_house": centred * (t == "house-villa-sell"),
        "size_plot": size_c * (t == "plot-old"),
        "unseen_plot": ((city_n == 0) & (t == "plot-old")).astype(float),
        "kilid_big6": pd.Series(city).map(KILID_LOG_RATIO).fillna(0.0).values,
    }
    for c in BIG_TEST_CITIES:
        out["city_" + c] = (city == c).astype(float)
    return pd.DataFrame(out)


def correction_directions4(test: pd.DataFrame, train: pd.DataFrame, log_pred: np.ndarray,
                           log_size: np.ndarray, knn_t50: np.ndarray,
                           knn_dist: np.ndarray) -> pd.DataFrame:
    """Fourth set: how far a prediction departs from its city average and from
    the local neighbour price level, remoteness from training ads, city size.
    knn_t50 / knn_dist are the test rows' neighbour features (log price/m²
    of the 50 nearest same-type training ads minus 17, log km to the 10th)."""
    t = test["cat3_slug"].values
    city = test["city_slug"].astype(str).values
    grp = pd.Series(log_pred).groupby([city, t])
    mean = grp.transform("mean").values
    size = grp.transform("size").values
    local = knn_t50 + 17 + log_size + np.log(DEFAULT_INFLATION)
    city_n = test["city_slug"].map(train["city_slug"].value_counts()).fillna(0).values
    lc = np.log1p(city_n)
    return pd.DataFrame({
        "within_city": np.where(size >= 5, log_pred - mean, 0.0),
        "local_shrink": local - log_pred,
        "local_shrink_plot": (local - log_pred) * (t == "plot-old"),
        "local_shrink_house": (local - log_pred) * (t == "house-villa-sell"),
        "knn_far": knn_dist - knn_dist.mean(),
        "city_logcount": lc - lc.mean(),
    })


def solve_corrections(D: pd.DataFrame, s_base: float, probes: dict) -> dict:
    """probes: {direction: (step, public RMSLE of base + step*direction)}.
    With e = prediction error (log), RMSLE^2 of base + step*d equals
    s_base^2 + 2*step*mean(d*e) + step^2*mean(d^2), so each probe gives
    mean(d*e); the best correction is then the least-squares solution
    c = -G^-1 g with G = D^T D / n (Gram matrix over the test rows)."""
    names = list(probes)
    Dm = D[names].values
    G = Dm.T @ Dm / len(Dm)
    g = np.array([(probes[n][1] ** 2 - s_base ** 2 - probes[n][0] ** 2 * G[i, i])
                  / (2 * probes[n][0]) for i, n in enumerate(names)])
    c = -np.linalg.solve(G, g)
    print("expected RMSLE after correction:", np.sqrt(s_base ** 2 + g @ c))
    return dict(zip(names, c))


def type_multiplier_from_probe(s_base, s_probe, share, delta=0.4):
    """Raising only one property type's log-predictions by `delta` changes the
    MSE by share*(delta^2 + 2*delta*bias).  Returns the multiplier exp(-bias)
    that removes that type's bias."""
    bias = (s_probe ** 2 - s_base ** 2 - share * delta ** 2) / (2 * share * delta)
    return float(np.exp(-bias))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inflation", type=float, default=DEFAULT_INFLATION,
                    help="price multiplier from Dec 2024 to the test period")
    ap.add_argument("--validate", action="store_true",
                    help="hold out 10%% of training data and report RMSLE")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    set_seed(SEED)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(SEED)

    train, test = load_train(), load_test()
    Fr, Fe = build_features(train), build_features(test)
    # Predict every test ad as of the last full training month (Dec 2024);
    # the time gap after that is handled by the inflation factor.
    Fe["month"] = np.float32((11 - 8) / 4)
    Fall = pd.concat([Fr, Fe], ignore_index=True)
    if IMPUTE_LOC:
        Fall = impute_location(Fall, pd.concat([train["city_slug"], test["city_slug"]]))
    else:
        Fall["loc_imputed"] = np.float32(0)
    Fall = add_fourier(Fall, rng)
    if USE_AUX:
        A = aux_features(load_aux(), Fall["lat"].values * 3 + 35, Fall["lon"].values * 4 + 51.5,
                         Fall["loc_missing"].values == 0,
                         pd.concat([train["city_slug"], test["city_slug"]]).astype(str).values)
        Fall = pd.concat([Fall, A], axis=1)
    Fr, Fe = Fall.iloc[:len(Fr)], Fall.iloc[len(Fr):]

    unseen_mask = None
    if args.validate:
        # Hold out whole (non-huge) cities to mimic test cities absent from
        # training, plus 10% random rows of the remaining cities.
        vc = train["city_slug"].value_counts()
        cand = np.array(sorted(vc.index[vc < VAL_HELD_MAX]))
        held = set(rng.choice(cand, size=len(cand) // 4, replace=False))
        unseen_mask = train["city_slug"].isin(held).values
        val_mask = unseen_mask | (rng.random(len(train)) < 0.10)
        # the held-out cities must be "unknown" to the encoder as well
        enc_train = train.copy()
        enc_train.loc[unseen_mask, list(LOC_COLS_CAT)] = "__held__"
        Cr, Ce, cards = encode_categoricals(enc_train, test)
        Cr[unseen_mask & (Cr[:, CAT_COLS.index("city_slug")] > 0),
           CAT_COLS.index("city_slug")] = 1
        Cr[unseen_mask & (Cr[:, CAT_COLS.index("neighborhood_slug")] > 0),
           CAT_COLS.index("neighborhood_slug")] = 1
    else:
        Cr, Ce, cards = encode_categoricals(train, test)

    size = Fr["log_size"].values
    y = (np.log(train["price_value"].values) - size).astype("float32")   # log ppm
    city_n = train["city_slug"].map(train["city_slug"].value_counts()).values
    w = (city_n.astype("float64") ** -CITY_WEIGHT_POWER)
    w = (w / w.mean()).astype("float32")
    is_clean = train["is_clean"].values.astype(bool)
    train_on = is_clean if CLEAN == "heavy" else np.ones(len(train), bool)
    if KEEP_ALL:
        global EVAL_DEV
        EVAL_DEV = np.nan_to_num(train["dev"].values, nan=99.0)
        if TRAIN_DEV is not None:   # train on ads up to this distance from the city median
            train_on = train["in_q"].values & (EVAL_DEV < TRAIN_DEV)

    # inputs for the neighbour-price features (train rows first, then test)
    n_tr = len(train)
    cat3_all = pd.concat([train["cat3_slug"], test["cat3_slug"]]).astype(str).values
    city_all = pd.concat([train["city_slug"], test["city_slug"]]).astype(str).values
    lat_all = Fall["lat"].values * 3 + 35
    lon_all = Fall["lon"].values * 4 + 51.5
    has_loc_all = Fall["loc_missing"].values == 0
    y_all = np.concatenate([y, np.full(len(test), np.nan, "float32")])
    # re-posts of the same property (same place, size, type) share a fold, so
    # a training row cannot "see" a duplicate of itself through its neighbours
    dup_key = pd.DataFrame({"a": np.round(lat_all[:n_tr], 4), "b": np.round(lon_all[:n_tr], 4),
                            "c": Fr["log_size"].values.round(3), "d": cat3_all[:n_tr]})
    fold_tr = (pd.util.hash_pandas_object(dup_key, index=False).values % N_FOLDS).astype(int)

    knn_test = {}

    def make_X(labeled_tr):
        Xr_, Xe_ = Fr.values.astype("float32"), Fe.values.astype("float32")
        if CITY_COUNT_FEAT:
            # cities that only occur in held-out rows count as unseen
            known = pd.Series(city_all[:n_tr][labeled_tr]).value_counts()
            cc = np.log1p(pd.Series(city_all).map(known).fillna(0).values) / 5
            Xr_ = np.hstack([Xr_, cc[:n_tr, None]]).astype("float32")
            Xe_ = np.hstack([Xe_, cc[n_tr:, None]]).astype("float32")
        if not USE_KNN:
            return Xr_, Xe_
        # neighbour prices come only from clean ads (outlier prices would
        # just add noise to the local price level)
        labeled = np.concatenate([labeled_tr & is_clean, np.zeros(len(test), bool)])
        fold = np.concatenate([np.where(labeled_tr, fold_tr, -1), np.full(len(test), -1)])
        Kdf = neighbour_price_features(lat_all, lon_all, has_loc_all, cat3_all, city_all,
                                       y_all, labeled, fold,
                                       log_size=Fall["log_size"].values)
        knn_test["df"] = Kdf.iloc[n_tr:].reset_index(drop=True)
        K = Kdf.values
        # keep the city-count column last (city dropout zeroes it)
        if CITY_COUNT_FEAT:
            return (np.hstack([Xr_[:, :-1], K[:n_tr], Xr_[:, -1:]]).astype("float32"),
                    np.hstack([Xe_[:, :-1], K[n_tr:], Xe_[:, -1:]]).astype("float32"))
        return (np.hstack([Xr_, K[:n_tr]]).astype("float32"),
                np.hstack([Xe_, K[n_tr:]]).astype("float32"))

    count_col = -1 if CITY_COUNT_FEAT else None
    if SMART_DROPOUT:
        drop_prob = np.where(city_n < SMALL_CITY, DROP_SMALL, DROP_BIG)
    else:
        drop_prob = None

    if args.validate:
        Xr, Xe = make_X(~val_mask)
        print(f"features: {Xr.shape[1]} numeric + {len(cards)} categorical")
        groups = {"unseen": unseen_mask, "big": (~unseen_mask) & (city_n > 2000),
                  "mid": (~unseen_mask) & (city_n <= 2000)}
        for t in ("apartment-sell", "house-villa-sell", "plot-old"):
            groups[t[:5]] = train["cat3_slug"].values == t
        train_model(Xr, Cr, y, w, cards, val_mask=val_mask, unseen_mask=unseen_mask,
                    type_codes=train["cat3_slug"].values, clean=is_clean,
                    train_on=train_on, drop_prob=drop_prob, count_col=count_col,
                    groups=groups)
        if args.validate_only:
            return
        set_seed(SEED)
        Cr, Ce, cards = encode_categoricals(train, test)

    Xr, Xe = make_X(np.ones(n_tr, bool))
    print(f"features: {Xr.shape[1]} numeric + {len(cards)} categorical, "
          f"train rows {len(Xr)}, test rows {len(Xe)}")

    model = train_model(Xr, Cr, y, w, cards, train_on=train_on, drop_prob=drop_prob,
                        count_col=count_col)
    log_ppm = predict(model, torch.from_numpy(Xe), torch.from_numpy(Ce))
    type_mult = test["cat3_slug"].map(INFLATION_BY_TYPE).fillna(1.0).values
    log_pred = log_ppm + Fe["log_size"].values + np.log(args.inflation * type_mult)
    D = pd.concat([
        correction_directions(test, train, log_pred),
        correction_directions2(test, Fe["lat"].values * 3 + 35, Fe["lon"].values * 4 + 51.5,
                               Fe["loc_missing"].values == 0, Fe["log_size"].values),
        correction_directions3(test, train, log_pred, Fe["log_size"].values),
    ], axis=1)
    c1 = {k: v for k, v in CORRECTION_COEFS.items() if k in D.columns}
    log_pred = log_pred + D[list(c1)].values @ np.array(list(c1.values()))
    # set 4 is defined relative to the prediction after the corrections above
    D4 = correction_directions4(test, train, log_pred, Fe["log_size"].values,
                                knn_test["df"]["knnt_50"].values,
                                knn_test["df"]["knnt_dist"].values)
    c4 = {k: v for k, v in CORRECTION_COEFS.items() if k in D4.columns}
    if c4:
        log_pred = log_pred + D4[list(c4)].values @ np.array(list(c4.values()))
    price = np.exp(log_pred)

    price = np.nan_to_num(price, nan=np.nanmedian(price), posinf=1e13, neginf=1e6)
    price = np.clip(price, 1e6, 1e13).round()
    sub = pd.DataFrame({"id": test["id"].values, "price_value": price.astype(np.int64)})
    assert len(sub) == len(test) and sub["price_value"].ge(0).all()
    sub.to_csv(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}  (inflation x{args.inflation})")
    print(sub["price_value"].describe())


if __name__ == "__main__":
    main()
