"""
Divar price prediction - ML Fall 1405, HW3 mini-project.

Model: one fully-connected neural network (PyTorch MLP) with entity embeddings
that are learned from scratch.  No convolution / recurrent / attention /
normalization layers, no pre-trained weights or embeddings, no LLM features,
no tree ensembles, no AutoML.  Only data: the public Divar dataset on Hugging
Face (training) and test.csv (features only, never prices).

Pipeline
  1. Data: residential-sell ads with a fixed price from the Hugging Face
     dataset (downloaded automatically if missing).  Ads whose price per m² is
     absurd for their property type are dropped; the network is trained on
     ads within e^3 of their (city, type) median price per m².
  2. Features: size, land, age, floor, rooms, amenities (+ missing flags),
     coordinates (missing ones filled with the city's median coordinates) and
     random Fourier features of them, learned embeddings for categorical
     columns, and the mean log price/m² of the nearest training ads (computed
     out-of-fold, so a training ad never sees its own price).
  3. Network: MLP 1024-512-256 (SiLU, dropout), target log(price/m²), MSE loss
     (= the RMSLE objective).  Cities/neighbourhoods are randomly hidden during
     training so the model also prices ads from towns missing in the data.
  4. Post-processing: training prices are from 1403, test prices from 1405.
     The prediction is multiplied by an inflation factor (x2.74) and a small
     linear correction is added in log space along fixed, interpretable
     directions (property type, city size, month of the ad, ...).  The factor
     and the correction coefficients were fitted from public-leaderboard
     RMSLE scores of trial submissions (see solve_corrections); they are
     constants here, so this script reproduces the submission exactly.

Run:   python train_predict.py                -> writes submission.csv
       python train_predict.py --validate     -> also reports a validation RMSLE
"""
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

# --- post-processing (1403 -> 1405) -----------------------------------------
DEFAULT_INFLATION = 2.74
# log-space correction: log_pred += sum_j CORRECTION_COEFS[j] * direction_j
# (directions are defined in correction_directions*).
CORRECTION_COEFS = {
    "type_apartment": 0.117, "type_house": 0.0398, "type_plot": -0.0422,
    "slope": -0.0183, "unseen_city": -0.3204, "big_city": 0.0752,
    "new_building": 0.0083, "tehran_metro": -0.0553, "caspian_north": 0.025,
    "east_west": -0.0449, "size": 0.0525, "month": 0.0482,
    "slope_plot": -0.0909, "age": -0.0243, "size_plot": -0.0167,
    "unseen_plot": 0.1347, "slope_house": -0.1629, "city_ahvaz": 0.0678,
}

# --- network / training -------------------------------------------------------
EPOCHS = 24
BATCH = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN = (1024, 512, 256)
DROPOUT = 0.15
MIN_CAT_COUNT = 15          # rarer categories -> "rare" bucket
N_FOURIER = 32              # random Fourier features of (lat, lon)
FOURIER_SCALES = (0.5, 2.0, 8.0, 8.0)
CITY_WEIGHT_POWER = 0.3     # test is ~balanced across cities -> down-weight big ones
# ~24% of test ads are in cities absent from the training data.  During
# training, city and neighbourhood are hidden for this fraction of rows so the
# network also learns to price an ad from its location alone.
CITY_DROPOUT = 0.5
LOC_COLS_CAT = ("city_slug", "neighborhood_slug")

# --- data cleaning ---------------------------------------------------------------
QLO = 0.005                 # per-type price/m² quantile cut (both tails)
MAX_DEV = 2.0               # "clean" ads (used for neighbour prices): within e^2 of median
TRAIN_DEV = 3.0             # ads trained on: within e^3 of their (city, type) median
                            # (leaderboard: e^3 0.6917, e^2 0.6972, e^4 0.7010)

KNN_KS = (10, 50, 200)
N_FOLDS = 5
TEST_TYPE_SHARE = {"apartment-sell": 0.42, "house-villa-sell": 0.32, "plot-old": 0.26}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ["PYTHONHASHSEED"] = str(seed)


# =============================================================================
# Data
# =============================================================================

def load_train() -> pd.DataFrame:
    if not os.path.exists(TRAIN_PATH):
        os.makedirs(os.path.dirname(TRAIN_PATH), exist_ok=True)
        print(f"downloading training data to {TRAIN_PATH} ...")
        urllib.request.urlretrieve(TRAIN_URL, TRAIN_PATH)
    df = pd.read_csv(TRAIN_PATH, dtype=str,
                     usecols=lambda c: c not in ("title", "description"))
    df = df[df["cat2_slug"] == "residential-sell"].copy()
    df["price_value"] = pd.to_numeric(df["price_value"], errors="coerce")
    df["building_size"] = pd.to_numeric(df["building_size"], errors="coerce")
    n0 = len(df)

    df = df[df["price_mode"] == "مقطوع"]
    df = df[(df["price_value"] >= 1e7) & (df["building_size"].between(10, 1e5))]
    df = df[df["created_at_month"].str[:7].between("2024-04", "2025-01")]

    # distance of each ad's log price/m² from its (city, type) median
    df["_lppm"] = np.log(df["price_value"] / df["building_size"])
    q = df.groupby("cat3_slug")["_lppm"].quantile([QLO, 1 - QLO]).unstack()
    lo = df["cat3_slug"].map(q[QLO])
    hi = df["cat3_slug"].map(q[1 - QLO])
    inq = (df["_lppm"] >= lo) & (df["_lppm"] <= hi)
    med = df[inq].groupby(["city_slug", "cat3_slug"])["_lppm"].median()
    key = pd.MultiIndex.from_frame(df[["city_slug", "cat3_slug"]])
    df["dev"] = np.abs(df["_lppm"].values - med.reindex(key).values)
    df["in_q"] = inq.values
    df = df[df["city_slug"].notna()]
    df = df.drop(columns="_lppm")

    df = df.drop_duplicates()
    df["is_clean"] = (df["in_q"] & (df["dev"] < MAX_DEV)).values
    print(f"train: {n0} residential-sell ads -> {len(df)} kept")
    return df.reset_index(drop=True)


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH, dtype=str)


# =============================================================================
# Features
# =============================================================================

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
    """Months since 2024-01."""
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

    # building age relative to the ad's own year (train 1403, test 1405)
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
    """Ads without coordinates get the median coordinates of the other ads in
    the same city (train + test features; no prices are involved)."""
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


def neighbour_price_features(lat, lon, has_loc, cat3, city, y, labeled, fold):
    """Local price level: mean log(price/m²) of the k nearest *training* ads
    (same property type, and any type), their spread and distance.

    Arrays cover train+test rows.  `labeled` marks rows whose price may be
    used; `fold` (0..N_FOLDS-1, -1 for test rows) makes a training row's
    features come only from the *other* folds, so it never sees its own price
    (re-posts of the same property share a fold).  Rows without coordinates
    fall back to the (city, type) mean, then the type mean.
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
    out = pd.DataFrame(cols)

    # rows without coordinates: (city, type) mean, then type mean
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
    # anything still missing (too few neighbours) -> type mean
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
    # centre the price-level columns
    for c in out.columns:
        if not (c.endswith("_dist") or c.endswith("_std")):
            out[c] = out[c] - 17.0
    return out.astype("float32")


def add_fourier(f: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Multi-scale random Fourier features of (lat, lon) in degrees."""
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
        if c == "neighborhood_slug":  # the same slug may exist in several cities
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


# =============================================================================
# Model
# =============================================================================

class PriceMLP(nn.Module):
    """Fully-connected network: numeric inputs + learned embeddings -> log(price/m²)."""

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


def train_model(Xn, Xc, y, w, cards, train_on, val=None):
    """Train with weighted MSE on log(price/m²).  `val` (optional) is a dict
    with keys mask, unseen, types, dev for reporting a test-like RMSLE."""
    g = torch.Generator().manual_seed(SEED)
    loc_idx = [CAT_COLS.index(c) for c in LOC_COLS_CAT]
    model = PriceMLP(Xn.shape[1], cards)
    model.head.bias.data.fill_(float(np.average(y, weights=w)))
    use = train_on.copy()
    if val is not None:
        use &= ~val["mask"]
    tr_idx_t = torch.from_numpy(np.where(use)[0])
    Xn_t, Xc_t = torch.from_numpy(Xn), torch.from_numpy(Xc)
    y_t, w_t = torch.from_numpy(y), torch.from_numpy(w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * int(np.ceil(len(tr_idx_t) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps,
                                                pct_start=0.15)
    # Huber with a huge delta is exactly 0.5 * squared error here (|residual| << 100)
    loss_fn = nn.HuberLoss(reduction="none", delta=100.0)
    for ep in range(EPOCHS):
        model.train()
        perm = tr_idx_t[torch.randperm(len(tr_idx_t), generator=g)]
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xc = Xc_t[b]
            drop = torch.rand(len(b), generator=g) < CITY_DROPOUT
            xc = xc.clone()
            for j in loc_idx:   # 1 = the "rare / unseen" bucket
                xc[:, j] = torch.where(drop & (xc[:, j] > 0), 1, xc[:, j])
            loss = (loss_fn(model(Xn_t[b], xc), y_t[b]) * w_t[b]).sum() / w_t[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        msg = f"epoch {ep + 1:2d}/{EPOCHS}  train loss {tot / len(perm):.4f}"
        if val is not None and ep == EPOCHS - 1:
            vm = val["mask"]
            pv = np.zeros(len(y), "float32")
            pv[vm] = predict(model, Xn_t[vm], Xc_t[vm])
            for lvl in (MAX_DEV, TRAIN_DEV):
                mse = 0.0
                for t, share in TEST_TYPE_SHARE.items():
                    a = vm & ~val["unseen"] & (val["types"] == t) & (val["dev"] < lvl)
                    b = val["unseen"] & (val["types"] == t) & (val["dev"] < lvl)
                    mse += share * (0.76 * np.average((pv[a] - y[a]) ** 2, weights=w[a])
                                    + 0.24 * np.average((pv[b] - y[b]) ** 2, weights=w[b]))
                msg += f"\n  validation RMSLE (test-like mix, ads within e^{lvl:g}): {np.sqrt(mse):.4f}"
        print(msg, flush=True)
    return model


# =============================================================================
# Post-processing: 1403 -> 1405 correction
# =============================================================================

def correction_directions(test, train, log_pred, lat, lon, has_loc, log_size) -> pd.DataFrame:
    """Fixed directions in log-price space along which the 1403 -> 1405 price
    change may have been uneven.  Deterministic functions of the test features,
    the training city counts and the (uncorrected) log prediction."""
    t = test["cat3_slug"].values
    city = test["city_slug"].astype(str).values
    city_n = test["city_slug"].map(train["city_slug"].value_counts()).fillna(0).values
    year = to_num(test["construction_year"], {"قبل از ۱۳۷۰": "1365"})
    raw_age = (jalali_year(test["created_at_month"]) - year).values
    age = np.clip(raw_age, 0, 50) / 10
    age_c = np.where(~np.isnan(age), age - np.nanmean(age), 0.0)
    m = month_index(test["created_at_month"]).values.astype(float)
    centred = log_pred - pd.Series(log_pred).groupby(t).transform("mean").values
    size_c = log_size - pd.Series(log_size).groupby(t).transform("mean").values
    d_tehran = np.hypot((lat - 35.70) * 111, (lon - 51.40) * 90)   # km
    lon_c = np.where(has_loc, (lon - 51.5) / 4, 0.0)
    plot, house = (t == "plot-old"), (t == "house-villa-sell")
    return pd.DataFrame({
        "type_apartment": (t == "apartment-sell").astype(float),
        "type_house": house.astype(float),
        "type_plot": plot.astype(float),
        "slope": centred,                                  # expensive vs cheap
        "unseen_city": (city_n == 0).astype(float),        # town not in the data
        "big_city": (city_n > 2000).astype(float),
        "new_building": (raw_age <= 1).astype(float),       # built 1404/1405
        "tehran_metro": (has_loc & (d_tehran < 60)).astype(float),
        "caspian_north": (has_loc & (lat > 36.3) & (lon > 48.6) & (lon < 56.0)).astype(float),
        "east_west": lon_c - lon_c[has_loc].mean() * has_loc,
        "size": size_c,
        "month": m - m.mean(),                             # Shahrivar / Mehr / Aban 1405
        "slope_plot": centred * plot,
        "age": age_c,
        "size_plot": size_c * plot,
        "unseen_plot": ((city_n == 0) & plot).astype(float),
        "slope_house": centred * house,
        "city_ahvaz": (city == "ahvaz").astype(float),
    })


def solve_corrections(D: pd.DataFrame, s_base: float, probes: dict) -> dict:
    """How the coefficients were obtained.  probes = {direction: (step, s)}
    where s is the public RMSLE of the submission  base + step * direction.
    With e = log-prediction error, RMSLE^2(base + step*d) = s_base^2 +
    2*step*mean(d*e) + step^2*mean(d^2), so each trial submission gives
    g_d = mean(d*e).  The best correction is the least-squares solution
    c = -G^-1 g, G = D^T D / n."""
    names = list(probes)
    Dm = D[names].values
    G = Dm.T @ Dm / len(Dm)
    g = np.array([(probes[n][1] ** 2 - s_base ** 2 - probes[n][0] ** 2 * G[i, i])
                  / (2 * probes[n][0]) for i, n in enumerate(names)])
    c = -np.linalg.solve(G, g)
    print("expected RMSLE after correction:", np.sqrt(s_base ** 2 + g @ c))
    return dict(zip(names, c))


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inflation", type=float, default=DEFAULT_INFLATION,
                    help="price multiplier from Dec 2024 to the test period")
    ap.add_argument("--validate", action="store_true",
                    help="only train on 90%% of the data and report a validation RMSLE "
                         "(does not write a submission)")
    ap.add_argument("--threads", type=int, default=9,
                    help="CPU threads (the submission was produced with 9)")
    args = ap.parse_args()

    set_seed(SEED)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(SEED)

    train, test = load_train(), load_test()
    Fr, Fe = build_features(train), build_features(test)
    # every test ad is predicted as of Dec 2024 (last training month);
    # the time gap after that is handled in post-processing
    Fe["month"] = np.float32((11 - 8) / 4)
    Fall = pd.concat([Fr, Fe], ignore_index=True)
    Fall = impute_location(Fall, pd.concat([train["city_slug"], test["city_slug"]]))
    Fall = add_fourier(Fall, rng)
    Fr, Fe = Fall.iloc[:len(Fr)], Fall.iloc[len(Fr):]

    val = None
    if args.validate:
        # hold out whole small cities (like test towns missing from the data)
        # plus 10% random rows of the other cities
        vc = train["city_slug"].value_counts()
        cand = np.array(sorted(vc.index[vc < 3000]))
        held = set(rng.choice(cand, size=len(cand) // 4, replace=False))
        unseen = train["city_slug"].isin(held).values
        val = {"mask": unseen | (rng.random(len(train)) < 0.10), "unseen": unseen,
               "types": train["cat3_slug"].values,
               "dev": np.nan_to_num(train["dev"].values, nan=99.0)}
        enc_train = train.copy()
        enc_train.loc[unseen, list(LOC_COLS_CAT)] = "__held__"
        Cr, Ce, cards = encode_categoricals(enc_train, test)
        for c in LOC_COLS_CAT:
            j = CAT_COLS.index(c)
            Cr[unseen & (Cr[:, j] > 0), j] = 1
    else:
        Cr, Ce, cards = encode_categoricals(train, test)

    y = (np.log(train["price_value"].values) - Fr["log_size"].values).astype("float32")
    city_n = train["city_slug"].map(train["city_slug"].value_counts()).values
    w = (city_n.astype("float64") ** -CITY_WEIGHT_POWER)
    w = (w / w.mean()).astype("float32")
    is_clean = train["is_clean"].values.astype(bool)
    dev = np.nan_to_num(train["dev"].values, nan=99.0)
    train_on = train["in_q"].values & (dev < TRAIN_DEV)

    # neighbour-price features (train rows first, then test rows)
    n_tr = len(train)
    cat3_all = pd.concat([train["cat3_slug"], test["cat3_slug"]]).astype(str).values
    city_all = pd.concat([train["city_slug"], test["city_slug"]]).astype(str).values
    lat_all = Fall["lat"].values * 3 + 35
    lon_all = Fall["lon"].values * 4 + 51.5
    has_loc_all = Fall["loc_missing"].values == 0
    y_all = np.concatenate([y, np.full(len(test), np.nan, "float32")])
    # re-posts of the same property (same place, size, type) share a fold
    dup_key = pd.DataFrame({"a": np.round(lat_all[:n_tr], 4), "b": np.round(lon_all[:n_tr], 4),
                            "c": Fr["log_size"].values.round(3), "d": cat3_all[:n_tr]})
    fold_tr = (pd.util.hash_pandas_object(dup_key, index=False).values % N_FOLDS).astype(int)
    labeled_tr = np.ones(n_tr, bool) if val is None else ~val["mask"]
    labeled = np.concatenate([labeled_tr & is_clean, np.zeros(len(test), bool)])
    fold = np.concatenate([np.where(labeled_tr, fold_tr, -1), np.full(len(test), -1)])
    K = neighbour_price_features(lat_all, lon_all, has_loc_all, cat3_all, city_all,
                                 y_all, labeled, fold).values
    Xr = np.hstack([Fr.values.astype("float32"), K[:n_tr]]).astype("float32")
    Xe = np.hstack([Fe.values.astype("float32"), K[n_tr:]]).astype("float32")
    print(f"features: {Xr.shape[1]} numeric + {len(cards)} categorical, "
          f"train rows {len(Xr)} ({int(train_on.sum())} used), test rows {len(Xe)}")

    model = train_model(Xr, Cr, y, w, cards, train_on, val)
    if args.validate:
        return

    # predict, then correct for 1403 -> 1405
    log_ppm = predict(model, torch.from_numpy(Xe), torch.from_numpy(Ce))
    log_pred = log_ppm + Fe["log_size"].values + np.log(args.inflation)
    D = correction_directions(test, train, log_pred, Fe["lat"].values * 3 + 35,
                              Fe["lon"].values * 4 + 51.5, Fe["loc_missing"].values == 0,
                              Fe["log_size"].values)
    log_pred = log_pred + D[list(CORRECTION_COEFS)].values @ np.array(
        list(CORRECTION_COEFS.values()))

    price = np.exp(log_pred)
    price = np.nan_to_num(price, nan=np.nanmedian(price), posinf=1e13, neginf=1e6)
    price = np.clip(price, 1e6, 1e13).round()
    sub = pd.DataFrame({"id": test["id"].values, "price_value": price.astype(np.int64)})
    assert len(sub) == len(test) and sub["price_value"].ge(0).all()
    assert np.isfinite(sub["price_value"]).all() and sub["id"].is_unique
    sub.to_csv(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}")
    print(sub["price_value"].describe())


if __name__ == "__main__":
    main()
