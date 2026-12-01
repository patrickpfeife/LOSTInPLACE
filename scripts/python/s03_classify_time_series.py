#######################################
# s03_classify_time_series

##############################################################################
#============================================================================#
# 1) Import Statements
#============================================================================#
##############################################################################

import argparse
import s01_download_data as s01
import s02_preprocessing as s02
import numpy as np
import polars as pl
import json
import re
import shapely

from pathlib import Path
from datetime import date, datetime, timedelta
from collections import defaultdict


################################################
# 1.1) Constants
################################################

TS_CLASSES = {
    1: "persistent step",
    2: "winter-gap step",
    3: "seasonal + trend large",
    4: "seasonal + trend small",
    5: "linear large",
    6: "linear small",
    7: "linear_no_trend",
    8: "seasonal without trend",
    9: "non-linear other",
    10: "noisy",
}
WINTER_MONTHS = (11, 12, 1, 2, 3, 4)

##############################################################################
#============================================================================#
# 2) Helper Functions
#============================================================================#
##############################################################################


def winter_days_without_data(d0, d1):
    # number of days between the acquisitions d0 and d1 (both excluded) that fall into November ... April
    return sum((d0 + timedelta(days=i)).month in WINTER_MONTHS for i in range(1, (d1 - d0).days))


def compute_ts_features(df, thresh_dict, dcols):
    # reads pid and the date columns (YYYYMMDD) of one burst csv and computes all features of all its series at once
    # returns the features (dict of 1D arrays, one value per series), the values X (n, T) and the dates t (decimal years)
    W = thresh_dict["window"]


    X = df.select(dcols).to_numpy()
    dates = [date(int(c[:4]), int(c[4:6]), int(c[6:])) for c in dcols]
    t = 2020 + np.array([(d - date(2020, 1, 1)).days for d in dates]) / 365.25    # decimal years
    n, T = X.shape

    # 2) fits of all series at once: line alone, and line + annual sine
    A = np.stack([np.ones(T), t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)
    coef = np.linalg.lstsq(A, X.T, rcond=None)[0]                        # (4, n): offset, velocity, sin, cos
    model = (A @ coef).T
    resid = X - model                                                     # left after line + sine
    resid_lin = X - (A[:, :2] @ np.linalg.lstsq(A[:, :2], X.T, rcond=None)[0]).T   # left after the line alone

    # 3) noise: robust scatter of the date-to-date changes of the residuals (for white noise with std sigma = sigma)
    noise = 1.4826 * np.median(np.abs(np.diff(resid, axis=1)), axis=1) / np.sqrt(2)

    # 4) winter gap (property of the burst): this many days or more without data between November and April
    winter_gap = max(winter_days_without_data(a, b) for a, b in zip(dates, dates[1:])) >= thresh_dict["gap_days"]

    # 5) step at the event date of the burst (skipped with a winter gap, those series are class 2 anyway)
    event_k, step_z, step_mm, persist = -1, np.zeros(n), np.zeros(n), np.zeros(n)
    if not winter_gap:
        # level difference at every position k: mean of the W residuals after k minus mean of the W before (mm),
        # and relative to the typical level difference of the series (robust scatter over all positions)
        c = np.cumsum(np.pad(resid, ((0, 0), (1, 0))), axis=1)           # c[:, i] = sum of resid[:, :i]
        K = np.arange(W, T - W + 1)                                       # positions with W values on both sides
        dz = (c[:, K + W] - 2 * c[:, K] + c[:, K - W]) / W
        z = np.abs(dz) / (1.4826 * np.median(np.abs(dz), axis=1, keepdims=True))
        # event date: the position where most series have a strong step (z >= step_z), if it holds at least
        # step_event_share of all series with a strong step somewhere (an earthquake puts them on one date)
        strong = z >= thresh_dict["step_z"]
        counts = strong.sum(axis=0)
        if counts.max() >= thresh_dict["step_event_share"] * max(strong.any(axis=1).sum(), 1):
            je = counts.argmax()
            event_k = K[je]
            step_z, step_mm = z[:, je], np.abs(dz[:, je])
            # persistence: level of values W ... 3W after the event relative to the level before, as share of the step
            before = resid[:, event_k - W:event_k].mean(axis=1)
            late = resid[:, event_k + W:event_k + 3 * W].mean(axis=1)
            persist = (late - before) / dz[:, je]

    features = {
        "pid": df["pid"].to_numpy(),
        "abs_v": np.abs(coef[1]),                                         # |velocity| (mm/yr), sign ignored
        "snr": model.std(axis=1) / noise,                                 # variation of the fitted signal / noise
        "season_amp": np.hypot(coef[2], coef[3]),                         # seasonal amplitude (mm)
        "season_share": 1 - resid.var(axis=1) / resid_lin.var(axis=1),    # share of the detrended variation the sine explains
        "lin_rmse": np.sqrt((resid_lin ** 2).mean(axis=1)),               # rmse of the linear fit (mm)
        "lin_r2": 1 - resid_lin.var(axis=1) / X.var(axis=1),              # R² of the linear fit
        "step_z": step_z,                                                 # step at the event date / typical level difference
        "step_mm": step_mm,                                               # step size at the event date (mm)
        "persist": persist,                                               # share of that step that stays
        "event_k": np.full(n, event_k),                                   # event date index of the burst (-1 = none)
        "winter_gap": np.full(n, winter_gap),                             # the burst has a winter gap
    }
    return features, X, t

# 1) persistent step: at the event date of the burst a step of >= event_step_z (relative) and >= min_step_mm (mm)
#    that stays (persist_ratio); 0 for bursts without event date or with a winter gap
def persistent_step(tsf, thresh_dict):
    return ((tsf["step_z"] >= thresh_dict["event_step_z"]) & (tsf["step_mm"] >= thresh_dict["min_step_mm"]) &
            (tsf["persist"] >= thresh_dict["persist_ratio"]))

# 2) winter-gap step: every series of a burst with a winter gap
def winter_gap_step(tsf, thresh_dict):
    return tsf["winter_gap"]

# seasonal: the annual sine is large enough (mm) and explains a large enough share of the detrended variation
def is_seasonal(tsf, thresh_dict):
    return (tsf["season_amp"] >= thresh_dict["season_amp_min"]) & (tsf["season_share"] >= thresh_dict["season_share_min"])

# 3) seasonal + trend large
def seasonal_large_trend(tsf, thresh_dict):
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["large_trend"])

# 4) seasonal + trend small
def seasonal_small_trend(tsf, thresh_dict):
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["small_trend"]) & (tsf["abs_v"] < thresh_dict["large_trend"])

# linear: small rmse and high R² of the linear fit
def is_linear(tsf, thresh_dict):
    return (tsf["lin_rmse"] <= thresh_dict["lin_rmse_max"]) & (tsf["lin_r2"] >= thresh_dict["lin_r2_min"])

# 5) linear large
def linear_large_trend(tsf, thresh_dict):
    return is_linear(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["large_trend"])

# 6) linear small
def linear_small_trend(tsf, thresh_dict):
    return is_linear(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["small_trend"]) & (tsf["abs_v"] < thresh_dict["large_trend"])

# 7) linear_no_trend (stable): only the rmse (a line without slope explains no variance, so R² is ~0 by definition),
#    plus no oscillation: a small sine also stays within the rmse limit, so its amplitude is checked separately
def linear_no_trend(tsf, thresh_dict):
    return ((tsf["lin_rmse"] <= thresh_dict["lin_rmse_max"]) & (tsf["abs_v"] < thresh_dict["small_trend"]) &
            (tsf["season_amp"] <= thresh_dict["stable_amp_max"]))

# 8) seasonal without trend
def seasonal_no_trend(tsf, thresh_dict):
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] < thresh_dict["small_trend"])

# 9) non-linear other: no function, it is the default of np.select (everything no mask caught)

# 10) noisy: low signal-to-noise ratio
def noise(tsf, thresh_dict):
    return tsf["snr"] < thresh_dict["noise_snr"]


def classify_burst(csv_path, thresh_dict, geom, rules, classes, n):

    ###################################
    # 1) Classification of time series 

    # get the column header and the cols for which to overwrite the schema    
    overrides, header = s02.schema_date_cols(csv_path, s02.EGMS_FLOAT_COLS)
    # extract only the datecolumns
    dcols = [c for c in header if re.fullmatch(r"\d{8}", c)]
    
    df = pl.read_csv(csv_path, schema_overrides=overrides)

    # returns the features, the values, the dates
    tsf, _, _ = compute_ts_features(df, thresh_dict, dcols)
    # generated the boolean masks for every function/criterion that is applied
    masks = [f(tsf, thresh_dict) for _, f in rules]
    # applying the boolean masks and assigning values (default is non-linear/other class)
    labels = np.select(masks, classes, default=9)
    # create new column to save the class information
    df = df.with_columns(pl.Series("ts_class", labels, dtype=pl.Int8))

    df.write_csv(csv_path)

    ###################################
    # 2) clipping to only those points that are in the core area

    # Spatial filter on the df
    in_core = shapely.contains_xy(geom, df["easting"].to_numpy(), df["northing"].to_numpy())
    # extract the labels of those points that are in the core area
    core_ts = df.filter(pl.Series(in_core))
    core_labels = core_ts["ts_class"]
    # returns an array with the class counts of always length 10
    counts = np.bincount(core_labels.to_numpy(), minlength=11)[1:]   

    ###################################
    # 3) Sampling time series for the density plotting

    # 
    sampled = core_ts.filter(pl.int_range(pl.len()).shuffle(seed=143).over("ts_class") < n)

    out = {}
    for (c,), g in sampled.partition_by("ts_class", as_dict=True).items():
        out[c] = (dcols, g.select(dcols).to_numpy())   # values shape: (n_rows, n_dates)
    
    return counts, out

##############################################################################
#============================================================================#
# 3) Processing
#============================================================================#
##############################################################################

def classify_per_region(row, thresh_dict, rules, classes, n):
    # this function classifies all time series in the burst file of a whole region and returns
    # a dict containing the count of the classes in that regions (potentially other information?)

    region_csvs = [s02.preprocessed_path(c) for c in s02.burst_csvs_for_region(row["region_path"])]
    geom = row["geometry"]

    region_counts = np.zeros(10, dtype=int)
    merged_samples = defaultdict(list)

    for csv in region_csvs:
         # returns the features, the values, the dates, the masks (in the order of classes) and the class of every series
         counts, samples = classify_burst(csv, thresh_dict, geom, rules, classes, n)
         region_counts += counts
         for ts_class, pair in samples.items():
            merged_samples[ts_class].append(pair)

    return region_counts.tolist()
        

##############################################################################
#============================================================================#
# 4) Main
#============================================================================#
##############################################################################


def main(thresh_dict, n):

    # define the rules for the classification
    rules = [(1, persistent_step),
         (2, winter_gap_step),
         (8, seasonal_no_trend),
         (4, seasonal_small_trend),
         (3, seasonal_large_trend),
         (7, linear_no_trend),
         (6, linear_small_trend),
         (5, linear_large_trend),
         (10, noise)]

    # creates a list of the class numbers
    classes = [c for c, _ in rules]
    
    # read the geodataframe
    study_areas_gdf = s01.study_areas_io("read", base_path=Path(__file__).parent / "../../assets/study_areas_gdf")

    study_areas_gdf["class_stats"] = None
    study_areas_gdf["class_stats"] = study_areas_gdf.apply(classify_per_region, axis=1, thresh_dict=thresh_dict, rules=rules, classes=classes)

    s01.study_areas_io("write", study_areas_gdf, base_path=Path(__file__).parent / "../../assets/study_areas_gdf")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # trend: |velocity| (mm/yr) of the line + annual sine fit
    parser.add_argument("--small-trend", dest="small_trend", type=float, default=2.0,
                        help="mm/yr, |velocity| below this = no trend")
    parser.add_argument("--large-trend", dest="large_trend", type=float, default=10.0,
                        help="mm/yr, |velocity| from this on = large trend")

    # seasonal: the annual sine is large enough and explains enough of the detrended variation
    parser.add_argument("--season-amp-min", dest="season_amp_min", type=float, default=2.0,
                        help="mm, seasonal amplitude from this on = seasonal")
    parser.add_argument("--season-share-min", dest="season_share_min", type=float, default=0.3,
                        help="share of the detrended variation the annual sine explains from this on = seasonal")

    # linear: small rmse and high R² of the linear fit
    parser.add_argument("--lin-rmse-max", dest="lin_rmse_max", type=float, default=3.0,
                        help="mm, rmse of the linear fit up to this = linear")
    parser.add_argument("--lin-r2-min", dest="lin_r2_min", type=float, default=0.8,
                        help="R² of the linear fit from this on = linear (not used for linear_no_trend)")
    parser.add_argument("--stable-amp-max", dest="stable_amp_max", type=float, default=2.0,
                        help="mm, seasonal amplitude up to this = no oscillation (only for linear_no_trend)")

    # noisy: weak signal compared with the noise
    parser.add_argument("--noise-snr", dest="noise_snr", type=float, default=1.0,
                        help="signal / noise below this = noisy")

    # persistent step at the event date of a burst
    parser.add_argument("--window", dest="window", type=int, default=5,
                        help="observations averaged before / after a step position")
    parser.add_argument("--step-z", dest="step_z", type=float, default=10.0,
                        help="strong step (level difference / typical one), only used to find the event date")
    parser.add_argument("--step-event-share", dest="step_event_share", type=float, default=0.2,
                        help="share of the burst's strong-step series on the event date from this on = event; 0 = off")
    parser.add_argument("--event-step-z", dest="event_step_z", type=float, default=3.5,
                        help="level difference at the event date / typical one from this on = step")
    parser.add_argument("--min-step-mm", dest="min_step_mm", type=float, default=10.0,
                        help="mm, smallest step (level difference at the event date) that counts")
    parser.add_argument("--persist-ratio", dest="persist_ratio", type=float, default=0.5,
                        help="the level 5-15 values after the step keeps at least this share of the step")

    # winter gap
    parser.add_argument("--gap-days", dest="gap_days", type=int, default=30,
                        help="this many days or more without data between November and April = winter gap")

    args = parser.parse_args()

    thresh_dict = dict(vars(args))   # copy, so that args stays complete
    n = thresh_dict.pop("n")         # removes "n" from the dict and returns its value

    main(thresh_dict, n)
