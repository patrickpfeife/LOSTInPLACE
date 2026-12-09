#######################################
# s03_classify_time_series
#
# Rule-based classification of every EGMS L2b time series into one of the 12 classes of TS_CLASSES. For each
# burst all series are fitted with a line and with a line + annual sine; from the fits come the features (|velocity|,
# seasonal amplitude and share, rmse / R² of the line, signal-to-noise, step at the burst's event date). The rules
# in main are checked in priority order and a series gets the class of the first rule it fulfils.
#
# Writes: the Int8 column "ts_class" into every *_PREPROCESSED.csv (all points, ring included), the core class
# counts per region as "class_stats" in the region table, and a markdown report with figures (s01.write_md_log).
# Used later for class-balanced sampling (s04, for the s05 LSTM pre-training and the graphs), class weights and the
# per-class evaluation.

##############################################################################
#============================================================================#
# 1) Import Statements
#============================================================================#
##############################################################################

import argparse
import s01_download_data as s01
import s02_preprocessing as s02
import xx_plotting as xx
import numpy as np
import polars as pl
import shapely

from pathlib import Path
from datetime import date, datetime, timedelta
from collections import defaultdict


################################################
# 1.1) Constants
################################################

# class number: name; the order of the rules in main decides which class wins if several fit, the numbers are
# only labels (written as Int8 into the csvs, class_stats[c - 1] = core series of class c)
TS_CLASSES = {
    1: "persistent step",
    2: "winter-gap step",
    3: "seasonal + trend large",
    4: "seasonal + trend small",
    5: "linear large",
    6: "linear small",
    7: "linear no-trend",
    8: "seasonal without trend",
    9: "non-linear no-trend",
    10: "non-linear small trend",
    11: "non-linear large trend",
    12: "noisy"
}
# months in which missing acquisitions count towards a winter gap (snow cover)
WINTER_MONTHS = (11, 12, 1, 2, 3, 4)

##############################################################################
#============================================================================#
# 2) Helper Functions
#============================================================================#
##############################################################################


def winter_days_without_data(d0, d1):
    """
    Counts the days between two consecutive acquisitions that fall into November ... April (WINTER_MONTHS).

    Arguments:
        d0 -- datetime.date, an acquisition
        d1 -- datetime.date, the next acquisition

    Returns:
        int, number of days strictly between d0 and d1 (both excluded) that lie in a winter month
    """
    return sum((d0 + timedelta(days=i)).month in WINTER_MONTHS for i in range(1, (d1 - d0).days))


def compute_ts_features(df, thresh_dict, dcols):
    """
    Computes the classification features of all time series of one burst at once.

    Every series is fitted (least squares) with a line and with a line + annual sine; the noise is estimated
    from the date-to-date changes of the residuals. The burst is checked for a winter gap and, if it has none,
    for an event date (the date where most series have a strong step, e.g. an earthquake); the step of every
    series at that date and the share of it that stays are measured. The share compares the level W ... 3W dates
    after the event with the level 3W ... W dates before it, skipping the W dates next to the event on both sides,
    so a short spike that ends (or starts) at the event date does not count as a lasting step.

    Arguments:
        df -- polars DataFrame of one burst, with "pid" and the date columns
        thresh_dict -- dict, thresholds from argparse; uses window (W), gap_days, step_z, step_event_share
        dcols -- list of str, the date columns (YYYYMMDD) in the order of the csv (chronological)

    Returns:
        features -- dict of 1D arrays, one value per series: pid, abs_v, snr, season_amp, season_share,
                    lin_rmse, lin_r2, step_z, step_mm, persist, event_k, winter_gap
        X -- ndarray (n_series, n_dates), the displacement values (mm)
        t -- ndarray (n_dates,), the dates in decimal years
    """
    W = thresh_dict["window"]

    # 1) values (n series x T dates, mm) and the dates as decimal years, so the velocity comes out in mm/yr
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
            # persistence: level W ... 3W dates after the event minus the level 3W ... W dates before it, as share
            # of the step; the W dates next to the event are skipped on both sides, so a short spike that ends (or
            # starts) at the event date has the same level before and after (share ~0) and is not a lasting step.
            # max(..., 0): a negative start would count from the end of the array; an empty window (event_k == W)
            # gives NaN, which fails the persist_ratio test, so no step
            early = resid[:, max(event_k - 3 * W, 0):event_k - W].mean(axis=1)
            late = resid[:, event_k + W:event_k + 3 * W].mean(axis=1)
            persist = (late - early) / dz[:, je]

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
        "persist": persist,                                               # share of that step that stays (level W...3W after vs 3W...W before)
        "event_k": np.full(n, event_k),                                   # event date index of the burst (-1 = none)
        "winter_gap": np.full(n, winter_gap),                             # the burst has a winter gap
    }
    return features, X, t

def persistent_step(tsf, thresh_dict):
    """
    Class 1, persistent step: at the event date of the burst a step of >= event_step_z (relative to the typical
    level difference of the series) and >= min_step_mm (mm), of which at least persist_ratio stays (level W ... 3W
    dates after the event vs. 3W ... W dates before it, see compute_ts_features).
    Always False for bursts without an event date or with a winter gap.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses event_step_z, min_step_mm, persist_ratio

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return ((tsf["step_z"] >= thresh_dict["event_step_z"]) & (tsf["step_mm"] >= thresh_dict["min_step_mm"]) &
            (tsf["persist"] >= thresh_dict["persist_ratio"]))

def winter_gap_step(tsf, thresh_dict):
    """
    Class 2, winter-gap step: every series of a burst with a winter gap (>= gap_days without data between
    November and April), because a step can hide in the gap.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; unused, kept for the common signature of the rules

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return tsf["winter_gap"]

def is_seasonal(tsf, thresh_dict):
    """
    Seasonal (shared by classes 3, 4, 8): the annual sine is large enough (>= season_amp_min, mm) and explains a
    large enough share (>= season_share_min) of the variation left after the line.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses season_amp_min, season_share_min

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return (tsf["season_amp"] >= thresh_dict["season_amp_min"]) & (tsf["season_share"] >= thresh_dict["season_share_min"])

def seasonal_large_trend(tsf, thresh_dict):
    """
    Class 3, seasonal + large trend: seasonal (is_seasonal) and |velocity| >= large_trend (mm/yr).

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses large_trend and those of is_seasonal

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["large_trend"])

def seasonal_small_trend(tsf, thresh_dict):
    """
    Class 4, seasonal + small trend: seasonal (is_seasonal) and small_trend <= |velocity| < large_trend (mm/yr).

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses small_trend, large_trend and those of is_seasonal

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["small_trend"]) & (tsf["abs_v"] < thresh_dict["large_trend"])

def is_linear(tsf, thresh_dict):
    """
    Linear (shared by classes 5, 6): small rmse (<= lin_rmse_max, mm) and high R² (>= lin_r2_min) of the line fit.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses lin_rmse_max, lin_r2_min

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return (tsf["lin_rmse"] <= thresh_dict["lin_rmse_max"]) & (tsf["lin_r2"] >= thresh_dict["lin_r2_min"])

def linear_large_trend(tsf, thresh_dict):
    """
    Class 5, linear + large trend: linear (is_linear) and |velocity| >= large_trend (mm/yr).

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses large_trend and those of is_linear

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return is_linear(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["large_trend"])

def linear_small_trend(tsf, thresh_dict):
    """
    Class 6, linear + small trend: linear (is_linear) and small_trend <= |velocity| < large_trend (mm/yr).

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses small_trend, large_trend and those of is_linear

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return is_linear(tsf, thresh_dict) & (tsf["abs_v"] >= thresh_dict["small_trend"]) & (tsf["abs_v"] < thresh_dict["large_trend"])

def linear_no_trend(tsf, thresh_dict):
    """
    Class 7, linear without trend (stable): rmse of the line fit <= lin_rmse_max, |velocity| < small_trend and no
    oscillation (seasonal amplitude <= stable_amp_max). R² is not used: a line without slope explains no
    variance, so R² is ~0 by definition; the amplitude is checked because a small sine also stays within the
    rmse limit.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses lin_rmse_max, small_trend, stable_amp_max

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return ((tsf["lin_rmse"] <= thresh_dict["lin_rmse_max"]) & (tsf["abs_v"] < thresh_dict["small_trend"]) &
            (tsf["season_amp"] <= thresh_dict["stable_amp_max"]))

def seasonal_no_trend(tsf, thresh_dict):
    """
    Class 8, seasonal without trend: seasonal (is_seasonal) and |velocity| < small_trend (mm/yr).

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses small_trend and those of is_seasonal

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return is_seasonal(tsf, thresh_dict) & (tsf["abs_v"] < thresh_dict["small_trend"])

def noise(tsf, thresh_dict):
    """
    Class 12, noisy: signal-to-noise ratio (std of the line + sine fit / noise) < noise_snr. Checked before the
    three non-linear classes, so these only get series with a clear signal. A fast series (|v| >= large_trend)
    is practically never noisy: 5 mm/yr over 5 years moves it by ~25 mm, far above the typical noise.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses noise_snr

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    return tsf["snr"] < thresh_dict["noise_snr"]

# Classes 9 ... 11, non-linear: the series no earlier rule caught (not a step, not seasonal, not linear, not noisy),
# split by |velocity| like the seasonal and linear classes. Mostly a line plus irregular, correlated scatter.
# The three masks together cover every |velocity|, so they are the last rules and the default of np.select is
# only reached for series without a velocity (NaN).

def non_linear_no_trend(tsf, thresh_dict):
    """
    Class 9, non-linear without trend: |velocity| < small_trend (mm/yr), for the series no earlier rule caught.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses small_trend

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
    
    return tsf["abs_v"] < thresh_dict["small_trend"]

def non_linear_small_trend(tsf, thresh_dict):
    """
    Class 10, non-linear + small trend: small_trend <= |velocity| < large_trend (mm/yr), for the series no
    earlier rule caught.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses small_trend, large_trend

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """
   
    return (tsf["abs_v"] >= thresh_dict["small_trend"]) & (tsf["abs_v"] < thresh_dict["large_trend"])

def non_linear_large_trend(tsf, thresh_dict):
    """
    Class 11, non-linear + large trend: |velocity| >= large_trend (mm/yr), for the series no earlier rule caught.

    Arguments:
        tsf -- dict, features from compute_ts_features
        thresh_dict -- dict, thresholds from argparse; uses large_trend

    Returns:
        ndarray of bool (n_series,), True = the series fulfils the criterion
    """

    return tsf["abs_v"] >= thresh_dict["large_trend"]

def classify_burst(csv_path, thresh_dict, geom, rules, classes, n):
    """
    Classifies all time series of one preprocessed burst csv, writes the class into the csv, and counts and
    samples the classes of the series inside the region's core.

    A series gets the class of the first mask in rules it fulfils (np.select); the default 9 is only reached by
    series no mask catches, which with the three non-linear rules at the end are only series without a velocity.
    The csv is overwritten with the extra Int8 column "ts_class" for all its points (ring included); the
    counts and the sample only use the points inside geom.

    Arguments:
        csv_path -- str or Path, a *_PREPROCESSED.csv
        thresh_dict -- dict, classification thresholds from argparse
        geom -- shapely Polygon, core of the region (EPSG:3035, like easting/northing)
        rules -- list of (class number, mask function), in priority order
        classes -- list of int, the class numbers of rules in the same order
        n -- int, maximum number of sampled series per class

    Returns:
        counts -- ndarray (len(TS_CLASSES),), number of core series per class 1 ... 12
        out -- dict {class: (dcols, ndarray (<= n, n_dates))}, the randomly sampled core series of every class
               that occurs in the core, together with the date columns of the burst
    """

    ###################################
    # 1) Classification of time series 

    # get the override schema and the date cols    
    overrides, dcols = s02.schema_date_cols(csv_path, s02.EGMS_FLOAT_COLS)
    
    df = pl.read_csv(csv_path, schema_overrides=overrides)

    # returns the features, the values, the dates
    tsf, _, _ = compute_ts_features(df, thresh_dict, dcols)
    # generated the boolean masks for every function/criterion that is applied
    masks = [f(tsf, thresh_dict) for _, f in rules]
    # applying the boolean masks: per series the class of the first True mask (default only without a velocity)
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
    # class counts 1 ... 12 (bincount starts at 0, so [1:]); must always have length len(TS_CLASSES)
    counts = np.bincount(core_labels.to_numpy(), minlength=len(TS_CLASSES) + 1)[1:]

    ###################################
    # 3) Sampling time series for the density plotting

    sampled = core_ts.filter(pl.int_range(pl.len()).shuffle(seed=143).over("ts_class") < n)

    out = {}
    for (c,), g in sampled.partition_by("ts_class", as_dict=True).items():
        out[c] = (dcols, g.select(dcols).to_numpy())   # values shape: (n_rows, n_dates)

    # counts: an array of length len(TS_CLASSES), core series per class
    # out: a dictionary with classes as keys, and tuples as values. tuples contain the time series data
    return counts, out

def classification_summary_md(study_areas_gdf, samples, n):
    """
    Builds the s03 part of the markdown log: the class counts of all regions, the class shares per set and per
    region, and the sampled series of every class.

    Arguments:
        study_areas_gdf -- geopandas.GeoDataFrame, the region table with "class_stats" (len(TS_CLASSES) counts per region)
        samples -- list of dicts, one per region: {class: [(dcols, ndarray (n_series, n_dates)), ...]}
        n -- int, maximum sampled series per class and burst (only for the text)

    Returns:
        body -- str, markdown with figure markers
        figures -- dict {name: matplotlib Figure}, for s01.write_md_log
    """
    set_names = {0: "train", 1: "dev", 2: "cal", 3: "val"}
    figures = {}

    # class counts per region as one array (n_regions, n_classes); regions without core series are left out
    counts = np.array(study_areas_gdf["class_stats"].tolist())
    keep = counts.sum(axis=1) > 0
    gdf, counts = study_areas_gdf[keep], counts[keep]

    # 1) all regions together: one bar per class
    parts = ["## Time series classes",
             f"Core series of {keep.sum()} regions ({(~keep).sum()} regions without core series left out).",
             s01.figure_marker("class_counts")]
    figures["class_counts"] = xx.plot_class_counts(counts.sum(axis=0), TS_CLASSES)

    # 2) shares per set
    rows = []
    for s, name in set_names.items():
        c = counts[(gdf["set"] == s).to_numpy()].sum(axis=0)
        rows.append({"set": name, "series": f"{c.sum():,}"} |
                    {f"{k}) {v}": f"{x / max(c.sum(), 1):.2%}" for (k, v), x in zip(TS_CLASSES.items(), c)})
    parts += ["### Shares per set", s01.table_to_md(rows)]

    # 3) regions x classes, sorted by set, then name
    shares = counts / counts.sum(axis=1, keepdims=True)
    labels = [f"{r.location} · {set_names[r.set]} · {k:,}" for r, k in zip(gdf.itertuples(), counts.sum(axis=1))]
    order = np.lexsort((gdf["location"].to_numpy(), gdf["set"].to_numpy()))
    figures["class_heatmap"] = xx.plot_class_heatmap(shares[order], [labels[i] for i in order], TS_CLASSES)
    parts += ["### Shares per region", "Row label: region · set · core series.", s01.figure_marker("class_heatmap")]

    # 4) the sampled series, all regions merged per class: {class: [(dcols, array), ...]}
    merged = defaultdict(list)
    for region_samples in samples:
        for c, blocks in region_samples.items():
            merged[c] += blocks
    figures["class_series"] = xx.plot_class_series(merged, TS_CLASSES)
    parts += ["### Sampled series per class",
              f"Up to {n} random core series per class and burst, so the panels show the form of the classes, "
              f"not their frequency. Seasonal classes are shown minus the fitted line of every series.",
              s01.figure_marker("class_series")]

    return "\n\n".join(parts), figures


##############################################################################
#============================================================================#
# 3) Processing
#============================================================================#
##############################################################################

def classify_per_region(row, thresh_dict, rules, classes, n):
    """
    Classifies all preprocessed burst csvs of one region (classify_burst) and sums their class counts.

    Arguments:
        row -- row of study_areas_gdf; uses "region_path" and "geometry" (core polygon)
        thresh_dict, rules, classes, n -- passed on to classify_burst

    Returns:
        region_counts -- list of len(TS_CLASSES) int, core series per class 1 ... 12 over all bursts of the region
        merged_samples -- defaultdict {class: [(dcols, ndarray), ...]}, one tuple per burst in which the class
                          occurs in the core
    """

    region_csvs = [s02.preprocessed_path(c) for c in s02.burst_csvs_for_region(row["region_path"])]
    geom = row["geometry"]

    region_counts = np.zeros(len(TS_CLASSES), dtype=int)
    merged_samples = defaultdict(list)

    for csv in region_csvs:
         # returns the counts: array of counts per class, length len(TS_CLASSES) ([23, 54, 75...])
         # the samples: dictionary with classes as keys; tuples as values (tuples contain the time series):
         # {1: (dcols, 2darray of ts values), 2: (....)}
         counts, samples = classify_burst(csv, thresh_dict, geom, rules, classes, n)
         # count arrays are just added up to get the class count per region
         region_counts += counts
         # The samples are combined into lists of tuples which are the values of the dict
         # {1: [(dcols_burst_a, array_a), (dcols_burst_b, array_b), ....], 2: [(dcols_burst_a, array_a)...]...}
         for ts_class, pair in samples.items():
            merged_samples[ts_class].append(pair)

    # so in the end returns: list of class counts for the whole region
    # dictionary with classes as keys and lists of tuples as values
    return region_counts.tolist(), merged_samples
        

##############################################################################
#============================================================================#
# 4) Main
#============================================================================#
##############################################################################


def main(thresh_dict, n):
    """
    Classifies the time series of all regions, writes the class into every *_PREPROCESSED.csv (column
    "ts_class"), stores the core class counts per region as "class_stats" in the region table and collects
    the sampled series for the report.

    Arguments:
        thresh_dict -- dict, classification thresholds from argparse (without n)
        n -- int, maximum number of sampled series per class and burst
    """

    # the rules in priority order: a series gets the class of the first rule it fulfils. Steps first (they would
    # otherwise look non-linear or noisy), then the winter-gap bursts (steps can hide in the gap), the seasonal and
    # linear shapes, the noisy series, and last the non-linear rest split by |velocity|
    rules = [(1, persistent_step),
         (2, winter_gap_step),
         (8, seasonal_no_trend),
         (4, seasonal_small_trend),
         (3, seasonal_large_trend),
         (7, linear_no_trend),
         (6, linear_small_trend),
         (5, linear_large_trend),
         (12, noise),
         (9, non_linear_no_trend),
         (10, non_linear_small_trend),
         (11, non_linear_large_trend)]

    # creates a list of the class numbers
    classes = [c for c, _ in rules]
    
    # read the geodataframe
    study_areas_gdf = s01.study_areas_io("read", base_path=Path(__file__).parent / "../../assets/study_areas_gdf")

    result = study_areas_gdf.apply(classify_per_region, axis=1, thresh_dict=thresh_dict, rules=rules, classes=classes, n=n)

    # assign the class counts to the gdf column
    study_areas_gdf["class_stats"] = result.str[0]

    # list of dictionaries: one dict per region
    # each dict: classes as keys, values are lists of tuples. one tuple originates from the samples from one burst
    # all the bursts per region make up the lists of tuples. 
    samples = result.str[1].tolist()

    s01.study_areas_io("write", study_areas_gdf, base_path=Path(__file__).parent / "../../assets/study_areas_gdf")

    return study_areas_gdf, samples

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # trend: |velocity| (mm/yr) of the line + annual sine fit
    parser.add_argument("--small-trend", dest="small_trend", type=float, default=2.0,
                        help="mm/yr, |velocity| below this = no trend")
    parser.add_argument("--large-trend", dest="large_trend", type=float, default=5.0,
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
                        help="the level W-3W values after the step, relative to the level 3W-W values before it, "
                             "keeps at least this share of the step")

    # winter gap
    parser.add_argument("--gap-days", dest="gap_days", type=int, default=90,
                        help="this many days or more without data between November and April = winter gap")

    ###################################################
    # other parameters unrelated to the classification
    parser.add_argument("--n", dest="n", type=int, default=50,
                            help="number of ts samples per burst per class used for the plotting in the .md report")

    args = parser.parse_args()

    thresh_dict = dict(vars(args))   # copy, so that args stays complete
    n = thresh_dict.pop("n")         # removes "n" from the dict and returns its value

    # record the starttime for the report
    start = datetime.now()
    study_areas_gdf, samples = main(thresh_dict, n)
    body, figures = classification_summary_md(study_areas_gdf, samples, n)
    s01.write_md_log("s03_classify_time_series", start, vars(args), body=body, figures=figures)
