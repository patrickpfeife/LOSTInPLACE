#######################################
# s04_build_training_dataset

##############################################################################
#============================================================================#
# 1) Import Statements
#============================================================================#
##############################################################################

import argparse
import polars as pl
import numpy as np
import shapely
import rasterio
import geopandas as gpd
import json

import s01_download_data as s01
import s02_preprocessing as s02
import xx_plotting as xx

from pathlib import Path
from datetime import datetime
from pyproj import Transformer
from rasterio.transform import rowcol
from rasterio.windows import Window
from scipy.spatial import cKDTree

################################################
# 1.1) Constants
################################################

# minimum overlap of a burst with the core (m2) and minimum number of points in it
MIN_AREA, MIN_PTS = 4_000_000, 1_000

# AlphaEarth satellite embedding (GSE), read from the open bucket (anonymous HTTPS, no account needed)
GSE_YEAR = 2025
GSE_BUCKET_URL = "https://storage.googleapis.com/"
GSE_INDEX_URL = GSE_BUCKET_URL + "alphaearth_foundations/satellite_embedding/v1/annual/aef_index.csv"
# the 0.8 GB index csv is reduced once to this small parquet (gitignored)
GSE_INDEX_PATH = Path(__file__).parent / "../../assets/gse_index.parquet"
GSE_NODATA, GSE_BANDS = -128, 64
# the time series classes from the classification step (s03), {class number: name}
from s03_classify_time_series import TS_CLASSES
# the class numbers 1 ... 12 as an array; in every per-class array of this script class c sits at index c - 1
CLASSES = np.array(list(TS_CLASSES))


##############################################################################
#============================================================================#
# 2) Helper Functions
#============================================================================#
##############################################################################

################################################
#====== Section 1: Count and Quota Helpers =====#
################################################
# Used by main to count the points per burst and class and to turn the counts into class quotas, in the order
# they're first called.

def preproc_csvs_for_region(region_path):
    """
    Lists the preprocessed burst csvs (s02) of one region, both orbit directions.

    Arguments:
        region_path -- str or Path, the region's folder

    Returns:
        csvs -- list of Path, the "*_PREPROCESSED.csv" files
    """
    return [s02.preprocessed_path(c) for c in s02.burst_csvs_for_region(region_path)]


def count_points_in_aoi(csvs, aoi, buffer_m):
    """
    Counts the points of a region per burst and time series class, for the LSTM (all points of the overlap of burst
    and core, n_core) and for the seeds (the points further than buffer_m from the overlap's edge, n_center). Only
    the bursts that pass MIN_AREA / MIN_PTS are counted -- the same rule as select_area_and_buffer_burst_edges, so
    the quotas computed from these counts point to exactly the points the burst step sees.

    Arguments:
        csvs -- list of Path, the region's preprocessed burst csvs
        aoi -- shapely Polygon (EPSG:3035), the region's core
        buffer_m -- float, edge margin (m) inside the overlap

    Returns:
        counts -- polars.DataFrame, one row per (accepted burst, class that occurs in it): ts_class (Int8),
            n_center and n_core (UInt32), burst_csv (String, str of the csv path; the key to look up a burst's quotas)
    """

    bursts = []

    for csv in csvs:
        # read only the coordinates and the ts class column
        df = pl.read_csv(csv, columns=["easting", "northing", "ts_class"],
                         schema_overrides=s02.EGMS_FLOAT_COLS | {"ts_class": pl.Int8})
        # pts = one shapely Point per row; area_intersected = burst hull ∩ core; in_area = bool per row, True inside it
        pts, area_intersected, in_area = overlap_with_aoi(df,aoi)

        # only if the overlap is large enough and holds enough points the burst is counted
        if area_intersected.area < MIN_AREA or in_area.sum() < MIN_PTS:
            continue

        # the points further than buffer_m from the overlap's edge (seed-eligible)
        in_center = shapely.contains(area_intersected.buffer(-buffer_m), pts)

        # per class: the center points (sum of the bool column) and all points of the overlap (number of rows)
        per_burst = (df.select("ts_class")
                 .with_columns(pl.Series("in_area", in_area), pl.Series("in_center", in_center))
                 .filter(pl.col("in_area"))                                            # only the overlap
                 .group_by("ts_class")
                 .agg(pl.col("in_center").sum().alias("n_center"), pl.len().alias("n_core"))
                 .with_columns(pl.lit(str(csv)).alias("burst_csv")))

        bursts.append(per_burst)

    # handling the edge case of no burst passing the min area and min points check.
    if not bursts:
        return pl.DataFrame(schema={"ts_class": pl.Int8, "n_center": pl.UInt32, "n_core": pl.UInt32, "burst_csv": pl.String})

    return pl.concat(bursts)


def overlap_with_aoi(burst, aoi):
    """
    Intersects the convex hull of a burst's points with an AOI and flags the points inside the overlap.

    Arguments:
        burst -- polars.DataFrame with easting and northing (EPSG:3035)
        aoi -- shapely Polygon (EPSG:3035), the region's core

    Returns:
        pts -- numpy array of shapely Points, one per row of burst
        area_intersected -- shapely geometry, burst hull ∩ aoi
        in_area -- numpy bool array, True for the points inside area_intersected
    """
    pts = shapely.points(burst["easting"].to_numpy(), burst["northing"].to_numpy())
    area_intersected = shapely.convex_hull(shapely.multipoints(pts)).intersection(aoi)
    in_area = shapely.contains(area_intersected, pts)
    return pts, area_intersected, in_area


def assign_n_seed_points_to_regions(counts, count_col, p, m):
    """
    Turns the counts into point quotas per burst and class, set by set: per set the class quotas Q_c
    (set_class_quotas, from the pooled shares p), each Q_c spread over the set's regions with the region exponent m
    (split_with_overflow), and each region's quota over its bursts by their share of the region's points of that
    class. Used for the LSTM (count_col = "n_core") and for the seeds (count_col = "n_center"); the quotas are still
    point numbers (floats), the seeds are derived from them afterwards (find_n_seed_points).

    Arguments:
        counts -- polars.DataFrame, one row per (burst, class) of all sets, with burst_csv, ts_class, n_center, n_core,
            location and set (see main, phase 1)
        count_col -- str, "n_core" or "n_center", the column the quotas are computed from
        p -- numpy float array (len(CLASSES),), the pooled target class shares (see pooled_class_shares)
        m -- float in [0, 1], region exponent: 0 = every region the same share, 1 = by the region's size

    Returns:
        counts -- polars.DataFrame, the input with one new Float64 column f"q_{count_col}": the burst's quota of
            points of that class (0 where the class has no quota)
    """

    out = []

    for s in counts["set"].unique():
        cs = counts.filter(pl.col("set") == s)

        # the set's points per class, as a dict {class: count}:
        # .group_by splits the rows by class, .agg sums count_col within every group, and the resulting
        # (class, count) rows from .iter_rows are turned into the dict
        sums = dict(cs.group_by("ts_class").agg(pl.col(count_col).sum()).iter_rows())
        # the comprehension looks up the values in the order of CLASSES, 0 for classes the set doesn't have
        N_set = np.array([sums.get(c, 0) for c in CLASSES])

        # the points every class of the set has to deliver (Q_c)
        Q = set_class_quotas(N_set, p)

        # the points of every class per region (n_rc)
        regions = cs.group_by("location", "ts_class").agg(pl.col(count_col).sum().alias("n_rc"))

        # per class with a quota: spread Q_c over the regions, the region quotas q_rc go into a column next to n_rc
        q_rc_list = []

        for c in (CLASSES[Q > 0]):
            df = regions.filter(pl.col("ts_class") == c)
            q_rc = split_with_overflow(Q[c-1], df["n_rc"].to_numpy(), m)
            q_rc_list.append(df.with_columns(pl.Series("q_rc", q_rc)))

        # one row per (region, class with a quota): location, ts_class, n_rc, q_rc
        region_quotas = pl.concat(q_rc_list)

        # region quota and region total onto every burst row of that region and class; left join, so the burst rows
        # of classes without a quota stay (with null)
        cs_joined = cs.join(region_quotas, on=["location", "ts_class"], how="left")

        # burst quota = region quota x burst's share of the region's points of that class
        cs_joined = cs_joined.with_columns(
            pl.when(pl.col("n_rc") > 0)
              .then(pl.col("q_rc") * pl.col(count_col) / pl.col("n_rc"))
              .otherwise(0.0)            # n_rc null (Q = 0) or 0 (no points of the class in the region)
              .alias(f"q_{count_col}")
        ).drop("n_rc", "q_rc")           # helper columns not needed anymore

        out.append(cs_joined)

    return pl.concat(out)                # counts of all sets + q_n_center (or q_n_core)


def pooled_class_shares(counts, count_col, n):
    """
    Target share of every class, pooled over all sets: p_c = N_c ** n / sum_k N_k ** n with N_c the points of
    class c over all bursts. The exponent tempers the natural shares: n = 1 keeps them, n = 0 gives every present
    class the same share. The same p is used for every set (see set_class_quotas).

    Arguments:
        counts -- polars.DataFrame, one row per (burst, class) of all sets (see main, phase 1)
        count_col -- str, "n_core" or "n_center"
        n -- float in [0, 1], class exponent

    Returns:
        p -- numpy float array (len(CLASSES),), the shares in the order of CLASSES; they add up to 1, classes
            without points get exactly 0
    """
    # this sums the class counts over all bursts
    # N is a df with as many rows as classes that occur, the class count in each row
    N = counts.group_by("ts_class").agg(pl.col(count_col).sum())

    # Turning the class counts into a numpy array in the order of CLASSES, 0 for classes that don't occur
    lookup = dict(zip(N["ts_class"], N[count_col]))
    class_counts = np.array([lookup.get(c, 0) for c in CLASSES])
    # only the present classes get a share; the mask is needed because 0 ** 0 = 1 would give an absent class a
    # share when n = 0
    present = class_counts > 0
    p = np.zeros(len(CLASSES)); p[present] = class_counts[present] ** n / (class_counts[present] ** n).sum()

    return p


def set_class_quotas(N_set, p):
    """
    Class quotas of one set: the pooled shares p, renormalised over the classes the set has, scaled to the largest
    total the set can deliver. That total is T = min_c N_c / p_c, so the class that runs out first is taken in full
    and every other class gets T * p_c (never more than it has).

    Arguments:
        N_set -- numpy array (len(CLASSES),), the set's points per class (count_col summed over its bursts)
        p -- numpy float array (len(CLASSES),), the pooled shares (see pooled_class_shares)

    Returns:
        Q -- numpy float array (len(CLASSES),), the points every class of the set has to deliver (0 if absent)
    """
    # take out classes that are not present in the set
    present_classes = N_set > 0

    # the pooled shares renormalised over the present classes, so they add up to 1 again
    p_s = p[present_classes] / p[present_classes].sum()

    # largest total the set can deliver with these shares: the class that runs out first decides
    T = (N_set[present_classes] / p_s).min()

    # the quota per class; the minimum only guards against float error for the class that is taken in full
    Q = np.zeros(len(CLASSES)); Q[present_classes] = np.minimum(T * p_s, N_set[present_classes])

    return Q


def split_with_overflow(quota, avail, m):
    """
    Spreads the quota of one class over the regions of a set with weights avail ** m. A region never delivers more
    than it has: a region that would get too much gives everything it has and is closed, and the rest is spread
    again over the regions still open, until everything fits.

    Arguments:
        quota -- float, Q_c of one class in one set (never more than avail.sum(), see set_class_quotas)
        avail -- numpy array (R,), the points of that class per region (n_rc)
        m -- float in [0, 1], region exponent: 0 = every region the same share, 1 = by the region's size

    Returns:
        share -- numpy float array (R,), the quota of every region (q_rc), in the order of avail; adds up to quota
    """
    avail = np.asarray(avail, dtype=float)    # points of this class per region, shape (R,)
    share = np.zeros(len(avail))              # result: points each region delivers
    open_ = avail > 0                         # regions that can still take more; empty regions start closed

    while open_.any():
        # what the open regions still have to deliver: quota minus what the closed (full) regions already give
        rest = quota - share[~open_].sum()

        # split the rest over the open regions by their weight
        w = avail[open_] ** m
        share[open_] = rest * w / w.sum()

        # regions that got more than they have
        over = open_ & (share > avail)
        if not over.any():
            break                             # everything fits, done

        # those regions give everything they have and are closed; the next pass splits the new rest
        share[over] = avail[over]
        open_ = open_ & ~over

    return share


def find_n_seed_points(q_points, k_nearest, pool_factor):
    """
    Turns the seed point quotas into numbers of seeds: every seed later takes up to k_nearest pool points around it,
    so the point quota is divided by pool_factor * k_nearest and rounded up. On average every seed then has
    pool_factor * k_nearest seed-eligible points of its class and burst for itself. E.g. quotas [0, 30, 4000] with
    k_nearest = 25 and pool_factor = 2 give [0, 1, 80] seeds.

    Arguments:
        q_points -- numpy float array, the seed point quota per (burst, class) row (q_n_center)
        k_nearest -- int, maximum number of pool points per seed
        pool_factor -- float >= 1, seed-eligible points per seed in units of k_nearest

    Returns:
        n_seeds -- numpy int64 array, the seeds per (burst, class), same length and order as q_points
    """
    n_seeds = q_points / (pool_factor * k_nearest)
    # round up so every class with a quota gets at least one seed, even if the computed number was smaller than one
    n_seeds = np.ceil(n_seeds)
    # ceil returns float so turn into integers
    return n_seeds.astype(np.int64)


################################################
#====== Section 2: Seed and Pool Helpers ======#
################################################
# Used by build_train_dataset_per_burst, in the order they're first called (a helper's own helpers right after it).

def select_area_and_buffer_burst_edges(burst, aoi, buffer_m):
    """
    Cuts a burst down to its overlap with the region's core and flags the seed-eligible points. Bursts whose overlap
    is smaller than MIN_AREA or holds fewer than MIN_PTS points are rejected. All points of the overlap are kept
    (pool candidates); in_center = 1 marks the points further than buffer_m from the overlap's edge (possible seeds).

    Arguments:
        burst -- polars.DataFrame with easting and northing (EPSG:3035)
        aoi -- shapely Polygon (EPSG:3035), the region's core
        buffer_m -- float, edge margin (m) inside the overlap without seeds

    Returns:
        burst -- polars.DataFrame, the points of the overlap with an int8 column in_center (None if rejected)
        area_intersected -- shapely geometry, burst hull ∩ core (None if rejected)
        n_pts -- int, number of points in the overlap (None if rejected)
    """
    # Turn the csv columns into spatial objects and build the hull around them
    pts = shapely.points(burst["easting"].to_numpy(), burst["northing"].to_numpy())
    burst_poly = shapely.convex_hull(shapely.multipoints(pts))

    # Compute the intersection of the aoi polygon (already in EPSG:3035) and the burst
    area_intersected = burst_poly.intersection(aoi)

    #########################################
    # Before processing any more, we check whether the burst overlaps significantly with the aoi
    # minimal overlaps can be ignored, they do not contribute much to the training

    # points inside the overlap, computed once and reused for the filter below
    in_area = shapely.contains(area_intersected, pts)
    n_pts = int(in_area.sum())

    # Reject the burst, the edge margin would shrink the overlap even more and hardly any seeds could survive
    if area_intersected.area < MIN_AREA or n_pts < MIN_PTS:
        return None, None, None

    ##########################################
    # Find the points that are in the inner zone or buffer zone and flag them

    inner = area_intersected.buffer(-buffer_m)
    in_center = shapely.contains(inner, pts)

    burst = burst.with_columns(pl.Series("in_center", in_center.astype(np.int8)))
    burst = burst.filter(pl.Series(in_area))     # keep all points in the overlap

    return burst, area_intersected, n_pts


def select_seed_nodes(seeds_per_class, class_order, burst, burst_name, seed_log, min_dist_seeds=100.0, rng_seed=42):
    """
    Flags the seed points of a burst, class by class: per class the burst's seed quota is drawn at random among the
    in_center points of that class, and every seed must be at least min_dist_seeds from every seed chosen so far.
    The classes pick from rarest to most common, so the common classes can't block the few places of a rare class.
    Shortfalls are not redistributed; intended vs found per class go to seed_log.

    Arguments:
        seeds_per_class -- dict {int class: int seeds}, the burst's seed quota per class (a missing class = 0 seeds)
        class_order -- list of int, the set's classes from rarest to most common (see main, phase 2)
        burst -- polars.DataFrame, all points of the overlap with easting, northing, in_center and ts_class
        burst_name -- str, used in the log
        seed_log -- list, one dict {"burst": burst_name, "per class": {class: (intended, found)}} is appended
            (markdown log of the run)
        min_dist_seeds -- float, minimum distance (m) between any two seeds (0 = off)
        rng_seed -- int, seed for reproducibility

    Returns:
        burst -- the input with an int8 column "seed" (1 = seed, 0 = other, margin points always 0)
    """
    rng = np.random.default_rng(rng_seed)

    # only points outside the edge margin are eligible, elig holds their row indices in burst
    elig = np.flatnonzero(burst["in_center"].to_numpy() == 1)
    E = burst["easting"].to_numpy()[elig]
    N = burst["northing"].to_numpy()[elig]
    # python lists for fast scalar access inside the loops below
    xs, ys = E.tolist(), N.tolist()
    # chosen[i] marks whether eligible point i became a seed
    chosen = np.zeros(len(elig), dtype=bool)

    # spatial hash of the accepted seeds for the minimum distance
    # hash cell size = min_dist_seeds, so a seed that is too close must lie in the same or one of the 8 neighbouring cells
    g = min_dist_seeds
    seed_hash = {}

    def far_enough(x, y):
        # checks whether a point keeps min_dist_seeds to every seed accepted so far
        if g <= 0:
            return True
        kx, ky = int(x // g), int(y // g)
        # only the 3 x 3 neighbourhood of hash cells has to be searched
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for sx, sy in seed_hash.get((kx + dx, ky + dy), ()):
                    # squared distances avoid the sqrt
                    if (sx - x) ** 2 + (sy - y) ** 2 < g * g:
                        return False
        return True

    def accept(i):
        # flags point i as seed and registers it in the spatial hash
        chosen[i] = True
        if g > 0:
            seed_hash.setdefault((int(xs[i] // g), int(ys[i] // g)), []).append((xs[i], ys[i]))

    def take(idx, n):
        # visits the candidates idx in random order and accepts up to n that are far enough from all seeds
        # returns the number actually accepted (can be < n if too many candidates are too close)
        n_acc = 0
        for i in rng.permutation(idx):
            if n_acc == n:
                break
            if far_enough(xs[i], ys[i]):
                accept(i)
                n_acc += 1
        return n_acc

    # the class of every eligible point, in the same order as elig (so position i in cls = position i in elig)
    cls = burst["ts_class"].to_numpy()[elig]

    # {class: (intended, found)} for the log
    per_class = {}

    # the classes pick their seeds one after the other, rarest first
    for c in class_order:
        n = seeds_per_class.get(c, 0)
        if n == 0:
            continue
        # positions within elig of the class-c points, the form take expects
        idx = np.flatnonzero(cls == c)
        # found < intended: too many class-c points were closer than min_dist_seeds to seeds already chosen
        per_class[c] = (n, take(idx, n))

    # intended vs found per class, collected for the markdown log that is written at the end of the run
    seed_log.append({"burst": burst_name, "per class": per_class})

    # map the chosen eligible points back to the full burst rows
    seed = np.zeros(burst.height, dtype=np.int8)
    seed[elig[chosen]] = 1

    return burst.with_columns(pl.Series("seed", seed))


def select_lstm_series(burst, lstm_per_class, rng_seed=43):
    """
    Flags the series of a burst that go into the LSTM pre-training set (s05): per class the burst's LSTM quota is
    drawn at random among all points of the overlap of that class. No minimum distance and no edge margin, the LSTM
    only sees single series. Independent of the seeds and pools: a row can be an LSTM series and a seed or pool point.

    Arguments:
        burst -- polars.DataFrame, all points of the overlap with ts_class
        lstm_per_class -- dict {int class: int series}, the burst's LSTM quota per class
        rng_seed -- int, seed for reproducibility (not the seeds' 42, so the two draws use different random sequences)

    Returns:
        burst -- the input with an int8 column "lstm" (1 = series is in the LSTM set, 0 = not)
    """
    rng = np.random.default_rng(rng_seed)

    # extracting the classes in a numpy compatible format
    cls = burst["ts_class"].to_numpy()

    # the flag per row, nothing selected at the start
    lstm = np.zeros(burst.height, dtype=np.int8)

    # for every class the series are drawn at random, without drawing a row twice
    for c, n in lstm_per_class.items():
        idx = np.flatnonzero(cls == c)
        # the quota was rounded up in main, so it can be one more than the points there are
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
        lstm[pick] = 1

    return burst.with_columns(pl.Series("lstm", lstm))


def select_candidate_pool(burst, k_nearest, max_dist, mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries, rng_seed=42):
    """
    Assigns a candidate pool to every seed of a burst: up to k_nearest points within max_dist, chosen by
    find_pool_points with randomly drawn target distances per sector (project.md §10.22). A point belongs to at most
    one pool (no reuse), and seeds never end up in another seed's pool. The minimum pool size is not applied here but
    at training time, when the graphs are redrawn from the pools every epoch.

    Arguments:
        burst -- polars.DataFrame with pid, easting, northing and seed (all points of the overlap, see select_seed_nodes)
        k_nearest -- int, maximum number of pool points per seed
        max_dist -- float, maximum distance (m) of a pool point from its seed
        mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries -- see
            find_pool_points
        rng_seed -- int, seed of the random generator: the order in which the seeds pick their points and all distance
            draws of find_pool_points, so the pools are reproducible

    Returns:
        burst -- the input with a String column "seed_pid": the pid of the seed whose pool the point belongs to
            (the seed itself included), null for points in no pool
    """
    # the coordinates of all points of the overlap (EPSG:3035, metres)
    xy = np.column_stack([burst["easting"].to_numpy(), burst["northing"].to_numpy()])
    # a KD-tree finds all points within max_dist of a seed fast, built once per burst
    tree = cKDTree(xy)

    # instead of a copy of the burst where taken points are deleted, a mask of the points that are still available
    # (deleting rows would change the row indices the tree refers to)
    # the seeds are taken out from the start, so no seed can become a pool point of another seed
    seed_idx = np.flatnonzero(burst["seed"].to_numpy() == 1)
    available = np.ones(burst.height, dtype=bool)
    available[seed_idx] = False

    # the new column, one entry per point: the pid of the seed it is assigned to, None = in no pool
    pids = burst["pid"].to_numpy()
    seed_pid = np.full(burst.height, None, dtype=object)

    # Loop over all seed points in random order, so the seeds that pick first are not always in the same corner
    rng = np.random.default_rng(rng_seed)
    for i in rng.permutation(seed_idx):
        # all points within max_dist of the seed, sorted by their distance to it
        cand = np.asarray(tree.query_ball_point(xy[i], r=max_dist), dtype=np.int64)
        cand = cand[np.argsort(np.hypot(xy[cand, 0] - xy[i, 0], xy[cand, 1] - xy[i, 1]))]
        # pools can be smaller than k_nearest in sparse areas, the minimum size is applied at training time
        pool = find_pool_points(cand, available, k_nearest, xy, xy[i], mu_mu_dist, sigma_mu_dist,
                                mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries, rng)

        # the seed and its pool points get the seed's pid
        seed_pid[i] = pids[i]
        seed_pid[pool] = pids[i]
        # the pool points are not available anymore, so in the next run they cannot be picked anymore
        available[pool] = False

    # return the burst with the new column
    return burst.with_columns(pl.Series("seed_pid", seed_pid.tolist(), dtype=pl.String))


def find_pool_points(cand_idx, available, k_nearest, xy, seed_xy, mu_mu_dist, sigma_mu_dist, mu_sigma_dist,
                    sigma_sigma_dist, min_dist_pool, tolerance, max_tries, rng, n_sectors=8):
    """
    Picks the pool points of one seed by randomly drawn target distances, so the pools are sparser and more varied
    than the nearest points (project.md §10.22). The circle around the seed is split into n_sectors equal sectors and
    visited round by round; per visit a sector gets up to max_tries draws:
      1) a mean mu ~ N(mu_mu_dist, sigma_mu_dist) and a spread sigma ~ N(mu_sigma_dist, sigma_sigma_dist),
      2) a target distance ~ N(mu, sigma), all three clipped at 0,
      3) one free point of the sector whose distance to the seed is within tolerance of the target, chosen at random.
    A sector adds at most one point per round. The rounds stop when k_nearest points are picked or a whole round
    picked nothing (no free point fits the drawn distances anymore). Points closer than min_dist_pool to the seed
    are never picked.

    Arguments:
        cand_idx -- numpy int array, row indices of all points within max_dist of the seed, sorted by distance
        available -- numpy bool array over all rows of the burst, True = point can still be picked
        k_nearest -- int, number of points to pick
        xy -- numpy array (n, 2), coordinates of all points of the burst (EPSG:3035)
        seed_xy -- numpy array (2,), coordinates of the seed
        mu_mu_dist, sigma_mu_dist -- float, mean and std (m) of the distribution the mean distance is drawn from
        mu_sigma_dist, sigma_sigma_dist -- float, mean and std (m) of the distribution the spread is drawn from
        min_dist_pool -- float, minimum distance (m) of a pool point from the seed
        tolerance -- float, a point is only taken if its distance is within this many metres of the target distance
        max_tries -- int, draws per sector and round before the next sector is visited
        rng -- numpy.random.Generator, for all draws (the one of select_candidate_pool, so the run is reproducible)
        n_sectors -- int, number of angular sectors

    Returns:
        pool -- numpy int64 array, row indices of the picked points (fewer than k_nearest if not enough fit)
    """
    # only the points that are still available
    free = cand_idx[available[cand_idx]]
    # nothing left around this seed, the pool stays empty
    if len(free) == 0:
        return free

    # compute distance of every point to the seed
    d = np.hypot(xy[free, 0] - seed_xy[0], xy[free, 1] - seed_xy[1])

    # apply min_dist_pool
    free = free[d >= min_dist_pool]
    d = d[d >= min_dist_pool]

    # the sector of every free point, from its direction as seen from the seed
    angle = np.arctan2(xy[free, 1] - seed_xy[1], xy[free, 0] - seed_xy[0])
    sector = (np.floor((angle + np.pi) / (2 * np.pi) * n_sectors).astype(np.int64)) % n_sectors

    # bookkeeping which points are already chosen
    taken = np.zeros(len(free), dtype=bool)
    pool = []

    # round by round over all sectors until the pool is full; every round each sector can add one point
    while len(pool) < k_nearest:
        # set to True as soon as any sector of this round picks a point
        picked_this_round = False
        for s in range(n_sectors):
            # the pool can get full in the middle of a round
            if len(pool) >= k_nearest: break
            # every sector gets max_tries draws to hit a point, then the next sector is visited
            for attempt in range(max_tries):
                # drawing the mu and sigma anew per attempt
                # clipping out potentially negative values with max
                mu = max(rng.normal(mu_mu_dist, sigma_mu_dist), 0.0)
                sigma = max(rng.normal(mu_sigma_dist, sigma_sigma_dist), 0.0)
                # drawing the target distance
                target = max(rng.normal(mu, sigma), 0.0)

                # creates boolean mask that returns T for a point in the right sector,
                # that is not taken yet and within the distance tolerance
                mask = (sector == s) & ~taken & (np.abs(d - target) <= tolerance)

                if mask.any():
                    # returns the indices where the mask is true
                    positions = np.flatnonzero(mask)
                    # choose one of the points randomly
                    p = rng.choice(positions)
                    # register the taken point in the bookkeeping
                    taken[p] = True
                    # p is the position within free, free[p] is the row of the point in the burst
                    pool.append(free[p])
                    picked_this_round = True
                    # one point per sector and round, on to the next sector
                    break
        # a whole round without a single pick: no more points fit the distance distribution, the pool stays smaller
        if not picked_this_round:
            break

    # int64 so that an empty pool still works as index array in select_candidate_pool
    return np.asarray(pool, dtype=np.int64)


######################################
#====== Section 3: GSE Helpers ======#
######################################
# Used by main and build_train_dataset_per_region, in the order they're first called.

def load_gse_index(year):
    """
    Loads the GSE tile index of one year: one row per tile with its UTM crs, bucket path and rectangle
    (utm_west/east/south/north in metres). On the first run the 0.8 GB csv is downloaded and reduced to a parquet
    without the large WKT column (GSE_INDEX_PATH), later runs only read that parquet.

    Arguments:
        year -- int, the embedding year (GSE_YEAR)

    Returns:
        gse_index -- polars.DataFrame, the tiles of that year
    """
    if not GSE_INDEX_PATH.exists():
        csv_path = Path(s01.pull_data_by_url(GSE_INDEX_URL, GSE_INDEX_PATH.parent, "aef_index.csv"))
        pl.scan_csv(csv_path).select(pl.exclude("WKT")).collect().write_parquet(GSE_INDEX_PATH)
        csv_path.unlink()
    return pl.read_parquet(GSE_INDEX_PATH).filter(pl.col("year") == year)


def retrieve_feature_information(graph_paths, core, gse_index, gse_log):
    """
    Samples the GSE embedding (GSE_YEAR) at the pool points (seeds included, the rows with a seed_pid) of a region's
    GRAPH tables and adds it as int8 columns gse_0 ... gse_63 (raw quantised, de-quantised at training time). The
    LSTM-only rows are not looked up and get null in all 64 columns, so "not sampled" (null) stays apart from "no
    GSE at this point" (GSE_NODATA). Every tile touching the core is opened once, and per tile only the internal
    blocks that contain points are read, all 64 bands at once. A value only counts if it is not GSE_NODATA, so a
    point outside a tile's footprint (tile rectangles of neighbouring UTM zones overlap) or over nodata can still be
    filled by another tile.

    Arguments:
        graph_paths -- list of str, the region's GRAPH parquet files (see build_train_dataset_per_burst)
        core -- shapely Polygon, the region's core (EPSG:3035)
        gse_index -- polars.DataFrame, the tile index of GSE_YEAR (see load_gse_index)
        gse_log -- list, one dict per GRAPH file with its pool points and the number of them without GSE is appended
            (markdown log)

    Returns:
        None -- overwrites every GRAPH file with the gse columns added
    """
    # all GRAPH tables of the region fit into memory, each gets an int8 array for the 64 bands and a filled mask
    graphs = [pl.read_parquet(p) for p in graph_paths]

    # only the graph points get gse, not the lstm series
    # so for every graph file, a mask is created for those points that are used in graphs
    in_graph = [g["seed_pid"].is_not_null().to_numpy() for g in graphs]

    gse = [np.full((g.height, GSE_BANDS), GSE_NODATA, dtype=np.int8) for g in graphs]
    # the LSTM-only rows count as done from the start, so the tile loop below never looks them up
    filled = [~m for m in in_graph]

    # GDAL shall not list the bucket directory when a tile is opened, and retry failed range requests.
    # HTTP/2 multiplexing, merged range requests and threaded decompression read a block (64 bands) in ~3 s instead of ~10 s
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                      GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                      GDAL_NUM_THREADS="ALL_CPUS"):
        for tile in tiles_for_core(core, gse_index):
            # the points are in EPSG:3035, the tile in its own UTM crs
            to_tile = Transformer.from_crs("EPSG:3035", tile["crs"], always_xy=True)
            # every tile is opened only once, directly from the bucket
            with rasterio.open("/vsicurl/" + GSE_BUCKET_URL + tile["path"].removeprefix("gs://")) as ds:
                # internal blocks of 1024 x 1024 px; the tiles are 8192 px wide, so there are no partial blocks
                bh, bw = ds.block_shapes[0]

                # collect the points of ALL GRAPH tables of the region that lie in this tile and have no valid value yet,
                # together with the table they belong to. The bursts of a region overlap (ascending and descending
                # cover the same core), so grouping all of them together lets every block be read only once per tile
                tab, idx, rows, cols = [], [], [], []
                for t, (g, done) in enumerate(zip(graphs, filled)):
                    todo = np.flatnonzero(~done)
                    if len(todo) == 0:
                        continue
                    x, y = to_tile.transform(g["easting"].to_numpy()[todo], g["northing"].to_numpy()[todo])
                    # only the points inside the tile rectangle
                    inside = (x >= tile["utm_west"]) & (x < tile["utm_east"]) & (y > tile["utm_south"]) & (y <= tile["utm_north"])
                    if not inside.any():
                        continue
                    # pixel row and column of every point in the tile
                    r, c = rowcol(ds.transform, x[inside], y[inside])
                    tab.append(np.full(inside.sum(), t)); idx.append(todo[inside])
                    rows.append(np.asarray(r)); cols.append(np.asarray(c))
                if not tab:
                    continue
                tab, idx, rows, cols = (np.concatenate(a) for a in (tab, idx, rows, cols))

                # group the points by internal block, every needed block is read once with all 64 bands
                block_id = (rows // bh) * 10_000 + cols // bw
                for b in np.unique(block_id):
                    in_b = np.flatnonzero(block_id == b)
                    r0, c0 = (b // 10_000) * bh, (b % 10_000) * bw
                    block = ds.read(window=Window(c0, r0, bw, bh))                # shape (64, bh, bw)
                    vals = block[:, rows[in_b] - r0, cols[in_b] - c0].T            # shape (points, 64)
                    # a value only counts if it is not nodata, otherwise another tile may still fill the point
                    ok = (vals != GSE_NODATA).any(axis=1)
                    # write the values back into the arrays of the tables the points came from
                    for t in np.unique(tab[in_b][ok]):
                        m = tab[in_b][ok] == t
                        gse[t][idx[in_b][ok][m]] = vals[ok][m]
                        filled[t][idx[in_b][ok][m]] = True

    # add the 64 columns and overwrite every GRAPH file; pool points without GSE keep GSE_NODATA and go to the log,
    # the rows not in a pool are set to null (scatter keeps the int8 dtype)
    for p, g, arr, done, m in zip(graph_paths, graphs, gse, filled, in_graph):
        gse_cols = [pl.Series(f"gse_{i}", arr[:, i]).scatter(np.flatnonzero(~m), None) for i in range(GSE_BANDS)]
        g = g.with_columns(gse_cols)
        g.write_parquet(p)
        gse_log.append({"region": Path(p).parent.parent.name, "graph file": Path(p).name,
                        "points": int(m.sum()), "without GSE": int((~done).sum())})


def tiles_for_core(core, gse_index):
    """
    Finds the GSE tiles whose UTM rectangle intersects a region's core.

    Arguments:
        core -- shapely Polygon, the region's core (EPSG:3035)
        gse_index -- polars.DataFrame, the tile index of one year (see load_gse_index)

    Returns:
        tiles -- list of dicts, one index row per tile
    """
    # cheap pre-selection on the lon/lat bounds of the tiles
    w, s, e, n = gpd.GeoSeries([core], crs="EPSG:3035").to_crs("EPSG:4326").total_bounds
    cand = gse_index.filter((pl.col("wgs84_west") < e) & (pl.col("wgs84_east") > w) &
                            (pl.col("wgs84_south") < n) & (pl.col("wgs84_north") > s))
    # exact test: the core in the tile's own UTM crs against the tile rectangle
    tiles = []
    for t in cand.iter_rows(named=True):
        core_utm = gpd.GeoSeries([core], crs="EPSG:3035").to_crs(t["crs"]).iloc[0]
        if core_utm.intersects(shapely.box(t["utm_west"], t["utm_south"], t["utm_east"], t["utm_north"])):
            tiles.append(t)
    return tiles


##################################################
#======= Section 4: Markdown Log Helper =========#
##################################################
# Used at the end of a run, for the step's part of the markdown log (see s01.write_md_log).

def training_summary_md(study_areas_gdf, quotas, log, params):
    """
    Builds the s04 part of the markdown log. Main part: a summary per set and four figures (class mix, seeds found
    vs intended, region contribution, pool sizes). Appendix: the detail tables (class quotas, graphs per class,
    per region).

    Arguments:
        study_areas_gdf -- geopandas.GeoDataFrame, the region table after main
        quotas -- polars.DataFrame, one row per (burst, class) with the counts and quotas (see main, phase 2)
        log -- dict, the lists "bursts", "seeds" and "gse" collected during the run (see build_train_dataset_per_burst,
            select_seed_nodes and retrieve_feature_information)
        params -- dict, the arguments of the run (vars(args))

    Returns:
        body -- str, markdown with figure markers
        figures -- dict {name: matplotlib Figure}, for s01.write_md_log
    """
    set_names = {0: "train", 1: "dev", 2: "cal", 3: "val"}
    regions = study_areas_gdf.loc[study_areas_gdf["set"].isin(set_names)]
    region_set = dict(zip(regions["location"], regions["set"]))
    k = params["k_nearest"]

    def pct(a, b):
        return f"{100 * a / b:.0f}%" if b else ""

    def class_name(c):
        return f"{c} {TS_CLASSES[c]}"

    def shares(a):
        return a / a.sum() if a.sum() else a.astype(float)

    #################################################
    # collect: the log entries summed up per region and per set and class
    #################################################

    keys = ["bursts", "accepted", "lstm", "seeds", "pool points", "without GSE"]
    per_region = {l: dict.fromkeys(keys, 0) for l in regions["location"]}
    # per set and class (index = class - 1)
    per_class = {s: {key: np.zeros(len(CLASSES), dtype=np.int64)
                     for key in ["lstm drawn", "seeds intended", "seeds found", "small pools"]} for s in set_names}
    pool_sizes = {s: [] for s in set_names}

    for e in log["bursts"]:
        r, s = per_region[e["region"]], region_set[e["region"]]
        r["bursts"] += 1; r["accepted"] += int(e["accepted"])
        for key in ["lstm", "seeds", "pool points"]:
            r[key] += e[key]
        for c, n in e["lstm per class"].items():
            per_class[s]["lstm drawn"][c - 1] += n
        for c, n in e["small pools per class"].items():
            per_class[s]["small pools"][c - 1] += n
        pool_sizes[s] += e["pool sizes"]
    for e in log["seeds"]:
        s = region_set[e["burst"].split("/")[0]]
        for c, (n_int, n_found) in e["per class"].items():
            per_class[s]["seeds intended"][c - 1] += n_int
            per_class[s]["seeds found"][c - 1] += n_found
    for e in log["gse"]:
        per_region[e["region"]]["without GSE"] += e["without GSE"]

    # the planned numbers per set and class, from the quota table
    planned = quotas.group_by("set", "ts_class").agg(
        pl.col("n_core", "q_n_core", "lstm", "n_center", "q_n_center", "seeds").sum())
    planned = {(r["set"], r["ts_class"]): r for r in planned.iter_rows(named=True)}
    # core points per region, to sort the regions by size
    region_core = dict(quotas.group_by("location").agg(pl.col("n_core").sum()).iter_rows())

    #################################################
    # main part: summary table and the four figures
    #################################################

    set_rows, lstm_short = [], []
    mix, contrib, found_share = {}, {}, np.full((len(set_names), len(CLASSES)), np.nan)

    for i, (s, name) in enumerate(set_names.items()):
        q = regions.loc[regions["set"] == s]
        rs = [per_region[l] for l in q["location"]]
        pc = per_class[s]
        seeds, pool = sum(r["seeds"] for r in rs), sum(r["pool points"] for r in rs)
        n_int = int(pc["seeds intended"].sum())
        set_rows.append({"set": name, "regions": len(q),
                         "bursts accepted": f"{sum(r['accepted'] for r in rs)} / {sum(r['bursts'] for r in rs)}",
                         "LSTM series": f"{sum(r['lstm'] for r in rs):,}",
                         "graphs found / intended": f"{seeds:,} / {n_int:,} ({pct(seeds, n_int)})",
                         "mean pool size": round(pool / seeds, 1) if seeds else ""})

        # LSTM drawn below its quota (only from rounding up), listed in one sentence
        lstm_quota = np.array([planned.get((s, int(c)), {}).get("lstm", 0) for c in CLASSES])
        lstm_short += [f"{name} class {c}" for c, d, qu in zip(CLASSES, pc["lstm drawn"], lstm_quota) if d < qu]

        # figure 1: available core points, LSTM series and graphs per class, as shares of the set
        n_core = np.array([planned.get((s, int(c)), {}).get("n_core", 0) for c in CLASSES])
        mix[name] = {"available": shares(n_core), "LSTM": shares(pc["lstm drawn"]),
                     "graphs": shares(pc["seeds found"])}

        # figure 2: found / intended per class (NaN where nothing was intended)
        has = pc["seeds intended"] > 0
        found_share[i, has] = pc["seeds found"][has] / pc["seeds intended"][has]

        # figure 3: every region's share of the set's LSTM series and graphs, largest region on top
        locs = sorted(q["location"], key=lambda l: -region_core.get(l, 0))
        lstm_r = np.array([per_region[l]["lstm"] for l in locs])
        seeds_r = np.array([per_region[l]["seeds"] for l in locs])
        contrib[name] = {"regions": locs, "LSTM": shares(lstm_r), "graphs": shares(seeds_r)}

    figures = {"class_mix": xx.plot_class_mix(mix, TS_CLASSES),
               "seed_shortfall": xx.plot_seed_shortfall(found_share, list(set_names.values()), TS_CLASSES),
               "region_contribution": xx.plot_region_contribution(contrib),
               "pool_sizes": xx.plot_pool_sizes({set_names[s]: np.array(v) for s, v in pool_sizes.items()}, k)}

    n_without_gse = sum(r["without GSE"] for r in per_region.values())
    notes = ["LSTM series drawn = quota in every set and class." if not lstm_short
             else f"LSTM series drawn below the quota (rounding): {', '.join(lstm_short)}."]
    if n_without_gse:
        notes.append(f"Pool points without GSE: {n_without_gse:,}.")

    #################################################
    # appendix: the detail tables
    #################################################

    quota_rows, graph_rows, region_rows = [], [], []

    for s, name in set_names.items():
        pc = per_class[s]
        for c in CLASSES:
            c = int(c)
            p = planned.get((s, c))
            if p is not None:
                quota_rows.append({"set": name, "class": class_name(c),
                                   "core points": f"{p['n_core']:,}", "LSTM quota": f"{p['lstm']:,}",
                                   "core taken": pct(p["q_n_core"], p["n_core"]),
                                   "center points": f"{p['n_center']:,}",
                                   "seed point quota": f"{round(p['q_n_center']):,}",
                                   "center taken": pct(p["q_n_center"], p["n_center"]),
                                   "seeds intended": f"{p['seeds']:,}"})
            n_int, n_found = int(pc["seeds intended"][c - 1]), int(pc["seeds found"][c - 1])
            if n_int:
                small = int(pc["small pools"][c - 1])
                graph_rows.append({"set": name, "class": class_name(c), "seeds intended": f"{n_int:,}",
                                   "seeds found": f"{n_found:,}", "found / intended": pct(n_found, n_int),
                                   f"pools < {k} points": f"{small:,}", "share of small pools": pct(small, n_found)})

    for row in regions.itertuples():
        r = per_region[row.location]
        region_rows.append({"region": row.location, "set": set_names[row.set],
                            "bursts accepted": f"{r['accepted']} of {r['bursts']}", "LSTM series": f"{r['lstm']:,}",
                            "seeds": f"{r['seeds']:,}", "pool points": f"{r['pool points']:,}",
                            "mean pool size": round(r["pool points"] / r["seeds"], 1) if r["seeds"] else "",
                            "points without GSE": r["without GSE"]})
    # sorted by set, then by number of seeds
    region_rows.sort(key=lambda r: (list(set_names.values()).index(r["set"]), -int(r["seeds"].replace(",", ""))))

    body = "\n\n".join([
        "## Summary", s01.table_to_md(set_rows), " ".join(notes),
        "## Class mix",
        f"Share of every class in the available core points, the LSTM series and the graphs (seeds found). Class "
        f"exponent n = {params['class_exponent']}: 1 keeps the available mix, 0 gives all classes the same share.",
        s01.figure_marker("class_mix"),
        "## Seeds found / intended",
        f"Shortfalls come from min_dist_seeds = {params['min_dist_seeds']} m; the classes pick rarest first.",
        s01.figure_marker("seed_shortfall"),
        "## Region contribution",
        f"Share of every region in its set; dotted line = equal share. Region exponent m = "
        f"{params['region_exponent']}: 1 by region size, 0 the same for all regions.",
        s01.figure_marker("region_contribution"),
        "## Pool sizes",
        f"Pool points per seed (seed not counted); dotted line = k_nearest = {k}.",
        s01.figure_marker("pool_sizes"),
        "## Appendix",
        "### Class quotas",
        f"Seeds = ceil(seed point quota / (pool_factor * k_nearest)), pool_factor = {params['pool_factor']}. "
        f"Taken = quota / available; the class at 100% limited the size of the set.",
        s01.table_to_md(quota_rows),
        "### Graphs per class", s01.table_to_md(graph_rows),
        "### Per region", s01.table_to_md(region_rows)])

    return body, figures


##############################################################################
#============================================================================#
# 3) Processing
#============================================================================#
##############################################################################

def build_train_dataset_per_burst(csv_path, aoi, quotas, class_order, k_nearest, log, min_dist_seeds, buffer_m,max_dist, mu_mu_dist,
                                  sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries):
    """
    Builds the GRAPH table of one burst: overlap with the core and edge margin, the burst's seed and LSTM quotas per
    class (from the quota table of main), seed selection, LSTM selection and candidate pools. The points of the pools
    (seeds included) and the LSTM series are saved, as <burst>_GRAPH.parquet next to the burst csv; the GSE columns
    are added later on region level, for the pool points only (retrieve_feature_information).

    Arguments:
        csv_path -- Path, the burst's preprocessed csv
        aoi -- shapely Polygon (EPSG:3035), the region's core
        quotas -- polars.DataFrame, the quota table of all bursts (see main, phase 2); the rows of this burst are found
            by burst_csv == str(csv_path), their columns seeds and lstm give the burst's quotas per class
        class_order -- list of int, the classes of the region's set from rarest to most common (see select_seed_nodes)
        k_nearest -- int, maximum number of pool points per seed
        log -- dict, the lists of the markdown log (see main); one entry is appended to log["bursts"]
        min_dist_seeds, buffer_m, max_dist -- see main
        mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries -- see
            find_pool_points

    Returns:
        graph_path -- str, path of the GRAPH file (None if the burst is rejected or has nothing to save)
    """

    #################################################
    # 1) Load, check point availability and buffer
    #################################################

    # one entry per burst csv for the markdown log, filled in step by step (region = folder name); all keys get a
    # start value, so a rejected burst can be summed up in training_summary_md like any other
    p = Path(csv_path)
    entry = {"region": p.parent.parent.name, "accepted": False, "n_center": 0, "seeds intended": 0, "lstm intended": 0,
            "seeds": 0, "pool points": 0, "lstm": 0, "lstm per class": {}, "small pools per class": {},
            "pool sizes": []}
    log["bursts"].append(entry)

    overrides, date_cols = s02.schema_date_cols(p, s02.EGMS_FLOAT_COLS)

    # the columns needed later: s06 reads latitude, longitude, easting, northing, mean_velocity and incidence_angle
    # (+ seed_pid and the gse columns), s05 the time series (date columns) and ts_class, s04 itself pid, the
    # coordinates and ts_class
    columns = ["pid", "latitude", "longitude", "easting", "northing", "incidence_angle", "mean_velocity", "ts_class"] + date_cols

    # Load the csv
    burst = pl.read_csv(csv_path, columns=columns, schema_overrides=overrides | {"ts_class": pl.Int8})

    # Burst is now only the points intersecting the core, with the edge flag column
    burst, area_intersected, _ = select_area_and_buffer_burst_edges(burst, aoi, buffer_m=buffer_m)

    if burst is None:
        return None
    entry["accepted"] = True

    # only the points outside the edge margin can become seeds; a burst without them can still deliver LSTM series
    # (the LSTM draws from all points of the overlap), so it is not rejected here
    n_center = int(burst["in_center"].sum())
    entry["n_center"] = n_center

    #################################################
    # 2) Look up the burst's seed and LSTM quotas per class
    #################################################

    # the rows of this burst in the quota table, one per class that occurs in it. The key matches because
    # count_points_in_aoi stored str() of the same paths (both come from preproc_csvs_for_region) and applied the same
    # MIN_AREA / MIN_PTS rule as step 1, so every accepted burst has its rows
    q = quotas.filter(pl.col("burst_csv") == str(csv_path))

    # the two quota columns as dicts, the form select_seed_nodes and select_lstm_series expect
    seeds_per_class = dict(zip(q["ts_class"].to_list(), q["seeds"].to_list()))    # {int class: int seeds}
    lstm_per_class  = dict(zip(q["ts_class"].to_list(), q["lstm"].to_list()))     # {int class: int series}

    entry["seeds intended"] = sum(seeds_per_class.values())
    entry["lstm intended"]  = sum(lstm_per_class.values())

    # nothing to draw in this burst, no GRAPH file
    if entry["seeds intended"] == 0 and entry["lstm intended"] == 0:
        return None

    #################################################
    # 3) Select the seed nodes and the LSTM series
    #################################################

    # for the GNN training: seeds class by class among the in_center points (a burst without seeds gets seed = 0
    # everywhere, select_candidate_pool then builds no pools)
    burst = select_seed_nodes(seeds_per_class, class_order, burst,
                                   burst_name=f"{p.parent.parent.name}/{p.parent.name}/{p.stem}",
                                   seed_log=log["seeds"], min_dist_seeds=min_dist_seeds)
    # for the lstm pre-training: series class by class among all points of the overlap
    burst = select_lstm_series(burst, lstm_per_class)

    #################################################
    # 4) Select the candidate pool around every seed
    #################################################

    burst = select_candidate_pool(burst, k_nearest, max_dist, mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries)

    #################################################
    # 5) Save the pool points and the LSTM series as the burst's GRAPH table
    #################################################

    # only the points in a pool (the seed included) or in the LSTM set are needed further, the edge flag not anymore.
    # s06 is not affected by the LSTM-only rows: load_pools only reads rows whose seed_pid belongs to a pool
    graph = burst.filter(pl.col("seed_pid").is_not_null() | (pl.col("lstm") == 1)).drop("in_center")
    # graph.height can't be used for the pool points anymore, since it now also includes the LSTM-only rows,
    # so the pool rows are counted with a mask
    in_pool = graph["seed_pid"].is_not_null()

    entry["seeds"] = int(graph["seed"].sum())
    entry["pool points"] = int(in_pool.sum()) - entry["seeds"]      # pool rows without the seeds themselves
    entry["lstm"] = int(graph["lstm"].sum())
    # {int class: int series}
    entry["lstm per class"] = dict(graph.filter(pl.col("lstm") == 1).group_by("ts_class").len().iter_rows())

    # small pools per class (pools with fewer than k_nearest pool points, counted by the class of their seed):
    # pool sizes per seed_pid (seed included), the class of every seed keyed like seed_pid (String, see
    # select_candidate_pool), joined; len - 1 because the seed itself is in its pool
    sizes    = graph.filter(in_pool).group_by("seed_pid").len()
    seed_cls = graph.filter(pl.col("seed") == 1).select(pl.col("pid").cast(pl.String).alias("seed_pid"), "ts_class")
    small    = sizes.join(seed_cls, on="seed_pid").filter(pl.col("len") - 1 < k_nearest)
    entry["small pools per class"] = dict(small.group_by("ts_class").len().iter_rows())
    # pool points per seed (the seed not counted), for the pool size figure of the report
    entry["pool sizes"] = (sizes["len"] - 1).to_list()

    if graph.height == 0:
        return None

    # same folder and base name as the raw burst csv, parquet so no *.csv glob of s01/s02 picks it up
    graph_path = p.with_name(p.stem.removesuffix("_PREPROCESSED") + "_GRAPH.parquet")
    graph.write_parquet(graph_path)

    return str(graph_path)


def build_train_dataset_per_region(row, quotas, class_order, k_nearest, log, min_dist_seeds, buffer_m, max_dist, gse_index,
                                   mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries):
    """
    Builds the GRAPH tables of all bursts of one region and samples the GSE embedding at their pool points. Every
    burst keeps its own file, so the pids (unique only within a burst) never have to be made unique.

    Arguments:
        row -- pandas.Series, a region row with region_path and geometry (core)
        quotas -- polars.DataFrame, the quota table of all bursts (see main, phase 2); every burst finds its own rows
        class_order -- list of int, the classes of the region's set from rarest to most common
        k_nearest, log, min_dist_seeds, buffer_m, max_dist -- see build_train_dataset_per_burst
        gse_index -- polars.DataFrame, the GSE tile index (see load_gse_index)
        mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries -- see
            find_pool_points

    Returns:
        graph_file_list -- list of str, the region's GRAPH files
    """
    # all preprocessed burst csvs of the region (ascending and descending)
    csvs_for_region = preproc_csvs_for_region(row["region_path"])

    # Per csv, the training build is done and collected in a list
    train_sets_burst = [build_train_dataset_per_burst(csv, row.geometry, quotas, class_order, k_nearest, log, min_dist_seeds,
                                      buffer_m, max_dist, mu_mu_dist, sigma_mu_dist, mu_sigma_dist,
                                      sigma_sigma_dist, min_dist_pool, tolerance, max_tries) for csv in csvs_for_region]

    # rejected bursts and bursts without any seed or LSTM quota return None, they have no GRAPH file
    graph_file_list = [g for g in train_sets_burst if g is not None]

    # the GSE is sampled on region level, so every tile touching the core is opened only once
    if graph_file_list:
        retrieve_feature_information(graph_file_list, row.geometry, gse_index, log["gse"])

    return graph_file_list


##############################################################################
#============================================================================#
# 4) Main
#============================================================================#
##############################################################################


def main(k_nearest, pool_factor, class_exponent, region_exponent, min_dist_seeds, buffer_m, max_dist,
        mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries):
    """
    Builds the training dataset for all regions of the four sets (train, dev, cal, val): per burst the seeds with their
    candidate pools (graphs, s06) and the series for the LSTM pre-training (s05), both balanced over the time series
    classes and the regions, plus the GSE embedding per pool point; saved as one GRAPH parquet per burst. The same
    procedure for every set, so early stopping, calibration and validation see the same class mix as the training.
    Everything for the markdown log is collected during the run and returned; the log is written at the end (__main__).

    Step by step, in three phases (all sets are counted before any quota, since the class shares are pooled over them):
        Phase 1, count (count_points_in_aoi): per burst and class the points of the overlap of the burst's convex hull
           with the region's core (n_core, LSTM candidates) and the ones further than buffer_m from its edge
           (n_center, seed candidates). Only bursts whose overlap has at least MIN_AREA (4 km2) and MIN_PTS (1,000)
           points count.
        Phase 2, quotas, separately for n_core (LSTM) and n_center (seeds):
           a) pooled target class shares over all sets, p_c = N_c ** n / sum N_k ** n (pooled_class_shares);
           b) per set the class quotas: the shares renormalised over the set's classes, scaled so the class that runs
              out first is taken in full (set_class_quotas);
           c) every class quota spread over the set's regions with weights (region points) ** m, a full region gives
              what it has and the rest goes to the others (split_with_overflow), then over the region's bursts by their
              share of the region's points of that class (assign_n_seed_points_to_regions);
           d) LSTM series = point quota rounded up; seeds = ceil(point quota / (pool_factor * k_nearest))
              (find_n_seed_points);
           e) per set the class order for the seeds, rarest first, and per region four lists of 12 numbers in the
              region table: n_center_class, n_core_class, seed_quota_class, lstm_quota_class (index = class - 1).
        Phase 3, build, per region (build_train_dataset_per_region) and burst (build_train_dataset_per_burst):
           a) Overlap and edge margin: the points closer than buffer_m to the overlap's edge get in_center = 0. They
              stay in the table and can be pool points, but never seeds, so every seed has points in all directions.
           b) Seeds (select_seed_nodes): class by class, rarest first, at random among the in_center points of the
              class; every seed keeps min_dist_seeds to all seeds chosen so far. Shortfalls are not redistributed,
              intended vs found per class go to the log.
           c) LSTM series (select_lstm_series): per class at random among all points of the overlap.
           d) Candidate pools (select_candidate_pool, find_pool_points): around every seed up to k_nearest free points
              within max_dist, picked sector by sector at randomly drawn target distances; no point in two pools.
           e) The pool points and the LSTM series are saved; GSE per pool point (retrieve_feature_information).

    Arguments:
        k_nearest -- int, number of pool points per seed
        pool_factor -- float >= 1, seed-eligible points per seed in units of k_nearest (see find_n_seed_points)
        class_exponent -- float in [0, 1], n: 0 = all classes the same share, 1 = natural class shares
        region_exponent -- float in [0, 1], m: 0 = all regions the same share, 1 = by region size
        min_dist_seeds -- float, minimum distance (m) between any two seeds
        buffer_m -- float, edge margin (m) inside the overlap of burst and core without seeds
        max_dist -- float, maximum distance (m) of a pool point from its seed
        mu_mu_dist, sigma_mu_dist, mu_sigma_dist, sigma_sigma_dist, min_dist_pool, tolerance, max_tries -- the
            distance distribution and stop rule of the pool points, see find_pool_points

    Returns:
        study_areas_gdf -- geopandas.GeoDataFrame, the region table with the per-class counts and quotas and
            graph_file_list (also saved to disk)
        log -- dict, the lists "bursts", "seeds" and "gse" collected for the markdown log (see training_summary_md)
        data_dir -- Path, the data folder (.../LOSTInPLACE/data), where __main__ saves s04_params.json
        quotas -- polars.DataFrame, one row per (burst, class): burst_csv, ts_class, n_center, n_core, location, set,
            q_n_core, q_n_center, lstm, seeds (for training_summary_md)
    """

    # Import the gdf again to have access to all the file paths
    study_areas_gdf = s01.study_areas_io("read", base_path = Path(__file__).parent / "../../assets/study_areas_gdf")

    # the GSE tile index is loaded once for all regions
    gse_index = load_gse_index(GSE_YEAR)
    # list column, it has to exist before the set-wise assignment in phase 3
    study_areas_gdf["graph_file_list"] = None
    # everything for the markdown log is collected here and written once at the end of the run
    log = {"bursts": [], "seeds": [], "gse": []}

    ######################################
    # Phase 1: count all sets
    ######################################

    # all four sets (0 = train, 1 = dev, 2 = cal, 3 = val) are sampled the same way
    sets = [0, 1, 2, 3]
    # one polars.DataFrame per region
    parts = []

    # per region the counts per burst and class; location and set are added, the quota functions group by them
    for row in study_areas_gdf.loc[study_areas_gdf["set"].isin(sets)].itertuples():
        df = count_points_in_aoi(preproc_csvs_for_region(row.region_path), row.geometry, buffer_m)
        parts.append(df.with_columns(pl.lit(row.location).alias("location"), pl.lit(row.set).alias("set")))
    # one row per (burst, class) of all sets: burst_csv, ts_class, n_center, n_core, location, set
    counts = pl.concat(parts)

    ######################################
    # Phase 2: compute all quotas
    ######################################

    # target class shares, one array per count column (12 floats each, adding up to 1):
    p_core   = pooled_class_shares(counts, "n_core",   class_exponent)     # for the LSTM
    p_center = pooled_class_shares(counts, "n_center", class_exponent)     # for the seeds

    # point quotas per (burst, class); each call adds one Float64 column to counts:
    counts = assign_n_seed_points_to_regions(counts, "n_core",   p_core,   region_exponent)  # + q_n_core
    counts = assign_n_seed_points_to_regions(counts, "n_center", p_center, region_exponent)  # + q_n_center

    # point quotas -> integer numbers (two Int64 columns): the LSTM takes one series per quota point, the seeds divide
    # the quota by pool_factor * k_nearest
    quotas = counts.with_columns(
    pl.col("q_n_core").ceil().cast(pl.Int64).alias("lstm"),          # LSTM series = point quota, rounded up
    pl.Series("seeds", find_n_seed_points(counts["q_n_center"].to_numpy(), k_nearest, pool_factor)))

    # class order per set, rarest first (for select_seed_nodes). "Rarest" = fewest center points in that set,
    # because the seeds compete for center points. Classes with 0 center points in the set are left out.
    class_order = {}                                         # {int set: list of int classes}
    for s in sets:
        t = (quotas.filter(pl.col("set") == s).group_by("ts_class").agg(pl.col("n_center").sum())
            .filter(pl.col("n_center") > 0).sort("n_center"))           # ascending
        class_order[s] = t["ts_class"].to_list()

    # per-region class lists for the region table (the counts and quotas stay available after the run, e.g. for a
    # later reweighting to the natural class mix): per region one list of 12 numbers per column, index = class - 1
    # like class_stats of s03
    regions = quotas.group_by("location", "ts_class").agg(pl.col("n_center", "n_core", "seeds", "lstm").sum())

    # (column in regions, new column name in the region table)
    for col, name in [("n_center", "n_center_class"), ("n_core", "n_core_class"),
                  ("seeds", "seed_quota_class"), ("lstm", "lstm_quota_class")]:

        # step 1: {location: list of 12}, start every region with 12 zeros and fill in its classes
        lookup = {}
        for loc, c, value in regions.select("location", "ts_class", col).iter_rows():
            lookup.setdefault(loc, [0] * len(CLASSES))[c - 1] = int(value)

        # step 2: every row of the region table gets the list of its location (None if not in sets 0-3)
        study_areas_gdf[name] = study_areas_gdf["location"].map(lambda l: lookup.get(l))

    ######################################
    # Phase 3: Build all sets
    ######################################

    # GRAPH files for all four sets: train and dev for the training and early stopping, cal for the calibration,
    # val for the LOS evaluation
    for i in [0, 1, 2, 3]:
        # one set at a time, every region of the set gets the set's class order
        train_mask = study_areas_gdf["set"] == i

        # building the GRAPH files of every region of the set, their paths go into the region table
        study_areas_gdf.loc[train_mask, "graph_file_list"] = study_areas_gdf.loc[train_mask].apply(build_train_dataset_per_region, axis=1, k_nearest=k_nearest,
                    quotas=quotas, class_order= class_order[i], log=log, min_dist_seeds=min_dist_seeds, buffer_m=buffer_m, max_dist=max_dist, gse_index=gse_index,
                    mu_mu_dist=mu_mu_dist, sigma_mu_dist=sigma_mu_dist, mu_sigma_dist=mu_sigma_dist, sigma_sigma_dist=sigma_sigma_dist,
                    min_dist_pool=min_dist_pool, tolerance=tolerance, max_tries=max_tries)

    s01.study_areas_io("write", study_areas_gdf, Path(__file__).parent / "../../assets/study_areas_gdf")

    # the data folder, __main__ saves the parameters of the run there (s04_params.json, read by the training report)
    data_dir = Path(study_areas_gdf["region_path"].dropna().iloc[0]).parents[1]   # .../LOSTInPLACE/data

    return study_areas_gdf, log, data_dir, quotas


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument("--k-nearest", dest="k_nearest", type=int, required=True,
                        help="number of pool points per seed")
    parser.add_argument("--pool-factor", dest="pool_factor", type=float, default=2.0,
                        help="x >= 1, seeds = ceil(seed point quota / (x * k_nearest))")
    parser.add_argument("--class-exponent", dest="class_exponent", type=float, required=True,
                        help="n in [0, 1], 0 = all classes equal, 1 = natural class shares")
    parser.add_argument("--region-exponent", dest="region_exponent", type=float, required=True,
                        help="m in [0, 1], 0 = all regions equal, 1 = by region size")
    parser.add_argument("--min-dist-seeds", dest="min_dist_seeds", type=float, default=50.0,
                        help="minimum distance (m) between any two seeds")
    parser.add_argument("--buffer-m", dest="buffer_m", type=float, default=2000.0,
                        help="edge margin (m) inside the overlap of burst and core: no seeds there, but its points can be pool points")
    parser.add_argument("--max-dist", dest="max_dist", type=float, default=2000.0,
                        help="maximum distance (m) around a seed point from which pool candidates may come")

    # Variables governing the distance distribution in find_pool_points
    parser.add_argument("--mu-mu-dist", dest="mu_mu_dist", type=float, required=True,
                        help="mean of the distance distribution from which the means are drawn in find_pool_points")
    parser.add_argument("--sigma-mu-dist", dest="sigma_mu_dist", type=float, required=True,
                        help="sigma of the distance distribution from which the means are drawn in find_pool_points")
    parser.add_argument("--mu-sigma-dist", dest="mu_sigma_dist", type=float, required=True,
                        help="mu of the distance distribution from which the sigmas are drawn in find_pool_points")
    parser.add_argument("--sigma-sigma-dist", dest="sigma_sigma_dist", type=float, required=True,
                        help="sigma of the distance distribution from which the sigmas are drawn in find_pool_points")
    parser.add_argument("--min-dist-pool", dest="min_dist_pool", type=float, required=True,
                        help="minimum distance (m) between the seed (centre node) and any of its pool points")
    parser.add_argument("--tolerance", dest="tolerance", type=float, required=True,
                        help="a pool point is only taken if its distance to the seed is within this many metres of the drawn target distance")
    parser.add_argument("--max-tries", dest="max_tries", type=int, required=True,
                        help="draws per sector and round in find_pool_points before the next sector is visited; a pool is closed after a whole round without a pick")

    args = parser.parse_args()

    # Make sure the arguments have the right value range
    if args.pool_factor < 1:
        parser.error("--pool-factor must be >= 1")
    if not 0 <= args.class_exponent <= 1:
        parser.error("--class-exponent must be in [0, 1]")
    if not 0 <= args.region_exponent <= 1:
        parser.error("--region-exponent must be in [0, 1]")

    start = datetime.now()
    study_areas_gdf, log, data_dir, quotas = main(args.k_nearest, args.pool_factor, args.class_exponent,
                                        args.region_exponent, args.min_dist_seeds, args.buffer_m, args.max_dist,
                                        args.mu_mu_dist, args.sigma_mu_dist, args.mu_sigma_dist, args.sigma_sigma_dist,
                                        args.min_dist_pool, args.tolerance, args.max_tries)

    with open(data_dir / "s04_params.json", "w") as f:
            json.dump({**vars(args), "created": start.isoformat()}, f, indent=2)

    # the markdown log of the run, written only if the run got this far
    body, figures = training_summary_md(study_areas_gdf, quotas, log, vars(args))
    s01.write_md_log("s04_build_training_dataset", start, vars(args), body=body, figures=figures)
