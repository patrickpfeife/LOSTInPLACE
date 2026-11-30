#!/bin/bash
#SBATCH --job-name=classify_time_series
#SBATCH --output=../logs/classify_time_series_%j.out
#SBATCH --error=../logs/classify_time_series_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --partition=hpda2_compute
#SBATCH --account=hpda-c
#SBATCH --qos=normal

set -euo pipefail

cd ../python

module load uv

ARGS=(
    # trend: |velocity| (mm/yr) of the line + annual sine fit
    --small-trend=2.0            # |velocity| below this = no trend
    --large-trend=10.0           # |velocity| from this on = large trend

    # seasonal: the annual sine is large enough and explains enough of the detrended variation
    --season-amp-min=2.0         # mm, seasonal amplitude from this on = seasonal
    --season-share-min=0.3       # share of the detrended variation the annual sine explains from this on = seasonal

    # linear: small rmse and high R² of the linear fit
    --lin-rmse-max=3.0           # mm, rmse of the linear fit up to this = linear
    --lin-r2-min=0.8             # R² of the linear fit from this on = linear (not used for linear_no_trend)
    --stable-amp-max=2.0         # mm, seasonal amplitude up to this = no oscillation (only for linear_no_trend)

    # noisy: weak signal compared with the noise
    --noise-snr=1.0              # signal / noise below this = noisy

    # persistent step at the event date of a burst
    --window=5                   # observations averaged before / after a step position
    --step-z=10.0                # strong step (level difference / typical one), only used to find the event date
    --step-event-share=0.2       # share of the strong-step series on one date from this on = event date; 0 = off
    --event-step-z=3.5           # level difference at the event date / typical one from this on = step
    --min-step-mm=10.0           # mm, smallest step at the event date that counts
    --persist-ratio=0.5          # the level 5-15 values after the step keeps at least this share of the step

    # winter gap
    --gap-days=30                # this many days or more without data between November and April = winter gap
)

uv run s03_classify_time_series.py "${ARGS[@]}"
