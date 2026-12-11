#!/bin/bash
#SBATCH --job-name=build_train
#SBATCH --output=../logs/analysis_%j.out
#SBATCH --error=../logs/analysis_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --partition=hpda2_compute
#SBATCH --account=hpda-c
#SBATCH --qos=normal

set -euo pipefail

cd ../python

module load uv

ARGS=(
    --k-nearest=25        # maximum number of pool points per seed
    --pool-factor=2       # seeds = ceil(seed point quota / (pool-factor * k-nearest)), >= 1; ~2 still to be tested
    --class-exponent=0.5  # n in [0, 1]: target class shares ~ (class points) ** n, pooled over all sets (0 = equal)
    --region-exponent=0.5 # m in [0, 1]: a class quota is spread over the regions ~ (region points) ** m (0 = equal)
    --min-dist-seeds=200  # minimum distance (m) between any two seeds
    --buffer-m=1000       # edge margin (m) inside the overlap of burst and core: no seeds there, but pool points
    --max-dist=1000       # maximum distance (m) of a pool point from its seed
    --min-dist-pool=50    # minimum distance (m) between the seed (centre node) and any of its pool points
    # distance distribution of the pool points (find_pool_points): per draw a mean is drawn from
    # N(mu-mu-dist, sigma-mu-dist) and a spread from N(mu-sigma-dist, sigma-sigma-dist), then the target distance
    # from N(mean, spread); values as in the prototype (test/distance_pools_prototype.py)
    --mu-mu-dist=200      # mean (m) of the distribution the target means are drawn from
    --sigma-mu-dist=100    # std (m) of the distribution the target means are drawn from
    --mu-sigma-dist=100   # mean (m) of the distribution the target spreads are drawn from
    --sigma-sigma-dist=75 # std (m) of the distribution the target spreads are drawn from
    --tolerance=25        # a point is only taken if its distance to the seed is within this many metres of the target
    --max-tries=8         # draws per sector and round before the next sector; a whole round without a pick closes the pool
)

uv run s04_build_training_dataset.py "${ARGS[@]}"
