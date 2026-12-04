#!/usr/bin/env bash
# Downloads MovieLens (ml-latest-small) and three IMDb datasets into data/raw.
# Files that already exist are not downloaded again.
# On Windows, run it with Git Bash: bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/imdb
if [ ! -d data/raw/ml-latest-small ]; then
  curl -fL -o data/raw/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
  unzip -o -q data/raw/ml-latest-small.zip -d data/raw
fi
for f in title.basics.tsv.gz title.ratings.tsv.gz title.episode.tsv.gz; do
  [ -f "data/raw/imdb/$f" ] || curl -fL -o "data/raw/imdb/$f" "https://datasets.imdbws.com/$f"
done
