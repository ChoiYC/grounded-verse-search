#!/usr/bin/env sh
# Download the two public datasets into data/raw/ (about 4.5 MB).
set -e
cd "$(dirname "$0")/../data"
mkdir -p raw/zenodo raw/web
for f in CITATION.cff CODEBOOK.md METHODS.md README.md devotionals.csv devotionals.json topic_verses.csv topic_verses.json topics.csv topics.json verse_meanings.csv verse_meanings.json; do
  curl -sfL -o "raw/zenodo/$f" "https://zenodo.org/records/25138091/files/$f?download=1"
done
curl -sfL -o raw/web/engwebp_vpl.zip https://ebible.org/Scriptures/engwebp_vpl.zip
(cd raw/web && unzip -o -q engwebp_vpl.zip engwebp_vpl.txt)
echo "done"
