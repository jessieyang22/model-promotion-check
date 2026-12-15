#!/bin/sh
# Download the public 20 Newsgroups "bydate" archive (the file scikit-learn uses).
set -e
cd "$(dirname "$0")/../"
mkdir -p data_cache
cd data_cache
[ -f 20news-bydate.tar.gz ] || curl -sSL -o 20news-bydate.tar.gz https://ndownloader.figshare.com/files/5975967
echo "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610  20news-bydate.tar.gz" | shasum -a 256 -c -
tar xzf 20news-bydate.tar.gz
