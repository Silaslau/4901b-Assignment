#!/bin/bash

# Unified download script for COMP4901B Homework1
# Downloads both Common Crawl data and BabyLM datasets

echo "Starting data downloads..."

# Common Crawl data download (for data preprocessing task)
echo "Downloading Common Crawl data to data_preprocess directory..."
cd data_preprocess
ROOT=https://data.commoncrawl.org/crawl-data/CC-MAIN-2018-17/segments/1524125937193.1/

# Helper: prefer wget -nc; fallback to curl -L
download() {
  local out="$1"
  local url="$2"
  if command -v wget >/dev/null 2>&1; then
    echo "wget -nc $url -> $out"
    wget -nc -O "$out" "$url"
  else
    echo "curl -L $url -> $out"
    curl -L -o "$out" "$url"
  fi
}

download data.warc.gz ${ROOT}warc/CC-MAIN-20180420081400-20180420101400-00000.warc.gz
[ -f data.warc.gz ] && gunzip -f data.warc.gz

download data.wet.gz ${ROOT}wet/CC-MAIN-20180420081400-20180420101400-00000.warc.wet.gz
[ -f data.wet.gz ] && gunzip -f data.wet.gz

download data.wat.gz ${ROOT}wat/CC-MAIN-20180420081400-20180420101400-00000.warc.wat.gz
[ -f data.wat.gz ] && gunzip -f data.wat.gz

echo "Common Crawl data download completed."
cd ..

# BabyLM dataset download (for LLaMA training task)
echo "Downloading BabyLM datasets to llama_training directory..."
cd llama_training

wget -O babylm_train.zip https://osf.io/download/ywea7/
unzip babylm_train.zip
wget -O babylm_test.zip https://osf.io/download/ftwu3/
unzip babylm_test.zip
wget -O babylm_dev.zip https://osf.io/download/uyd7v/
unzip babylm_dev.zip

echo "BabyLM dataset download completed."
cd ..

echo "All downloads finished successfully!"