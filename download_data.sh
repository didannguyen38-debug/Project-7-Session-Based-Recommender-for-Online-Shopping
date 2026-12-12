#!/usr/bin/env bash
# Downloads the pre-processed YOOCHOOSE (SR-GNN format) pickles into data/
set -e
mkdir -p data
curl -L -o data/train.pkl https://raw.githubusercontent.com/RecoHut-Datasets/yoochoose/main/train.txt
curl -L -o data/test.pkl  https://raw.githubusercontent.com/RecoHut-Datasets/yoochoose/main/test.txt
