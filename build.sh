#!/bin/sh
# Builds the C++ matcher as a Python extension in rdv/ (needs g++ and `pip install pybind11`).
set -e
g++ -O3 -march=native -shared -std=c++17 -fPIC -pthread $(python3 -m pybind11 --includes) \
    cpp/hamming.cpp -o rdv/rdv_hamming$(python3-config --extension-suffix)
echo built
