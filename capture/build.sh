#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O2 camera.cpp $(pkg-config --cflags --libs aravis-0.8 opencv4) -o camera
