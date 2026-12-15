#!/bin/sh
cd "$(dirname "$0")" && g++ -O2 -std=c++17 -Wall -o clustersim clustersim.cpp
