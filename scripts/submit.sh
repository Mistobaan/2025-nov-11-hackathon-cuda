#!/bin/bash

./popcorn-cli/target/release/popcorn-cli submit \
    --gpu NVIDIA \
    --leaderboard nvfp4_gemv \
    --mode leaderboard \
    ./kernels/nvfp4_gemv/reference_impl.py 
