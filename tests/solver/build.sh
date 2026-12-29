#!/bin/sh
# Compila os binários de teste de V1 e V2 em $1 (diretório de saída).
set -e
out="$1"; root="$(cd "$(dirname "$0")/../.." && pwd)"
g++ -O2 -std=c++17 -I "$root/core" -DSOLVER_FILE='"sisr.cpp"'   "$root/tests/solver/dist_hash.cpp" -o "$out/hash_v1"
g++ -O2 -std=c++17 -I "$root/core" -DSOLVER_FILE='"sisr_v2.cpp"' "$root/tests/solver/dist_hash.cpp" -o "$out/hash_v2"
g++ -O2 -std=c++17 "$root/core/sisr.cpp"    -o "$out/sisr_v1"
g++ -O2 -std=c++17 "$root/core/sisr_v2.cpp" -o "$out/sisr_v2"
g++ -O2 -std=c++17 "$root/core/dec_v2.cpp"  -o "$out/dec_v2"
