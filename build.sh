#!/usr/bin/env bash
# Gera ./solver, o algoritmo sequencial no formato da CVRPLib: ./solver instancia.vrp segundos semente
# x86-64-v3 (AVX2) em vez de native: o binário pode ser compilado em uma máquina e rodar em outra.
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-g++}" -O3 -march="${MARCH:-x86-64-v3}" -std=c++17 workspace/exp/champion_seq.cpp -o "${OUT:-solver}"
