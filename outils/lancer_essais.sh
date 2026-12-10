#!/bin/bash
# Lance des essais de cols en parallèle, un par cœur.
#   outils/lancer_essais.sh MODE PAS DOSSIER GRAINE [GRAINE...]
#   ex. : outils/lancer_essais.sh B 500 sorties/essais 2 3 4 5 6 7
# Variables : PARALLELE (défaut : nombre de cœurs), ETAT=1 pour sauvegarder états et génomes (outils.lignee).
set -e
mode=$1; pas=$2; sortie=$3; shift 3
cd "$(dirname "$0")/.."
mkdir -p "$sortie"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
par=${PARALLELE:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)}
etat=""; [ "${ETAT:-0}" = "1" ] && etat="--etat"
printf '%s\n' "$@" | xargs -P "$par" -I{} sh -c \
  "python3 -m outils.essai_cols --graine {} --mode $mode --pas $pas --sortie '$sortie' $etat > '$sortie/journal_$mode{}.txt' 2>&1"
