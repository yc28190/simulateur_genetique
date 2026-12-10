#!/usr/bin/env bash
# Lance une planète par tranches de calcul, avec sauvegarde de l'état entre deux tranches : si la machine
# redémarre, relancer la même commande reprend à la dernière tranche terminée au lieu de tout recommencer.
#
#   outils/lancer_par_tranches.sh DOSSIER MINUTES [options de python -m simulateur…]
#
# Exemple : outils/lancer_par_tranches.sh sorties/terre_100 20 --seed 100 --preset rapide --max-time 4600
# Les options ne servent qu'au premier lancement ; ensuite la simulation reprend depuis DOSSIER/etat.pkl.
# Journal : DOSSIER.log ; fin : la ligne « [tranches] terminée » y est écrite.
set -uo pipefail
out="$1"; minutes="$2"; shift 2
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$out"
log="$out.log"
if [ -f "$out/etat.pkl" ]; then
    echo "[tranches] reprise depuis $out/etat.pkl" >> "$log"
elif [ -f "$out/resume.json" ] && ! grep -q "suspendue" "$out/resume.json"; then
    echo "[tranches] $out est déjà terminée" >> "$log"
    exit 0
else
    echo "[tranches] premier lancement" >> "$log"
    python -m simulateur --out "$out" --duree-max "$minutes" "$@" >> "$log" 2>&1 \
        || { echo "[tranches] échec du premier lancement" >> "$log"; exit 1; }
fi
while [ -f "$out/etat.pkl" ]; do
    python -m simulateur --continuer "$out" --duree-max "$minutes" --no-animation >> "$log" 2>&1 \
        || { echo "[tranches] échec de la reprise" >> "$log"; exit 1; }
done
echo "[tranches] terminée" >> "$log"
