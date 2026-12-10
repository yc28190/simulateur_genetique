# Exemples pour la visionneuse

`terre_37/` : l'analogue de la Terre de la graine 37 (Stamde, préréglage `rapide`, 4,6 Ga ; voir
`docs/reprise.md`, point 12). Il contient les images de la simulation (`film.npz`) et sa configuration
(`resume.json`), de quoi la regarder sans la relancer :

```bash
python -m simulateur.visionneuse docs/exemples/terre_37
```

La naissance se recalcule finement en une dizaine de secondes. La vie géologique, faute de points de
reprise, se recalcule en refaisant l'histoire depuis le début : rapide avant l'apparition de la vie
(121 Ma), long ensuite. Pour une planète prête aux calculs fins, relancer la simulation avec
`--points-reprise 100`, par exemple :

```bash
python -m simulateur --seed 37 --preset rapide --star-mass 1.0 --orbit 1.0 --final-orbit 1.0 --eccentricity 0.017 \
    --obliquity 23.4 --moon 0.0123 --day 5 --max-time 4600 --points-reprise 100 --out sorties/terre_37
```

Les passages recalculés s'écrivent dans `zooms/` à côté des données (ignoré par git).
