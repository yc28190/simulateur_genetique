# Modèles physiques, chimiques et biologiques

Ce document décrit ce que calcule chaque module, avec les équations utilisées, les ordres de grandeur de
calibration et les principales simplifications. Les références citées sont celles dont les relations ont été
reprises, souvent sous une forme simplifiée.

## 1. Vue d'ensemble

La simulation couple deux phases.

1. **Naissance** (`star.py`, `accretion.py`, `formation.py`, `birth.py`) : l'étoile est tirée au sort (ou
   imposée) et se contracte avant de s'allumer, pendant que quelques dizaines d'embryons planétaires
   entrent en collision jusqu'à former une planète. Chaque impact géant refond le manteau ; l'océan de magma
   refroidit sous une atmosphère de vapeur, puis la vapeur se condense en océan, pas à pas.
2. **Vie de la planète** (`simulation.py`) : une boucle à pas de temps adaptatif couple, à chaque pas,
   l'étoile, l'orbite et la Lune, puis l'intérieur, la tectonique, les impacts, le niveau marin, le
   volcanisme, le climat, les courants, l'atmosphère, la chimie prébiotique et la biosphère.

| période | pas de temps |
|---|---|
| naissance : impacts géants, océan de magma, pluie (section 4) | de 10 ans à 0,5 Ma, selon la vitesse des changements |
| 300 premiers millions d'années | 1 Ma (2 Ma en préréglage `rapide`) |
| ensuite | 5 Ma (10 Ma en `rapide`) |
| épisode rapide après une perturbation (section 15) | de quelques jours à 10 ans, choisi automatiquement |
| phases rapides de l'étoile (géante) | réduit selon la vitesse de variation de la luminosité, jusqu'à 0,25 Ma |
| planète morte et figée | jusqu'à 25 à 50 Ma |

La simulation n'a **qu'une horloge**, dont le pas s'adapte à la situation (section 15). Elle s'arrête quand la
planète est détruite (avalée par l'étoile, pulvérisée ou soufflée par une supernova), 300 Ma après la formation
de la naine blanche, ou à la durée maximale demandée. Elle peut aussi être suspendue (Ctrl+C, `--duree-max`,
`--pas-max`), puis reprise exactement là où elle s'était arrêtée (`--continuer`).

**Recalcul fin d'un passage** (`affinage.py`, pour la visionneuse `visionneuse.py`). On peut refaire un
passage avec un pas plus court :
* **Naissance.** Le modèle n'a pas de hasard. On le refait en entier avec des pas `step_scale` = 0,2 fois plus
  courts (au plus 1 K de variation de température par pas au lieu de 5). Dans la fenêtre demandée, le pas est
  aussi plafonné à l'écart voulu entre deux images. Le résultat converge : avec des pas 1, 1/5 et 1/25 fois
  la normale, la croûte se forme à 9,5335, 9,5311 et 9,5327 Ma (graine d'essai), soit 0,05 % du temps
  d'océan de magma.
* **Vie de la planète.** On repart d'un point de reprise et l'on refait l'histoire avec les pas d'origine
  jusqu'au dernier pas avant la fenêtre. La simulation est déterministe, et une suspension ne change pas
  l'état : on retrouve donc exactement l'histoire enregistrée. Un pas intermédiaire mène au début de la
  fenêtre. On avance ensuite au pas fin. Sous 1 000 ans, le climat calculé à l'équilibre annuel n'a plus de
  sens : la planète est alors suivie au ralenti par le moteur des épisodes (section 15), jusqu'à un jour par
  image.
* **Processus dépendants du pas.** Tous les processus aléatoires sont des taux multipliés par le pas :
  impacts, éruptions, provinces magmatiques, points chauds, mutations. La chimie prébiotique faisait
  exception : chaque pas comptait pour au moins 1 Ma de chimie. Avec des pas de 2 000 ans, la vie apparaissait
  ainsi à 60 Ma au lieu de 121 Ma. Elle avance désormais par tranches de 1 Ma pour les pas plus courts que 1 Ma
  (section 12). Les résultats aux pas habituels (1 à 10 Ma) ne changent pas.

**Simulation en direct** (`direct.py`, appli web `appli.py`). La simulation tourne au rythme où on la
regarde. Avec une vitesse de lecture v (années par seconde d'écran) et un coût de calcul c (secondes par
pas), le pas de temps vaut

```
Δt = clip(v · max(1/12 s, 1,25 c), Δt_min, Δt_naturel)
```

* **Calcul en avance.** Le pas suivant se calcule pendant qu'on regarde le pas courant. Le moteur repart dès
  que la lecture est à moins de 0,5 s de la dernière image envoyée, **ou** dès qu'elle est entrée dans le
  dernier pas envoyé, quelle que soit sa durée à l'écran. Un pas dure à l'écran 1,25 fois son temps de calcul :
  le suivant est donc prêt avant la fin du courant. Avant ce changement, le moteur attendait que la lecture
  soit à 0,5 s de la fin du pas affiché. Avec la vie, un pas géologique coûte 4 à 8 s en grille 32 × 64 : la
  lecture s'arrêtait alors plusieurs secondes à chaque pas. Essai (analogue terrestre avec la vie, 1 000 ans/s,
  120 s) : seules les 15 premières secondes attendent le premier pas, puis il n'y a plus d'attente.
* **Coût par mode.** c est mesuré à part pour les pas géologiques et pour les pas du suivi au ralenti, de la fin
  d'une attente au début de la suivante (pas, image, chronique). Un pas plus long que la moyenne est pris
  aussitôt en compte, un plus court peu à peu.

* Δt_naturel est le pas du modèle (`dt_early_myr`, `dt_myr`, 0,5 Ma pendant la naissance).
* Δt_min vaut 1 000 ans pour un pas géologique. Un pas voulu plus court fait passer la simulation en **suivi
  au ralenti** (section 15) : le moteur des épisodes suit la planète, avec ou sans vie, au pas voulu, d'un jour
  à 1 000 ans. Le suivi cesse quand le pas voulu dépasse 2 000 ans (hystérésis).
* Le suivi au ralenti n'est choisi que s'il tient au moins la moitié de la vitesse de lecture. Son débit vaut au
  mieux pas maximal / coût d'un pas : le pas maximal est de 10 ans avec la vie (régime des populations) et de
  1 000 ans sans vie. Avec la vie, un pas suivi coûte ~0,44 s (grille 32 × 64), soit au mieux ~23 ans/s : au-delà
  de ~46 ans/s, des pas géologiques plus longs tiennent la vitesse demandée. Sans vie, un pas suivi coûte ~10 ms
  et le suivi tient jusqu'au seuil de 1 000 ans par pas.
* Quand le calcul est en retard sur l'instant regardé, le pas voulu vaut au moins ce retard : le calcul rejoint
  la lecture d'un seul pas.
* La naissance (`birth_steps`, un générateur) applique ce pas comme plafond de son pas adaptatif.

Le calcul ne prend que 0,5 s de lecture d'avance sur les images déjà envoyées. Après un ralentissement de plus
de moitié, cette avance, calculée au pas grossier, peut durer des heures à la nouvelle vitesse : 0,5 s à
10 Ma/s, ce sont 5 Ma, soit 2,5 millions de secondes à 2 ans/s. Si elle durerait plus d'une seconde à
regarder, on la jette et l'on recalcule :
* **pendant la naissance**, rapide et sans hasard, on la refait jusqu'à l'instant regardé, puis on continue au
  pas fin ;
* **pendant la vie de la planète**, on repart d'un cliché de l'état complet gardé en mémoire
  (`Simulation.snapshot`). Un cliché est pris au plus toutes les 0,5 s de calcul : 3 Mo et 5 ms en grille
  48 × 96 sans vie. On garde le dernier cliché d'avant l'instant regardé et tous ceux d'après. On rejoint
  ensuite l'instant regardé d'un pas, puis la suite est calculée au pas fin. C'est une nouvelle réalisation
  entre le cliché et l'instant regardé : les événements tirés au hasard peuvent y changer.

**Reproductibilité.** Toute la stochasticité découle de la graine. Chaque sous-système possède son propre flux
aléatoire (`RandomStreams`), si bien que modifier un module ne change pas les tirages des autres.

**Grille.** La surface est une grille régulière latitude × longitude (32 × 64 à 64 × 128). Les opérateurs
tiennent compte de la sphère : aires des cellules en cos φ, laplacien sphérique, périodicité en longitude et
composantes connexes (continents, bassins).

## 2. Étoile (`star.py`)

Le modèle est semi-analytique et calibré sur le Soleil.

* **Séquence principale.** La durée est t_MS ≈ 10,9 Ga · M⁻²·⁵. La luminosité croît selon la loi de Gough
  (1981) : L(τ) = L_ref / (1 + 0,4 (1 − τ/0,457)), avec τ = t/t_MS. Le Soleil jeune est ainsi environ 30 %
  plus pâle (« paradoxe du Soleil jeune et faible »).
* **Après la séquence principale**, les durées de phase sont des fractions de t_MS :
  * sous-géante ;
  * branche des géantes rouges : L grimpe jusqu'à environ 2500 L☉ et R ∝ L^0,72, jusqu'à environ 200 R☉ ;
  * flash de l'hélium puis branche horizontale ;
  * branche asymptotique ;
  * naine blanche, de masse finale M_NB ≈ 0,109 M + 0,394, qui se refroidit selon la loi de Mestel ;
  * au-dessus de 8 M☉, supergéante puis supernova.
* **Perte de masse.** L'orbite s'élargit (a ∝ 1/M★, invariant adiabatique), ce qui peut sauver la planète.
* **Rayonnement XUV.** Il est saturé à 10⁻³ L pendant environ 100 Ma, puis décroît en t^−1,23. Il pilote
  l'échappement atmosphérique.
* **Avant la séquence principale (étoile T Tauri).** Le temps 0 est la naissance de l'étoile, sur la ligne de
  naissance (rayon ~5 R☉ × M^½). L'étoile se contracte et rayonne l'énergie gravitationnelle libérée
  (Kelvin-Helmholtz) ; la planète se forme pendant cette contraction.
  * Piste de Hayashi (étoile entièrement convective) : température de surface presque fixe,
    T_H ≈ 4300 K × M^0,22, et L = 4π R² σ T_H⁴. Le viriel d'un polytrope n = 1,5 donne E = −(3/7) G M²/R,
    donc dR/dt = −(7/3) L R²/(G M²) : R ∝ t^(−1/3) aux temps longs (Hayashi 1961).
  * Piste de Henyey (cœur radiatif) : quand la luminosité radiative L_ZAMS (R/R_ZAMS)^(−1/2) (opacité de
    Kramers) dépasse celle de la piste de Hayashi, l'étoile se contracte à luminosité presque constante ;
    polytrope n = 3, E = −(3/4) G M²/R.
  * La combustion du carbone 12 hors équilibre, qui ralentit la fin de la contraction, n'est pas calculée :
    un facteur 2,4 sur le budget d'énergie de la piste de Henyey la représente, réglé pour que le Soleil
    atteigne la séquence principale vers 40 Ma (modèles détaillés : 30 à 50 Ma, Iben 1965 ; Baraffe et al.
    2015). C'est le seul réglage ; les grilles publiées n'ont pas pu être téléchargées pour une comparaison
    point par point.
  * Résultat pour 1 M☉ : 1,7 L☉ et 4300 K à 1 Ma, 0,6 L☉ vers 5 à 10 Ma, puis 0,71 L☉ et 5600 K à la
    séquence principale. Une étoile de 0,5 M☉ met ~50 Ma à s'allumer, une de 2 M☉ ~10 Ma. L'activité
    magnétique, et donc le flux XUV (10⁻³ L), est saturée pendant toute cette phase (Pizzolato et al. 2003).

## 3. Accrétion (`accretion.py`)

* **Système N-corps.** L'intégrateur est un saute-mouton symplectique (kick-drift-kick), en unités UA / an / M☉.
* **Conditions initiales.**
  * 20 à 40 embryons de la taille de Mars (stade « oligarchique »), répartis autour de l'orbite visée.
  * Quelques embryons riches en eau, venus de l'au-delà de la ligne des glaces, sont placés sur des orbites
    excentriques.
* **Collisions.** Ce sont des fusions parfaites qui conservent la masse et la quantité de mouvement. On
  enregistre l'énergie de chaque impact géant, qui peut aussi former une lune.
* **Accélération.** Les rayons sont grossis d'un facteur f (≈ 130), technique du *radius enhancement*. Le temps
  physique équivalent vaut t_phys ≈ 4,5 · f² · t_sim, de sorte que la phase des impacts géants dure environ
  10⁸ ans.
* **Résultat.** On retient un gros corps proche de l'orbite visée, celui qui maximise
  masse × exp(−(ln(a/a_visée)/0,35)²). Sa composition (fraction de fer,
  d'eau) est la moyenne pondérée des embryons absorbés. Le dernier impact géant fixe sa rotation, son
  obliquité et sa lune éventuelle.
* **Conditions imposées par l'utilisateur.** Les options `--water`, `--obliquity`, `--moon` (masse relative de
  la lune), `--day` (durée du jour juste après le dernier impact géant), `--final-orbit` (demi-grand axe final)
  et `--eccentricity` remplacent la valeur correspondante issue de l'accrétion. Le remplacement a lieu après
  les tirages aléatoires (sauf pour l'obliquité, qui n'est alors pas tirée) : une même graine garde ses
  collisions, sa masse et sa composition. Ce sont des conditions initiales, pas des contraintes : la durée du
  jour, l'excentricité et l'orbite évoluent ensuite selon les marées et l'étoile (sections 5 et 2). Elles
  servent à poser une expérience, par exemple un analogue de la Terre (1 M☉, 1 UA, e = 0,017, 23,4°, une lune
  de 1,23 % de la masse, un jour initial de 5 h).

## 4. Formation et naissance de la planète (`formation.py`, `birth.py`)

* **Rayon.** On utilise la relation masse-rayon de Zeng et al. (2016) : R/R⊕ = (1,07 − 0,21 CMF)(M/M⊕)^(1/3,7).
* **Noyau.** La différenciation libère de l'énergie gravitationnelle, qui fixe la température initiale du
  noyau.
* **Volatils.** L'eau, le carbone et l'azote viennent des embryons accrétés. L'état redox du manteau (ΔIW) est
  tiré au hasard, puis évolue avec l'oxydation.

### La naissance, pas à pas (`birth.py`)

Entre la dispersion du disque de gaz (3 Ma) et le début de la boucle principale, un modèle global (0D) suit la
jeune planète par pas de 10 ans à quelques milliers d'années. Rien n'est imposé, ni la durée de l'océan de
magma, ni le partage de l'eau : ils découlent du bilan.

* **Embryon, avant son premier impact géant.** Son manteau est solide et chaud (1500 K). Il garde ses volatils
  dans ses roches : l'eau comme le carbone, qui ne dégazent qu'à la première fusion globale. Sa surface est donc
  nue, à l'équilibre radiatif avec la jeune étoile : σ T_s⁴ = S (1 − 0,3)/4. Le flux de chaleur interne,
  conduit à travers la croûte, vaut moins de 1 W/m² et reste négligeable devant ~150 à 200 W/m² absorbés.
  Exemple à 1 UA : environ −28 °C à 3 Ma, puis −51 °C à 6 Ma, car l'étoile pâlit en se contractant (0,85 puis
  0,58 L☉). Le modèle ne l'intègre pas pas à pas, puisque rien n'y change entre deux impacts ; sa
  température est remise à l'équilibre à chaque relevé. Il en va de même entre deux impacts pour une planète
  à croûte sans eau en surface : sa croûte (~3 × 10⁶ J/(m² K)) atteint l'équilibre radiatif sous son
  atmosphère en quelques années. Auparavant, la surface de l'embryon était fixée à 300 K (27 °C) ; elle n'était
  pas calculée.
* **Impacts géants datés.** Chaque collision du calcul N-corps arrive à sa date physique,
  t = 3 Ma + C f² t_sim. Elle apporte sa masse et son eau ; 30 % de son énergie cinétique chauffe le manteau.
  Une collision qui fond au moins 10 % du manteau rend la surface entière à l'état de magma et vaporise
  l'océan ; une plus petite ne fond qu'une région, et sa chaleur reste sous la croûte.
* **Océan de magma** (Abe et Matsui 1988 ; Elkins-Tanton 2008 ; Lebrun et al. 2013 ; Hamano et al. 2013).
  * Enthalpie du manteau : h(T) = c_p T + L_f φ(T), avec c_p = 1200 J/(kg K), L_f = 4 × 10⁵ J/kg, et une part
    fondue φ qui va de 0 à 1850 K (manteau cristallisé jusqu'à la surface) à 1 à 3200 K (manteau entièrement
    fondu), en température potentielle.
  * Eau dissoute selon la solubilité X = 6,8 × 10⁻⁸ p^0,7 (fraction massique, p en Pa ; Lebrun et al. 2013,
    d'après Caroll et Holloway 1994). Le reste forme l'atmosphère, de pression p = W g / A. Le magma qui
    cristallise garde 2 % de son eau (partage solide-liquide et liquide piégé, Hirschmann 2006) ; le reste
    dégaze. Le manteau solide garde ainsi de 1 à 30 % de l'eau, selon la planète.
  * CO₂ : presque insoluble, il passe dans l'atmosphère dès la première fusion globale (~100 bar pour une
    planète comme la Terre) et l'épaissit pendant que l'eau est encore dissoute dans le magma.
  * Rayonnement vers l'espace : atmosphère grise, OLR = σ T_s⁴ / (1 + ¾ τ), avec
    τ = (κ_H2O p_H2O + κ_CO2 p_CO2) / g, κ_H2O = 0,01 m²/kg et κ_CO2 = 0,001 m²/kg (Abe et Matsui 1985 ;
    Elkins-Tanton 2008). Une atmosphère riche en vapeur ne descend pas sous la limite de Simpson-Nakajima,
    ~282 W/m² × (g/9,81)^0,2 (Goldblatt et al. 2013).
  * L'étoile (avec sa phase T Tauri) chauffe la planète de S (1 − 0,3)/4. Si ce flux dépasse la limite de
    ~282 W/m², la vapeur ne peut pas se condenser : l'océan de magma persiste tant que l'eau s'échappe
    (type II de Hamano). Sinon, il se fige en 0,2 à 5 Ma (type I), comme dans les modèles publiés (~1 Ma
    pour la Terre, Lebrun et al. 2013).
  * Échappement de l'hydrogène à la limite d'énergie, ṁ = 9 ε π F_XUV R³ / (G M) avec ε = 0,15, tant que la
    vapeur n'est pas condensée.
* **Croûte, pluie, océan.** Quand le manteau est cristallisé jusqu'à la surface, une croûte se forme ; la
  surface et l'atmosphère de vapeur se refroidissent en rayonnant à la limite de Simpson-Nakajima. Sous la
  température de saturation (point critique : 647 K, 221 bar), la vapeur se condense : la chaleur latente
  (2,5 MJ/kg) fixe la température, et un océan chaud (120 à 370 °C) se forme en quelques milliers d'années.
  La boucle principale reprend alors la main, avec le manteau à sa température de fin d'océan de magma
  (~1850 K), au lieu de la température d'un manteau encore fondu (2300 à 4000 K) utilisée auparavant.
* **Conséquences.** Le flux de chaleur du jeune manteau est de l'ordre de 200 W/m² au début de la boucle
  principale (contre 15 000 W/m² auparavant, quand l'océan de magma se prolongeait sans le dire dans le
  modèle d'intérieur). La croûte continentale se forme donc plus lentement, et les premiers continents
  émergent plus tard. Cela s'accorde avec un manteau hadéen à ~1800 à 1900 K (Herzberg et al. 2010).
* **Limites.** Le modèle est global : la surface est uniforme et l'océan initial est un océan global (la
  géographie naît avec la tectonique, au début de la boucle principale). La chaleur radioactive, la chaleur
  de marée et les petits impacts sont négligés pendant cette phase. Le partage de l'eau dépend de la loi de
  solubilité et de la rétention de 2 %, deux grandeurs incertaines d'un facteur ~2.

## 5. Intérieur (`interior.py`)

Le modèle est une convection paramétrée à une couche (Stevenson et al. 1983 ; Schubert, Turcotte et Olson).

```
M_m c_m dT_m/dt = H(t) M_m + P_marée + A_c q_c − A_s q_s
M_c c_c dT_c/dt = −A_c q_c          (chaleur latente de la graine incluse)
q_s = k ΔT / D · (Ra / Ra_c)^(1/3),     Ra = ρ g α ΔT D³ / (κ η(T_m))
```

* **Viscosité.** Loi d'Arrhenius η(T) = η_ref exp[E/R (1/T − 1/T_ref)], adoucie par l'eau du manteau.
* **Chaleur radiogénique.** U-238, U-235, Th-232 et K-40, avec leurs demi-vies réelles. Une partie des
  éléments est extraite dans la croûte continentale.
* **Régimes.**
  * **Tectonique mobile** : il faut de l'eau en surface (affaiblissement de la lithosphère), un manteau
    assez chaud et une surface pas trop chaude.
  * **Couvercle stagnant** : le flux est réduit et le volcanisme se fait par panaches.
  * **Régime « pâteux »** (*squishy lid*) : manteau très chaud, au-dessus de 1900 K, avec une hystérésis pour
    éviter les oscillations.
* **Vitesse des plaques.** Elle découle du flux : v ∝ (q / kΔT)², refroidissement d'un demi-espace. C'est la
  vitesse moyenne ; sa répartition entre les plaques vient de l'équilibre de leurs forces (section 6).
* **Chauffage de marée** (`mantle.py` ; Peale et al. 1979 ; Segatz et al. 1988 ; Henning et al. 2009). Le
  manteau répond aux marées de l'étoile comme un corps de Maxwell (rigidité μ = 6 × 10¹⁰ Pa, viscosité
  η(T_m)) : Im(k₂) = 57 η ω / (4 ρ g R [1 + (1 + 19 μ/(2 ρ g R))² (η ω/μ)²]), maximale quand η ω est de l'ordre
  de μ. L'excentricité dissipe P = (21/2) Im(k₂) (n R)⁵ e² / G et s'amortit
  (de/dt = −(21/2) Im(k₂) (M★/M)(R/a)⁵ n e) ; une planète qui ne tourne pas en synchronisme dissipe aussi la
  marée semi-diurne, P = (3/2) Im(k₂) G M★² R⁵/a⁶ |Ω − n|. C'est moins d'un gigawatt pour la Terre, mais des
  centaines de térawatts, et davantage, pour une planète proche d'une étoile peu massive sur une orbite un peu
  excentrique, ce qui peut maintenir son manteau chaud (comme Io). Les marées de la lune ne chauffent que les
  océans et ne sont pas comptées.
* **Dynamo.** Elle existe si le flux au noyau dépasse le flux adiabatique, ou si une graine solide cristallise
  (convection compositionnelle). Sans dynamo, le vent stellaire érode l'atmosphère.

## 6. Tectonique des plaques (`tectonics.py`, `mantle.py`)

Chaque plaque est un corps rigide qui tourne autour d'un pôle d'Euler. Elle porte sa carte « de référence » :
épaisseur et âge de la croûte, épaisseur de croûte felsique, nature continentale ou océanique, édifices
volcaniques et rugosité. Une cellule de la grille interroge chaque plaque, en lisant la carte de la plaque au
point Qᵀx. Seuls le découpage initial des plaques et la forme fine des lignes de rupture sont tirés au hasard ;
tout le reste découle des forces et de la chaleur.

### Ce qui fait bouger les plaques : l'équilibre des forces

Les plaques n'ont pas d'inertie à ces échelles : pour chacune, la somme des moments des forces est nulle
(Forsyth et Uyeda 1975 ; Conrad et Lithgow-Bertelloni 2002). Les forces motrices ne dépendent pas de la
vitesse, si bien que le moment total donne directement le vecteur rotation (pôle d'Euler et vitesse
angulaire), par un système 3 × 3 par plaque.

* **Traction des panneaux plongeants** (le moteur principal) : à chaque fosse, la plaque qui plonge est tirée
  vers la fosse, ~10¹³ N par mètre de fosse pour une lithosphère de 80 Ma, ∝ √âge (épaisseur de la
  lithosphère, jusqu'à 1,5 fois cette valeur). Les fosses du pas précédent sont mémorisées.
* **Poussée des dorsales** : force volumique ∝ pente du fond océanique (profondeur 2,6 km + 0,345 √âge),
  8,7 × 10⁸ N/m³, soit ~3 × 10¹² N/m de part et d'autre d'une dorsale.
* **Frottement à la base** : −η_b (v − u_manteau), η_b = 6 × 10¹⁴ N s/m³ (~1 MPa à 5 cm/an) ; ×5 sous les
  continents (racines épaisses), ×4 sur les bords des plaques (failles transformantes, fosses : il freine
  surtout les petites plaques), ×20 dans les collisions continentales. Quand le manteau s'écoule plus vite
  que la plaque, il l'entraîne.
* **Vitesse moyenne** : l'équilibre des forces répartit le mouvement entre les plaques ; son ampleur est celle
  que fixe le flux de chaleur du manteau (théorie de la couche limite, section 5). La vitesse quadratique
  moyenne de toutes les plaques est ramenée à cette valeur.
* Résultat : les plaques attachées à beaucoup de fosses vont vite (10 à 17 cm/an sur une jeune planète), celles
  qui en ont peu ou qui portent un continent vont lentement (3 à 5 cm/an), comme l'a montré Forsyth et Uyeda
  pour la Terre.

### La convection du manteau (bas degré)

Le manteau supérieur est décrit par un champ d'anomalie de température θ sous la lithosphère :

* **isolation par les continents** : sous un grand continent (couverture lissée sur ~1500 km), θ monte de
  ~1 K/Ma, jusqu'à 100 à 200 K sous un supercontinent (Gurnis 1988 ; Coltice et al. 2007) ;
* **panneaux plongeants** : refroidissement de ~2 K/Ma aux fosses (descentes froides) ;
* **panaches** : les points chauds, dont le nombre suit le flux de chaleur du noyau, réchauffent le manteau
  au-dessus d'eux (~6 K/Ma pour un panache moyen) ;
* **mélange convectif** : diffusion (il ne reste que les grandes longueurs d'onde) et retour à l'équilibre en
  ~200 Ma.

Le manteau remonte sous les anomalies chaudes et s'étale vers les froides : u = −K ∇θ (K = 3 × 10⁻⁵ m²/(s K),
quelques cm/an pour 100 K sur 3000 km), ce qui entraîne les plaques par le frottement à leur base.

* **Ruptures.** Une plaque se rompt quand le manteau sous elle dépasse +80 K (le plus souvent sous un
  supercontinent qui l'a isolé, ou au-dessus d'un panache), ou quand elle couvre plus de 30 % de la planète.
  La ligne de rift passe par le point le plus chaud, en travers de la plus grande dimension de la plaque.
  La remontée se vide alors en partie : fusion par décompression et grande province magmatique (2 × 10¹⁵ m³
  pour 80 K), comme celle qui accompagna l'ouverture de l'Atlantique. Les nouvelles plaques s'écartent ensuite
  d'elles-mêmes, entraînées par le manteau qui diverge sous le rift.
* **Points chauds et grandes provinces magmatiques** naissent de préférence là où le manteau est le plus chaud
  (probabilité ∝ exp(θ / 30 K)).

### Croûte, continents et relief

* **Aucune plaque** (divergence) : une dorsale crée de la croûte océanique neuve, d'autant plus épaisse que le
  manteau est chaud.
* **Deux plaques ou plus** (convergence) : la croûte océanique la plus vieille, donc la plus dense, plonge
  (subduction) ; la croûte felsique, légère, résiste à la subduction. Le continent, trop léger, s'empile :
  c'est la collision qui forme une chaîne de montagnes.
* **Arcs volcaniques et croissance des continents.** Le magmatisme d'arc produit ~60 km³ par km de fosse et par
  Ma à 5 cm/an (Clift et al. 2009 ; Reymer et Schubert 1984), proportionnellement à la vitesse de subduction ;
  la longueur des fosses est mesurée sur les frontières convergentes (corrigée de l'effet d'escalier de la
  grille, facteur π/4). La moitié de ce magma devient de la croûte felsique, le reste forme une racine mafique
  qui se détache. Une cellule devient continentale quand elle porte au moins 10 km de croûte felsique (en
  moyenne sur la cellule) : c'est la composition, et non l'épaisseur, qui fait un continent.
* **Points chauds.** Ils tracent des chaînes d'îles sur les plaques qui défilent.
* **Recyclage.** L'érosion de la base et la subduction des sédiments amincissent lentement les continents
  (0,006 km/Ma, modulé par l'érosion). Une croûte dont la part felsique tombe sous 5 km redevient océanique.
* **Érosion.** Pilotée par la pluie et la pente, elle diffuse le relief ; la croûte felsique suit la matière
  qui s'étale vers les marges.
* **Altitude.** Elle résulte de l'isostasie : profondeur des fonds océaniques d ≈ 2,6 km + 0,345 √âge(Ma), et
  équilibre d'Airy pour les continents.
* **Fusion de plaques.** Les petites plaques fusionnent avec leur voisine ; deux plaques en collision
  continentale prolongée se soudent. Un supercontinent est détecté quand un seul continent porte plus de 75 %
  des terres.
* **Ordres de grandeur obtenus** (planètes d'essai, préréglage `rapide`) : premiers continents vers 100 Ma,
  croissance de la croûte felsique de ~2 km³/an (Terre : 1 à 2 km³/an en moyenne), 40 à 55 % de croûte
  continentale après 3 Ga, 10 à 19 plaques, supercontinents qui durent 150 à 300 Ma avant de se disloquer.

## 7. Volcanisme et dégazage (`volcanism.py`)

* **Sources de magma.**
  * Dorsales : surface de croûte neuve × épaisseur.
  * Arcs : flux proportionnel à la subduction, avec recyclage du CO2 des carbonates et de l'eau du panneau
    plongeant.
  * Points chauds.
  * Grandes provinces magmatiques (LIP), dont la probabilité croît avec le flux de chaleur du noyau.
  * Volcanisme de panaches en couvercle stagnant.
* **Éruptions sous-marines ou aériennes**, selon l'altitude par rapport au niveau marin. Les éruptions
  sous-marines dégazent moins d'eau, à cause de la pression, et nourrissent des sources hydrothermales.
* **Composition des gaz.** Elle dépend de ΔIW. Un manteau réduit émet beaucoup de H2 et de CO, puits majeurs
  d'oxygène. Le manteau s'oxyde lentement au fil des milliards d'années.
* **Cycle profond de l'eau.** L'eau est dégazée aux dorsales et aux arcs, et réinjectée par subduction. Le
  manteau devient ainsi un réservoir d'eau.

## 8. Climat (`climate.py`)

C'est un modèle de bilan d'énergie bidimensionnel à l'équilibre annuel. Le climat s'ajuste en environ
1000 ans, bien plus vite qu'un pas géologique.

```
Q (1 − α_p) − OLR(T) + D ∇²T + H_océan = 0
```

* **Q : insolation annuelle** par latitude. Elle est intégrée sur l'orbite et dépend de l'obliquité et de
  l'excentricité. Une forte obliquité réchauffe les pôles.
* **OLR = σT⁴ / (1 + ¾τ)** : atmosphère grise. La profondeur optique vaut
  τ = τ_CO2(p) + τ_H2O(T) + τ_CH4 + 0,03, avec un élargissement des raies par la pression sèche.
  * La vapeur d'eau suit Clausius-Clapeyron, ce qui fournit la rétroaction vapeur.
  * Au-delà de 320 K environ, au-dessus d'un océan, le flux sortant plafonne à la limite de
    Simpson-Nakajima, environ 282 W/m² · (g/9,81)^0,12. Si le flux absorbé dépasse ce plafond, c'est
    l'**emballement de l'effet de serre** : les océans se vaporisent.
  * La colonne de vapeur est bornée par l'eau disponible : une fois les océans vaporisés, la température
    se stabilise.
* **Albédo.** Il combine l'océan, la glace de mer, la neige et les calottes, le sol nu, la végétation et les
  nuages.
  * La réflexion par les nuages augmente dans les climats chauds et humides (+0,10 entre 22 et 62 °C).
    Cette rétroaction négative, observée dans les modèles 3D (Wolf et Toon 2015), retarde la serre
    humide.
  * Une brume organique apparaît quand CH4/CO2 dépasse 0,1 et que le méthane est abondant
    (≳ 10⁻⁴ bar). Sans ce second seuil, des traces de CH4 sous un CO2 épuisé suffiraient à créer une
    brume, et un faux second équilibre climatique.
  * La rétroaction glace-albédo permet les **glaciations globales** (« Terre boule de neige »). Sous la
    banquise, l'océan reste liquide : la chaleur interne limite l'épaisseur de glace à h = k ΔT / q.
    L'océan ne gèle jusqu'au fond que s'il est moins profond que h.
  * Glace de mer et neige sont paramétrées sur la **température moyenne annuelle**, avec une amplitude
    saisonnière sous-maille :
    * glace de mer complète sous −15 °C, aucune au-dessus de −5 °C ;
    * neige permanente quand l'été reste sous 0 °C ;
    * neige saisonnière quand l'hiver passe sous −5 °C.

    Quand les saisons sont résolues (épisodes, suivi au ralenti), la paramétrisation reçoit la moyenne
    glissante de la température sur l'année écoulée, pas la température du moment (section 15).
* **Calibration.** Avec 280 ppm de CO2, une planète de type terrestre atteint 15 °C.
* **Seuils de glaciation mesurés** (grille 24 × 48, continents de l'essai `test_physique`, départ à 288 K,
  1 bar d'azote) :
  * Soleil actuel : 17,6 °C à 280 ppm, 7,9 °C à 100 ppm, −0,2 °C à 30 ppm, sans glaciation globale.
  * Soleil d'il y a 700 Ma (94 %) : −4 °C et un tiers de glace à 280 ppm ; glaciation globale à 100 ppm.
    Le modèle CCSM3 (Yang, Peltier et Hu 2012) place ce seuil entre 70 et 100 ppm.
  * Soleil jeune (72 à 80 %) : il faut 0,1 à 0,3 bar de CO2 pour rester tempéré ; en dessous, le climat
    bascule d'un coup en boule de neige. Les modèles 3D de l'Archéen (par exemple Charnay et al. 2013, Wolf
    et Toon 2013) obtiennent des climats tempérés avec moins de CO2, en partie grâce à la dynamique des
    cellules de Hadley et à des états partiellement englacés stables ; un modèle de bilan d'énergie diffusif
    tend à exagérer cette bistabilité (limite, section 18). Le méthane biologique (~10⁻⁴ bar) abaisse le
    seuil.
* **Transport de chaleur.** Le coefficient D ≈ 0,45 · P^0,8 · (Ω⊕/Ω)^0,6 W m⁻² K⁻¹ augmente avec la pression
  et diminue avec la vitesse de rotation. Une planète en rotation lente ou synchrone a donc des températures
  plus uniformes. Les courants océaniques transportent aussi de la chaleur, par advection amont.
* **Résolution.** On utilise des itérations de Newton amorties. L'opérateur (B − D∇²) est inversé de manière
  approchée par directions alternées : solveur dense en latitude, FFT en longitude.
* **Diagnostics.**
  * Températures d'été et d'hiver : l'amplitude saisonnière dépend de la continentalité.
  * Précipitations : cellules de Hadley (dont l'extension dépend de la rotation), déserts subtropicaux, rails
    des dépressions, continentalité et effet orographique.

## 9. Océans (`ocean.py`)

* **Niveau marin.** On le trouve par dichotomie sur l'hypsométrie, de sorte que le volume des bassins sous
  le niveau marin égale le volume d'eau liquide. Les calottes continentales stockent de l'eau et font
  baisser la mer.
* **Vents.** Le profil zonal de tension (alizés, vents d'ouest, vents polaires) suit l'extension de la
  cellule de Hadley.
* **Courants.** On résout l'équation de vorticité barotrope de Stommel sur les bassins réels :
  r ∇²ψ + β ∂ψ/∂x = rot(τ)/ρ. La méthode est une sur-relaxation rouge-noir, avec repli automatique sur un
  facteur plus prudent en cas de divergence. Les gyres et l'intensification des courants de bord ouest, de
  type Gulf Stream, **émergent** du terme β. Ils ne sont pas programmés.
* **Remontées d'eau** (*upwelling*). Elles proviennent de la divergence du transport d'Ekman,
  M = τ × k / (ρf), avec un transport nul à la côte. Les remontées équatoriales et côtières, riches en
  nutriments, nourrissent la photosynthèse.

## 10. Atmosphère et cycles (`atmosphere.py`)

Les réservoirs sont suivis en moles : N2, Ar, CO2 (océan et atmosphère), O2, CH4 et H2, ainsi que les
carbonates et le carbone organique enfoui.

**Cycle carbonate-silicate** (Walker, Hays et Kasting 1981). C'est le thermostat de la planète.

```
W_continents ∝ Σ A · ruissellement^0,65 · exp[Ea/R (1/288 − 1/T)] · (1 + relief) · (pCO2/p0)^0,3 · (1 + plantes)
W_fond_marin ∝ expansion · (pCO2/p0)^0,23 · exp[...] · (1 − 0,8 · glace de mer)
```

* L'équilibre est résolu implicitement, par dichotomie, en tenant compte de la sensibilité climatique.
  Trois garde-fous évitent des oscillations purement numériques entre serre et glaciation :
  * l'altération est limitée par l'apport de roche fraîche, W_eff = W / (1 + W / W_max) ;
  * le CO2 ne peut pas baisser de plus d'un facteur e⁻ᵈᵗ/³ᴹᵃ par pas ;
  * le carbone volcanique transite par un réservoir tampon (croûte, fluides, océan profond) de temps
    caractéristique 15 Ma, qui conserve la masse.
* Quand le dégazage est faible et l'insolation modeste, il n'existe parfois aucun équilibre chaud stable.
  Le climat suit alors un **cycle limite** : glaciation, accumulation du CO2, dégel brutal, puis
  altération rapide (Menou 2015). Ce cycle est souvent plus court que le pas de temps : les séries
  alternent alors d'un pas à l'autre.
* Sous une glace globale, l'altération s'arrête : le CO2 volcanique s'accumule jusqu'à la déglaciation.
* Sans eau liquide, il n'y a plus de puits : le CO2 s'accumule (scénario vénusien).

**Oxygène.**

* Sources : enfouissement du carbone organique (photosynthèse) et échappement de l'hydrogène.
* Puits : gaz volcaniques réduits (H2, CO), oxydation de la croûte neuve, altération oxydante et oxydation
  du méthane.
* Le méthane que les microbes tirent de la matière organique produite par photosynthèse oxygénique n'est
  pas un puits net. Son oxydation consomme l'O2 libéré lors de la synthèse de cette matière, qui n'est pas
  compté dans les sources : seul l'enfouissement l'est. Le compter comme puits ferait payer deux fois le
  même O2, et rendrait la Grande Oxydation presque impossible.
* Les électrons sont conservés. Hors photosynthèse oxygénique, qui casse l'eau, la biosphère ne crée pas de
  pouvoir réducteur : elle transforme en CH4 (4 H2 → CH4) le H2 volcanique qu'elle consomme. Le méthane
  biologique compté comme puits est donc borné par ce H2.
* Sous un air riche en O2, la matière organique est davantage oxydée avant d'être enfouie. L'efficacité
  d'enfouissement vaut 1 / (1 + (f_O2 / 0,15)²). Cette rétroaction régule le niveau d'oxygène ; elle est
  appliquée implicitement dans le bilan, pour ne pas osciller d'un pas à l'autre.
* Quand les sources l'emportent durablement, l'O2 s'accumule : c'est la **Grande Oxydation**. Dès quelques
  millièmes de bar d'O2, une couche d'ozone filtre les UV, ce qui permet de coloniser les terres.

**Méthane et hydrogène.** Ce sont des états quasi stationnaires. La durée de vie du CH4 chute de 10⁴ ans à
environ 10 ans en présence d'O2.

**Échappement.**

* L'hydrogène s'échappe à un débit limité par la diffusion (Φ ≈ 2,5·10¹³ f_tot cm⁻² s⁻¹) ou par l'énergie
  XUV.
* En régime de serre humide, la vapeur monte dans la haute atmosphère : les océans sont perdus.
* Sans champ magnétique, le vent stellaire arrache l'atmosphère.
* Quand la planète est surchauffée par la géante rouge, l'échappement devient hydrodynamique.

## 11. Impacts (`impacts.py`)

* **Flux.** Il décroît exponentiellement après la formation (bombardement tardif) vers un fond constant :
  environ un impacteur de plus de 10 km par 100 Ma. Les tailles suivent N(>D) ∝ D⁻² entre 5 et 10 km, puis
  D⁻³ au-delà : les impacteurs de plus de 40 km sont très rares après le bombardement initial.
* **Effets**, selon l'énergie E = ½ m v².
  * Cratère, visible dans la topographie pour les grands impacts.
  * Fraction de biomasse tuée : 1 − exp(−(E/10²⁴ J)^0,6). La survie dépend de la taille des organismes.
  * Vaporisation des océans et stérilisation au-delà d'environ 10²⁶ J. Des microbes peuvent survivre dans
    la croûte profonde et recoloniser l'océan.
  * Apport d'eau et de matière organique par les comètes.
  * Destruction de la planète si l'énergie dépasse l'énergie de liaison gravitationnelle.
* **Hiver d'impact.** Poussières et suies ajoutent à l'albédo min(0,4 ; 0,5 × fraction tuée), qui décroît en
  un an. Il n'est suivi que dans un épisode ou un suivi au ralenti : il dure quelques années, bien moins qu'un
  pas géologique (au moins 1 000 ans), et n'apparaît donc pas dans les images de pas géologiques. C'est
  physique : à la vitesse de ces pas, quelques années ne durent qu'une fraction de milliseconde à l'écran.
  L'épisode déclenché par un impact meurtrier commence avec les poussières de cet impact : il suit l'hiver qui
  vient de commencer. Avant cette correction, il commençait sous un ciel clair. Les autres impacts du pas
  géologique précédent tombent n'importe quand dans ce pas, et leur hiver est fini.
* **Éclair.** L'image du pas d'un grand impact (au moins 40 km, ou plus de 20 % de la biomasse tuée, ou plus de
  5 % de l'océan vaporisé) porte un éclair. La visionneuse l'affiche et le marque sur la frise, même à grande
  vitesse.

### Atmosphère de vapeur après un impact (`vapeur.py`)

Quand un impact vaporise plus de ~1 bar d'eau, cette eau quitte l'océan : le fond des mers se découvre sous une
atmosphère épaisse de vapeur. C'est la physique de la naissance (`birth.py`), appliquée à la vapeur d'un
impact (Sleep et al. 1989) :

* **Départ.** La part de l'énergie de l'impact qui dépasse ce qu'il fallait pour vaporiser l'océan
  (0,3 E − M_océan (L + c Δt)) chauffe la vapeur et la croûte. Leur capacité vaut W/A · c_p,vapeur +
  3 × 10⁶ J/m²/K. La surface est plafonnée à 1 300 K.
* **Refroidissement.** La vapeur rayonne OLR(T_s, p_w) : atmosphère grise, mais jamais moins que la limite de
  Simpson-Nakajima, ~282 W/m² × (g/9,81)^0,2. Elle absorbe ASR = S (1 − 0,3)/4. Elle se refroidit à
  dT/dt = −(OLR − ASR)/C jusqu'à la saturation.
* **Pluie.** À la saturation, la chaleur latente fixe la température, et la vapeur se condense à
  dm/dt = (OLR − ASR) A / L. Pour un océan terrestre entier, après ~950 K au départ :

  | étoile | durée de la phase (refroidissement compris) |
  |---|---|
  | Soleil actuel | ~8 700 ans |
  | Soleil jeune (72 %) | ~2 500 ans |

  C'est l'ordre de grandeur de Sleep et al. (1989), quelques milliers d'années.
* **Fin.** Quand il reste moins de 2 % de la vapeur, ou que la vapeur n'émet plus assez pour se condenser, le
  reste revient à l'océan et le modèle de climat reprend, comme à la fin de la naissance. Une planète proche
  du seuil d'emballement (OLR − ASR ≤ 0 pour la vapeur) rend donc sa vapeur aussitôt au climat ordinaire, qui
  décide seul de l'emballement.
* **Vapeur trop faible.** Sous quelques bar, la vapeur n'émet pas assez pour se condenser seule : la limite de
  Simpson-Nakajima ne vaut que si la vapeur domine (facteur p/(p + 1 bar)). Elle est alors à l'équilibre avec
  le climat ordinaire, qui la garde : pas de phase de vapeur à part.
* **La vie.**
  * Vaporiser la zone éclairée de l'océan, ~200 m d'eau (2 × 10⁵ kg/m²), stérilise sa surface (Sleep et al.
    1989). Seule une lignée chimiolithotrophe des profondeurs peut survivre, une fois sur deux, et recoloniser
    après la pluie (`Biosphere.sterilize`).
  * En dessous, la vie des eaux plus profondes survit. Le modèle, sans profondeur, la suspend pendant la phase
    de vapeur, qui dure de quelques années à un siècle. Elle reprend ensuite telle quelle.
  * Pendant la phase, la surface stérilisée n'est pas recolonisée.
* **Pendant la phase.**
  * La surface est uniformément à la température de la vapeur, sans glace ni neige, sous un voile de vapeur
    (images).
  * La mer baisse de toute l'eau partie en vapeur. L'eau qui s'échappe dans l'espace est prise sur la vapeur.
  * Les épisodes et le suivi au ralenti font évoluer la vapeur à chaque pas.
  * Le pas géologique est plafonné au quart de la durée restante de la phase, mais pas en dessous de
    1 000 ans : on voit la pluie rendre l'océan.
* **Pendant le pas de l'impact.** Une vapeur née à la fin d'un pas ne pèse que sur l'état d'arrivée (image,
  niveau de la mer, chronique). Pendant ce pas, l'atmosphère, la chimie et la vie ont connu le climat sans
  vapeur.

## 12. Chimie prébiotique (`prebiotic.py`)

C'est une « chimie artificielle » de polymères sur un alphabet {A, B}, analogue abstrait d'un monde à ARN.
Elle est simulée par tau-leaping dans des réacteurs placés sur de vrais sites de la planète :

* sources hydrothermales sous-marines ;
* mares volcaniques sur les terres émergées (cycles humide/sec) ;
* rivages exposés aux UV sous une atmosphère réductrice (type Miller-Urey).

**Rythme.** À chaque pas géologique Δt (en Ma, plafonné à 10), chaque réacteur fait n·Δt/5 + 1 étapes de
tau-leaping, puis un essai de formation de vésicules. Pour un pas plus court que 1 Ma (passage recalculé par
la visionneuse), la chimie avance par tranches de 1 Ma : elle ne tourne qu'une fois le million d'années
accumulé. Sans cela, chaque pas compterait pour au moins 1 Ma de chimie, et la vie naîtrait d'autant plus tôt
que le pas est court.

**Réactions.**

* Apport de nourriture (monomères à trimères). Le débit dépend de l'énergie disponible et du caractère
  réducteur du milieu, et il chute en présence d'O2.
* Hydrolyse, plus rapide à chaud (loi d'Arrhenius).
* Ligation spontanée, rare.
* Ligation **catalysée** : une fraction des polymères de 7 unités ou plus se replie en catalyseur. Un
  catalyseur reconnaît une jonction x|y par appariement complémentaire A↔B. Quels polymères catalysent
  quoi est un tirage aléatoire propre à la planète : ce sont ses « lois chimiques ».

**Détection de la vie.** On calcule à chaque pas l'**ensemble RAF maximal** (algorithme de Hordijk et Steel),
c'est-à-dire un réseau où chaque réaction est catalysée par une molécule du réseau et où tout est produit à
partir de la nourriture. Son **expression** est la part de la masse de polymères qu'il représente.

**Membranes et première cellule.** Aucun taux d'apparition de la vie n'est imposé : la première cellule naît
d'événements chimiques tirés au hasard.

* **Amphiphiles.** Les réacteurs produisent aussi des molécules amphiphiles (acides gras), par synthèse de
  type Fischer-Tropsch sur les minéraux en milieu réducteur. Leur production croît avec l'énergie et les
  réducteurs, et double dans les mares, où l'évaporation les concentre. Elles sont perdues par dilution et
  par hydrolyse, plus vite à chaud.
* **Vésicules.** Au-delà d'une concentration critique, les amphiphiles s'assemblent en vésicules. Ce seuil
  est trois fois plus élevé en eau de mer (sources, rivages) qu'en eau douce (mares), car les ions Mg²⁺ et
  Ca²⁺ déstabilisent les membranes d'acides gras.
* **Encapsulation.** Chaque vésicule enferme au hasard, molécule par molécule (tirage binomial), environ
  25 % du contenu du réacteur. Le réacteur représente en effet un micro-compartiment (pore minéral,
  gouttelette) de taille voisine. Les petites molécules de nourriture traversent la membrane.
* **Naissance.** La vésicule devient une protocellule si les molécules qu'elle contient forment, à elles
  seules, un ensemble autocatalytique d'au moins trois réactions : elle peut alors croître et se diviser.

La vie apparaît donc là où les membranes se forment **et** où une vésicule capture un réseau complet. Sur 16
planètes simulées, un réseau autocatalytique apparaît presque partout, mais la vie seulement sur 9. Elle
manque là où les amphiphiles restent sous le seuil critique, surtout en eau de mer.

**Paramètres choisis.** Le débit de synthèse des amphiphiles, les deux concentrations critiques, la taille des
vésicules et la fraction enfermée sont des choix de modélisation. Leurs valeurs réelles sont mal connues, et
elles déterminent directement la fréquence de la vie. Ils sont regroupés en tête de `prebiotic.py`.

Aux sources hydrothermales, la serpentinisation des roches fournit du H2 sur place, même sous une atmosphère
peu réductrice. Une source a une température tirée entre 47 et 102 °C, mais toujours supérieure d'au moins
15 °C à celle de l'océan voisin. Dans un océan trop chaud (emballement de l'effet de serre), la chimie
s'arrête donc.

Les sites bougent avec la tectonique. Un réacteur dont le site change de nature disparaît : une source
dont le plancher a émergé, ou une mare noyée par la mer. Un réacteur qui n'a plus de site du même type à
proximité ne survit qu'avec une probabilité de 80 % par pas. 
**Premier génome.** Il est construit uniquement à partir des polymères enfermés (A = 0, B = 1) : ses traits
et ses quatre premiers gènes de 128 bits sont lus dans ces séquences. Aucun gène n'a d'activité enzymatique :
la première cellule ne sait ni capter la lumière, ni utiliser l'hydrogène. Deux grandeurs viennent de son lieu
de naissance, parce qu'elles y sont mesurées :

* son optimum thermique est la température de l'habitat où elle s'installe, le plus proche du site d'origine
  (pour une source, la source la plus active du voisinage) ;
* sa capacité à se nourrir des molécules organiques abiotiques est l'expression de son réseau, c'est-à-dire
  la part de la nourriture qu'il transforme.

Tout métabolisme efficace doit ensuite être découvert par mutation et sélection. Une protocellule peut donc
naître puis s'éteindre aussitôt, faute de métabolisme viable.

Selon les lois chimiques tirées et l'environnement, la vie apparaît donc vite, tard ou jamais.

## 13. Biochimie planétaire et génétique (`biochem.py`, `genetics.py`)

L'idée : les **lois** de l'énergie sont universelles, mais les **protéines** capables de les exploiter sont
propres à chaque planète. Deux planètes partent donc de la même chimie redox, mais découvrent leurs
métabolismes dans un ordre et à des dates différents, voire pas du tout.

### Chimie redox universelle

Un métabolisme tire son énergie d'un transfert d'électrons d'un **donneur** vers un **accepteur**. Les
potentiels standard (volts, à pH 7) sont ceux de la chimie :

| donneurs | H2 | matière organique | CH4 | sulfure | Fe²⁺ | eau |
|---|---|---|---|---|---|---|
| E (V) | −0,41 | −0,43 | −0,24 | −0,22 | 0 | +0,82 |

| accepteurs | CO2 → CH4 | sulfate | Fe³⁺ | O2 |
|---|---|---|---|---|
| E (V) | −0,24 | −0,22 | 0 | +0,82 |

* **Chimiotrophie.** Une combinaison donneur → accepteur n'est viable que si elle libère au moins 0,10 V par
  électron (le minimum pour synthétiser de l'ATP). Son rendement est proportionnel à ΔE. Sur les 20
  combinaisons, 13 passent ce seuil (méthanogenèse, sulfato-réduction, respiration aérobie, ferro-oxydation…) ;
  les autres sont interdites par la thermodynamique, sur toute planète.
* **Fermentation.** La matière organique est découpée en méthane et CO2, avec un faible rendement.
* **Lumière.** Un photosystème élève un électron d'environ 1 V. Un seul suffit pour prendre les électrons de
  H2, du sulfure ou du fer ferreux et fixer le CO2 ; **prendre ceux de l'eau exige deux photosystèmes en
  série** (+0,82 V jusqu'à −0,4 V). C'est de la physique : l'ordre anoxygénique puis oxygénique n'est donc pas
  imposé, mais il est probable. Chacun des deux types de photosystèmes (a et b) suffit seul à une
  photosynthèse sans oxygène, comme chez les bactéries pourpres et les héliobactéries ; leur réunion dans une
  même lignée (par transfert de gènes ou duplication) ouvre la voie à l'oxygène. Un photosystème seul peut aussi
  servir de pompe à protons lumineuse, sans fixer le carbone. Cette règle n'est pas un raccourci pour aider
  l'évolution : c'est de la biochimie. Un centre réactionnel de type I (héliobactéries, bactéries vertes
  sulfureuses) ou de type II (bactéries pourpres, Chloroflexus) fonctionne seul, et l'énergie d'un photon
  suffit pour H2, H2S ou Fe²⁺. La retirer serait faux, avec ou sans tunnel stochastique : le photosystème b
  serait alors inutile seul, et sa naissance un col artificiel.
* **Carbone.** Les organismes qui ne fixent pas le CO2 ont besoin de matière organique.

### Protéines propres à chaque planète

Chaque réaction exige des **composants** : un transporteur pour le donneur, une réductase pour l'accepteur,
une enzyme de fermentation, deux photosystèmes (a et b), et une enzyme de fixation du carbone. Deux autres
composants ne sont pas des métabolismes : l'**adhésine** (coller les cellules filles) et la
**phagocytose** (englober d'autres cellules). Cela fait 16 composants en tout. Pour chaque planète, chaque composant reçoit un **motif** aléatoire de 128 bits et un **rayon
d'activité** de 8 à 14 bits. Un gène dont la distance de Hamming d au motif est inférieure au rayon r a
l'activité (1 − d/(r+1))². Les composants d'une réaction se suivent sur le flux d'électrons, comme les
enzymes d'une chaîne : chacun oppose une résistance 1/a, et le flux vaut n / Σ 1/a_i (Kacser et Burns 1973).
Il vaut 1 si tous sont parfaits et 0 s'il en manque un. Il est proche de l'activité du plus faible, sans
jamais dépasser n fois celle-ci, mais améliorer n'importe lequel l'augmente. Avec un minimum strict, deux
composants exactement aussi faibles formaient un plateau : améliorer l'un seul ne servait à rien. Une lignée
en route vers la photosynthèse oxygénique s'y arrêtait à une activité de 0,25, alors que la pente montait
jusqu'au bout (+96 % de croissance).

Les motifs sont regroupés en **familles** (les réductases entre elles, les transporteurs entre eux, les deux
photosystèmes), avec des distances tirées pour chaque planète. Un gène de réductase peut donc, par
duplication et quelques mutations, devenir une autre réductase : c'est le recrutement de fonctions observé
dans le vivant. Mais la distance d'une famille à l'autre change de planète en planète, si bien que les
chemins évolutifs les plus courts diffèrent. Deux tremplins existent : l'enzyme de fermentation peut, à
moitié, servir de transporteur pour la matière organique (chaîne respiratoire modulaire), et la pompe à
protons lumineuse ne demande qu'un photosystème.

Un gène aléatoire de 128 bits tombe dans le rayon d'un motif avec une probabilité de 10⁻²⁷ à 10⁻²¹ :
l'espace des séquences est immense, comme pour les vraies protéines, et une fonction nouvelle n'est jamais
« à deux mutations ».

### Génome de taille variable

Un génome est fait de :

* **douze traits quantitatifs** de 16 bits en code de Gray : optimum et largeur thermiques, hétérotrophie,
  tolérance à l'O2, résistance à la dessiccation, protection UV, taille des cellules, dispersion, taux de
  mutation, efficacité nutritive, programme de colonie, système de transport interne (section 16) ;
* **une liste de gènes de 128 bits**, de longueur variable. Chaque gène coûte de l'énergie à copier (0,1 %
  par gène, plus 1 % par protéine pleinement exprimée). Le génome grandit par duplication, transfert horizontal et naissance de gènes, et rétrécit par
  délétion.

Le taux de mutation par génome est μ = 10^(−4 + 3 × trait), réparti sur tous les bits.

## 14. Biosphère, sélection naturelle et évolution (`biosphere.py`)

**Représentation.** Une matrice B[souche, cellule] donne la biomasse de chaque génotype dans chaque cellule.

**Ressources par cellule.**

| ressource (canal) | provenance | exploitée par |
|---|---|---|
| H2 | sources hydrothermales, H2 volcanique | méthanogenèse, sulfato- et ferri-réduction à l'hydrogène, oxydation de H2 |
| CH4 | sources, méthane atmosphérique, production des méthanogènes | méthanotrophes |
| Fe²⁺ | sources, fer dissous des océans anoxiques, produit des ferri-réducteurs | ferro-oxydants, photosynthèse au fer |
| sulfure | sources, soufre volcanique, produit des sulfato-réducteurs | sulfo-oxydants, photosynthèse au soufre |
| lumière × nutriments | insolation × remontées d'eau et rivières ; sur terre, insolation × pluie | photosynthèses, pompe lumineuse |
| matière organique | production des autotrophes, et un peu de synthèse abiotique | fermentation, respirations |

Chaque réaction est en plus limitée par la disponibilité de son accepteur (O2, sulfate, Fe³⁺, CO2) et, pour
qui ne fixe pas le carbone, par la matière organique. La moitié des produits d'une guilde (CH4, Fe²⁺, sulfure,
sulfate, Fe³⁺, matière organique) est recyclée comme ressource pour les autres au pas suivant : les cycles
du soufre et du fer se ferment ainsi entre organismes.

**Dynamique.**

* **Pas de temps.** Ils sont choisis par l'horloge adaptative (section 15).
* **Gain.** Chaque canal de ressource R est partagé entre les souches selon gain_i = B_i e_i² R / Σ_j B_j e_j. La
  biomasse d'une cellule est donc limitée par ses ressources.
* **Efficacité.** L'efficacité e combine l'activité des réactions (pondérée par leur rendement) et la tolérance locale : température
  (gaussienne autour de T_opt), UV, toxicité de l'O2, dessiccation sur les terres et coûts métaboliques de
  chaque fonction. La toxicité de l'O2 est calculée par cellule. Près des sources hydrothermales, les
  fluides réduits gardent des refuges anoxiques ; et partout sous le fond marin, quelques centimètres de
  sédiment restent anoxiques. Les anaérobes survivent ainsi à la Grande Oxydation. Les photosynthétiseurs
  oxygéniques, qui fabriquent l'O2 dans leurs propres cellules, sont en partie protégés contre lui. La
  taille n'est ni favorisée ni pénalisée par une règle : elle agit par la diffusion et la prédation
  (section 16).
* **Sélection naturelle.** C'est une dynamique de réplicateur : les génotypes les mieux adaptés localement
  remplacent les autres.
* **Dispersion et transport.** Les organismes se dispersent entre cellules voisines, selon leur gène de
  dispersion, et sont transportés par les courants marins.
* **Mutations.** Voir la section 15 : à chaque pas, toutes les mutations accessibles aux principales lignées
  sont évaluées dans leur environnement réel.
* **Spéciation.** Une souche fonde une nouvelle espèce quand elle s'écarte de 12 bits ou plus du fondateur de
  son espèce. La phylogénie complète est conservée et chaque espèce reçoit un nom latin généré.
* **Grandes transitions.** Elles sont constatées quand un phénotype dépasse 0,5 % de la biomasse : chaque
  nouveau métabolisme (sous son nom chimique), la fixation du carbone, la prédation, les grandes cellules, la
  multicellularité, les organismes macroscopiques, le transport interne, la conquête des terres, les plantes,
  les animaux et les grands animaux. Aucune n'exige un seuil d'oxygène : ce sont des descriptions du corps
  des organismes (section 16), et non des conditions.
* **Extinctions.** Un impact ou un changement climatique brutal peut tuer une grande partie des espèces.
  Lors d'un hiver d'impact, les petits organismes résistent bien mieux que les grands ; la chronique
  indique la part de biomasse réellement détruite. Une
  extinction de masse est déclarée quand plus de 30 % des espèces disparaissent en un pas.

**Rétroactions sur la planète.**

* L'enfouissement de carbone organique est une source d'O2.
* Les flux transmis à l'atmosphère (enfouissement, méthane, consommation de H2) suivent ceux de la
  biosphère avec un temps de réponse de 30 Ma, celui des stocks de nutriments et des sédiments. Sans ce
  délai, un monde proche du seuil d'oxygénation basculerait à chaque pas de temps.
* Les méthanogènes produisent du CH4 (effet de serre) et les chimiotrophes consomment du H2.
* La végétation terrestre assombrit l'albédo et accélère l'altération des roches, donc refroidit le climat.

## 15. Horloge adaptative (`simulation.py`, `realtime.py`, `Biosphere.step_stable` et `step_realtime`)

Le pas de temps s'adapte à la situation. Quand tout est stable, le temps passe très vite ; quand un événement
perturbe la planète et sa vie, il ralentit, jusqu'à suivre la vie de jour en jour.

| régime | quand | représentation de la vie | pas |
|---|---|---|---|
| **géologique, sans vie** | pas encore de vie, ou plus de vie | — | 1 à 50 Ma |
| **stable** | vie bien installée, environnement calme | écologie à l'équilibre ; mutations fixées à leur taux théorique | 1 à 10 Ma |
| **populations** | après une perturbation, tant que les choses bougent | populations par génotype, générations, sélection, mutations | 1 mois à 10 ans |
| **individus** | la vie compte moins d'un milliard d'individus (origine, survivants) | individus comptés un à un, hasard démographique | quelques jours |
| **suivi au ralenti, sans vie** | la lecture en direct demande des pas de moins de 1 000 ans, sans vie | — | 1 jour à 1 000 ans |

Avec la vie, le suivi au ralenti reprend les régimes des populations et des individus, au pas de la lecture
s'il est plus court.

### Les épisodes rapides

Un épisode commence quand :

* **la vie apparaît** : une seule protocellule ;
* **un impact** tue au moins la moitié de la biomasse (au plus un épisode d'impact par tranche de 10 Ma) ;
* **une innovation majeure** se fixe en régime stable (nouveau métabolisme, respiration, multicellularité…) ;
* **une extinction de masse** se produit ;
* **l'oxygène** commence à s'accumuler dans l'air ;
* **le climat** change de plus de 5 °C d'un pas géologique à l'autre (au plus un épisode par 20 Ma).

Pendant un épisode, ce qui évolue en millions d'années (continents, manteau, noyau, étoile) est gelé. Le
climat est transitoire et, pour les pas de moins d'un an, résout les saisons. L'atmosphère, les éruptions,
les impacts et la vie évoluent à chaque pas.

**Choix du pas.**

1. **Régime des individus.** Tant que la vie compte moins d'un milliard d'individus, le pas vaut au plus trois
   générations de la lignée dominante, soit quelques jours pour des microbes.
2. **Régime des populations.** On compare la dernière année (12 pas d'un mois, ou un pas d'un an ou plus) à la
   précédente, sur trois grandeurs :
   * la biomasse totale ;
   * la composition fonctionnelle, c'est-à-dire la part de chaque mode de vie (les changements de nom d'espèce
     dus à la dérive neutre ne comptent pas) ;
   * la température moyenne.

   Le pas suivant vise au plus 5 % de variation biologique et 0,5 °C par pas. Il est pris sur l'échelle 1 mois,
   1, 2, 5 et 10 ans, en montant d'un échelon à la fois. Il ne redescend que si les changements sont nettement
   plus rapides. Une fois passé aux pas annuels, il ne revient aux mois que pour une grande éruption ou un
   impact : chaque bascule entre saisons résolues et moyenne annuelle crée un petit sursaut du climat, que le
   contrôle prendrait sinon pour une perturbation.
3. **Retour au calme.** L'épisode se termine après trois pas calmes d'au moins 5 ans, c'est-à-dire avec moins
   de 2 % de variation biologique par an et moins de 0,1 °C par an de tendance de température. Les dérives plus
   lentes, comme l'accumulation de l'oxygène ou du méthane, sont laissées au régime stable. Un épisode dure au
   plus 1000 ans.

**Saisons.** Avec un pas plus court qu'un an, chaque pas reçoit l'insolation de sa période de l'année. Elle
dépend de la déclinaison du soleil, donnée par l'obliquité, et de la distance à l'étoile, donnée par
l'excentricité. L'année commence à l'équinoxe de printemps de l'hémisphère nord, et le périhélie est placé
au solstice d'hiver nord, comme sur Terre. Le moment de l'année se déduit du temps absolu de la simulation :
un calendrier unique pour toute l'histoire.

**Climat transitoire.** La température suit C dT/dt = flux absorbé − flux émis + transport. C vaut
2,1 × 10⁸ J/m²/K sur l'océan libre (couche de mélange de 50 m) et 10⁷ J/m²/K sur les terres et sur la
banquise, qui isole l'océan. L'océan libre répond en quelques années ; les continents et la glace en quelques
semaines. Chaque pas résout l'équation implicite par les mêmes itérations amorties que l'équilibre. Un
épisode part d'un équilibre bien convergé, avec des courants marins résolus avec soin et recalculés seulement
si les vents changent.

**Glace et neige quand les saisons sont résolues.** La paramétrisation de la glace et de la neige (section 8)
est calée sur la température moyenne annuelle. Avec un pas de moins d'un an, elle reçoit donc la moyenne
glissante de la température sur l'année écoulée (`Climate.T_run`), tenue à jour de façon implicite à chaque
pas : T_run ← T_run + (T − T_run) · min(Δt / 1 an, 1). L'inertie de la banquise suit la même glace.

Avant cette correction, la paramétrisation recevait la température du moment :
* en hiver, l'océan restait liquide jusqu'à −5 °C, ce qui n'a pas de sens physique (l'eau de mer gèle à
  −1,8 °C) ;
* en été, la glace fondait.

Sur une planète océan analogue à la Terre (graine 37, obliquité 23,4°), l'équilibre annuel donne −0,5 °C et
33 % de glace. Le même état suivi mois par mois dérivait vers +12,6 °C et 5 % de glace en quinze ans. Avec la
moyenne glissante, il reste à −0,7 °C la première année et à +0,2 °C après quinze ans, avec 32 % de glace. La
différence qui subsiste vient de la non-linéarité du rayonnement sur le cycle saisonnier. Les épisodes
rapides ordinaires souffraient du même défaut : ils commencent au pas mensuel.

**Atmosphère.** Ce sont les bilans de la phase géologique, intégrés sur le pas. Le méthane relaxe vers son
équilibre avec sa durée de vie photochimique : 10⁴ ans sans oxygène, une dizaine d'années avec de l'O2. Les
flux de la biosphère sont transmis sans retard.

**Éruptions explosives.** Leur fréquence suit celle de la Terre, environ une éruption d'indice VEI ≥ 6 tous
les 50 ans. Elle est multipliée par le magmatisme aérien relatif et par le volume relatif de croûte
continentale, car les magmas explosifs, riches en silice, naissent sous les continents et dans les zones de
subduction. Les tirages se répartissent ainsi : 94 % d'indice 6, 5 % d'indice 7, 1 % d'indice 8.

| indice VEI | exemple terrestre | albédo ajouté au pic | refroidissement obtenu |
|---|---|---|---|
| 6 | Pinatubo, 1991 | 0,006 | environ −0,4 °C |
| 7 | Tambora, 1815 | 0,010 | environ −0,7 °C |
| 8 | Toba, il y a 74 000 ans | 0,05 | plusieurs degrés |

Chaque éruption tombe à une date au hasard dans le pas. Ses aérosols décroissent en un an, et le climat reçoit
leur moyenne sur le pas.

### Le suivi au ralenti (`Simulation._start_watch`, `Episode(watch=True)`)

Un pas géologique ne descend pas sous 1 000 ans : le climat y est un équilibre annuel. Quand la lecture en
direct (ou un passage recalculé en relecture) demande des pas plus courts, la planète est suivie par le moteur
des épisodes, même sans vie :

* **Pas.** C'est le pas voulu par la lecture (`Simulation.watch_yr`). Il va d'un jour, puisque l'insolation y
  est une moyenne journalière, à 1 000 ans. Il n'est jamais plus long que ce qu'exige la justesse : avec la vie,
  il reste au plus égal au pas des régimes des individus (trois générations) et des populations (dix ans au
  plus).
* **Ce qui avance pas à pas.** Le climat est transitoire : il garde la mémoire thermique de l'océan et résout
  les saisons sous un an. L'équation implicite reste stable à tout pas : à 1 000 ans, elle redonne
  l'équilibre. Avancent aussi l'atmosphère, les éruptions explosives, les impacts et la vie, et la chimie
  prébiotique tant que la vie n'existe pas. Celle-ci accumule le temps et avance par tranches de 1 Ma, comme
  en régime géologique (section 12).
* **Calendrier unique.** Le moment de l'année se déduit du temps absolu (`realtime.year_phase`). Deux
  épisodes, ou deux tranches de suivi, gardent ainsi des saisons continues. Avant ce suivi, chaque épisode
  commençait à l'équinoxe de printemps.
* **Géologie gelée par tranches de 1 000 ans** (`WATCH_SEGMENT_YR`). À la fin de chaque tranche, un **pas de
  rattrapage** fait avancer sur la durée de la tranche ce qui évolue lentement : étoile, orbite, rotation,
  manteau, plaques, volcanisme, cycle profond de l'eau et du carbone, niveau de la mer, courants. Il ne
  touche pas au temps et ne refait rien de ce que la tranche a déjà calculé : climat, atmosphère, vie, chimie,
  impacts. Le suivi reprend ensuite du même état transitoire. Il reste un seul épisode dans le rapport (régime
  « suivi au ralenti » de l'horloge).
* **Pas de temps perdu pour la géologie.** Avant ce changement, les années d'un épisode étaient perdues pour
  la géologie, au plus 1 000 ans par épisode. Désormais, le pas géologique qui suit un épisode fait avancer
  les processus lents sur sa propre durée **plus** celle de l'épisode (`_geo_owed_myr`). Le test vérifie
  l'invariant du freinage par la lune : P^2,5 croît exactement comme le temps écoulé, épisodes compris.
* **Conséquences géologiques des impacts.** Dans un épisode ou un suivi, un impact a désormais les mêmes
  conséquences qu'en régime géologique :
  * le bassin est creusé dans la croûte ;
  * l'eau apportée s'ajoute à l'océan ;
  * un océan vaporisé à plus de 90 % stérilise la surface et éteint les réacteurs prébiotiques ;
  * un impacteur assez énergétique pulvérise la planète.

  Le relief affiché reste gelé jusqu'au rattrapage.
* **Carbone vers le manteau.** Les carbonates subduits pendant les pas courts (`carbon_to_mantle`)
  s'accumulent (`_c_mantle_pending`). Ils sont rendus au manteau au pas géologique suivant. Avant, ceux des
  épisodes étaient perdus.
* **Fin du suivi.** Le suivi s'arrête quand la lecture accélère. S'il voit apparaître la vie, ou un impact qui
  tue plus de la moitié de la biomasse, il devient un épisode ordinaire : celui-ci dure jusqu'au retour au
  calme, même si la lecture accélère ensuite.

Coût mesuré en grille 48 × 96, sans vie :

| pas | coût |
|---|---|
| un mois | 15 ms |
| un an | 12 ms |
| 300 ans | 7 ms |
| pas géologique de 1 000 ans | 31 ms |

### La vie dans les trois régimes

**Taille, générations, individus.** La masse d'un individu va de 10⁻¹⁵ kg (bactérie) à 1000 kg selon le gène
de taille. Le temps de génération suit la loi allométrique t ≈ 1 an × (M / 1 kg)^¼ : quelques heures pour une
bactérie, une dizaine d'années pour un éléphant. La biomasse 1 (unité interne) vaut 10 g/m², et le nombre
d'individus d'une souche dans une cellule est N = biomasse × aire / masse individuelle. La première cellule
vivante est **un seul individu**.

**Dynamique des populations** (régimes des individus et des populations, `step_realtime`) :

* **Transport.** Le plancton suit les vrais courants marins. La dispersion active parcourt de 10 à 1000 km par
  an selon le gène de dispersion.
* **Sélection.** La compétition pour les ressources donne la croissance par génération g de chaque souche,
  relative à la communauté de sa cellule (ḡ). Sur le pas, la fréquence d'une souche est multipliée par
  (g/ḡ)^G, où G est le nombre de générations du pas.
* **Croissance.** Elle est logistique : au plus un doublement par génération, jusqu'à la capacité des
  ressources. Une protocellule seule devient 10²² cellules en une semaine environ.
* **Démographie.** On compte des individus entiers. En dessous d'un million d'individus dans une cellule, leur
  nombre est tiré au hasard (loi de Poisson) : les petites populations peuvent disparaître par malchance.

**Mutations** (`mutations.py`, `popgen.py`, `Biosphere._mutate_neighbors`, tous régimes). Pour chaque lignée
évaluée, **toutes** les mutations accessibles sont évaluées dans les cellules où elle vit. Avec μ_b le taux par
bit et μ le taux par génome :

* chaque bit fort des traits quantitatifs (μ_b ; les 4 bits de poids faible, à l'effet négligeable, sont omis) ;
* pour un **gène exprimé** : sa perte (μ × 3 % / n), sa duplication (μ × 5 % / n), sa mise sous silence par
  une mutation de son promoteur (μ_b × 20 sites), et un bit corrigé vers chaque cible à portée de son activité
  principale **ou secondaire** (μ_b × d, d bits faux) ;
* pour un **gène silencieux** : sa perte, sa réexpression (μ_b × 2 sites) ; sa séquence dérive librement ;
* **transfert horizontal** d'un gène fonctionnel d'une voisine ; **naissance d'un gène** à partir d'ADN non
  codant : une séquence quelconque (presque toujours sans fonction), ou, très rarement, une séquence qui tombe
  dans le rayon d'une cible (μ × 1 % × 10⁻²⁷ à 10⁻²¹) ;
* les mutations des organes (section 16).

**Activités secondaires.** Une protéine catalyse aussi, faiblement, les réactions de sa famille : au-delà
de son rayon d'activité r, et jusqu'à r + 30 bits, son activité prolonge celle du bord du rayon et diminue de
moitié tous les 3 bits (de 5 × 10⁻³ à 10⁻⁵ pour les composants voisins). Une séquence au hasard n'en a
presque jamais. La sélection peut donc améliorer pas à pas une activité secondaire utile, comme le font les
enzymes réelles (promiscuité enzymatique).

**Gènes silencieux.** Un gène peut cesser d'être exprimé. Il n'a alors plus aucune activité, et ne coûte
que la copie de son ADN. Les coûts suivent Lynch et Marinov (2015), relativement au budget de la cellule :

* gène exprimé : 3 × 10⁻⁴ × V^-½ ;
* gène silencieux : 10⁻⁶ × V^-1 ;
* V : volume de la cellule, rapporté à celui d'une bactérie.

Aucune sélection ne s'exerce sur la séquence d'un gène silencieux : chaque bit s'y substitue au taux neutre
μ_b par génération. Une copie silencieuse explore ainsi l'espace des séquences, puis peut être réexprimée avec
une nouvelle fonction (scénario d'Ohno). Chez un microbe (Ne ≈ 10⁹), un gène silencieux coûte 10⁶ fois 1/Ne
et il est vite perdu. Chez un grand organisme (grandes cellules, Ne ≈ 10⁵), il est quasi neutre et peut
persister. C'est la **barrière de dérive** de Lynch : elle explique les génomes compacts des bactéries et
encombrés des grands eucaryotes.

**Lignées évaluées.** Ce sont les deux tiers des lignées qui produisent le plus de mutants (N × G × μ), plus
un tirage parmi les autres, en proportion de leur production de mutants. Une lignée tirée avec la
probabilité π compte pour 1/π : les lignées rares ne sont pas oubliées, et l'estimation de l'innovation totale
reste sans biais.

**Devenir d'une mutation** (`popgen.py`). Pour la mutation j de la lignée p dans la cellule c :

* l'avantage s = g_mutant / g_parent − 1 est calculé avec les ressources, les prédateurs et les proies de la
  cellule. Le mutant naît dans la lignée de son parent et doit l'y remplacer : c'est à lui qu'on le compare,
  avec la même formule (s = 0 pour un mutant identique). Là où le parent ne pousse pas, la référence est la
  croissance moyenne de la communauté ;
* deux tailles de population interviennent :
  * N, l'effectif réel de la lignée dans la cellule. C'est le nombre de mutants qui apparaissent (N × μ par
    génération), et un mutant avantagé s'établit localement avec π ≈ 2s (processus de branchement) ;
  * Ne, la taille efficace, qui fixe la force de la dérive (auto-stop génétique, structure, fluctuations).
    C'est une loi empirique, ajustée sur les estimations de Lynch et Conery (2003) et Lynch (2007) :
    Ne ≈ 5 × 10⁸ × (M / 10⁻¹⁵ kg)^(−0,27), sans dépasser N. Cela donne environ 5 × 10⁸ pour une bactérie,
    8 × 10⁷ pour un protiste, 6 × 10⁵ pour un invertébré de 0,1 g, 2 × 10⁴ pour un animal de 10 kg ;
* taux de substitution relatif au taux d'apparition, K/μ :
  * si la sélection voit la mutation (Ne s > 1) : N × π(s) (π de Kimura avec N) ;
  * sinon, la dérive décide : f(Ne s) = 2 Ne s / (1 − e^(−2 Ne s)). Cela vaut 1 pour une mutation neutre,
    et un peu moins de 1 pour une mutation légèrement nuisible, qui peut donc se fixer si son coût
    est inférieur à environ 1/Ne. Au-delà de quelques 1/Ne, elle ne se fixe presque plus (Kimura, Ohta) ;
* nombre attendu de substitutions pendant le pas : Λ = G × μ_j × K/μ (G : générations du pas) ;
* la mutation se produit avec la probabilité 1 − e^(−Λ).

**Franchir un col : le tunnel stochastique.** Un passage peut demander deux mutations dont la première,
seule, est neutre ou nuisible. Exemples : une ébauche d'organe qui ne sert qu'une fois agrandie, une copie
de gène qui ne sert qu'une fois modifiée. La première n'a pas besoin de se fixer. Ses porteurs, rares et voués à
disparaître, vivent en tout ≈ T générations-individus, et l'un d'eux peut recevoir la seconde mutation, qui
s'établit avec π₂ ≈ 2 s₂.

* **Taux** (Iwasa, Michor et Nowak 2004) : R = N μ₁ μ₂ π₂ T, avec T = 1 / max(|s₁|, √(μ₂ π₂), 1/Ne). Le terme
  √(μ₂ π₂) vaut pour une première mutation quasi neutre dans une grande population (Weissman et al. 2009) ;
  1/Ne borne la durée de vie d'une lignée neutre avant que la dérive ne l'efface.
* **Validation.** Une simulation de Wright-Fisher (2000 individus, trois génotypes) donne le même taux à 10 à
  25 % près, du col profond (s₁ = −5 %) au cas neutre (test `test_tunnel_stochastique_contre_wright_fisher`).
* **Toutes les sortes de mutations.** Six premières mutations neutres ou nuisibles (Ne s₁ ≤ 1, coût < 10 %)
  sont tirées par lignée et par manche, chacune comptée avec l'inverse de sa probabilité d'être tirée. La
  moitié des tirages suit μ₁ T, l'autre est uniforme (échantillonnage « défensif », Hesterberg 1995). Le
  taux d'une paire dépend aussi de μ₂ π₂, inconnu avant l'évaluation. Une première mutation peu probable,
  mais suivie d'une seconde très avantageuse, doit garder sa chance d'être examinée. Sinon, la saturation
  1 − e^(−λ) sous-estimerait son franchissement : un passage presque certain dans la population réelle ne
  serait vu que si l'échantillon le tirait.
* **Seconde mutation.** Pour chaque génome intermédiaire, on évalue toutes les mutations qui touchent le même
  élément (le même gène, organe ou trait, ou celui qu'il vient de créer), et un échantillon d'environ 24
  autres, chacune pondérée par l'inverse de sa probabilité d'être tirée. L'estimation reste sans biais pour
  toutes les sortes de mutations : traits, gènes, organes.
* **Enregistrement.** Une paire qui passe entre en compétition avec les mutations simples avantagées
  (interférence clonale). Le génome intermédiaire est gardé dans le registre des lignées, noté « porteurs
  rares », et la mutation suivante est marquée « col franchi ».

**Interférence clonale et dérive.** Parmi les mutations avantagées qui se produisent, simples ou paires,
seules les trois meilleures par lignée l'emportent : dans une grande population asexuée, le mutant le plus
avantageux gagne la course. Au plus une mutation quasi neutre par lignée et par manche remplace son génotype
parent : c'est la dérive génétique. Elle est tirée en proportion de son taux, et peut être légèrement nuisible.

* **Pas courts.** Un mutant fixé démarre avec environ 1/s individus et se répand par la dynamique.
* **Régime stable** (`step_stable`). Un balayage sélectif ne dure que quelques années : le mutant prend
  directement la place de son parent là où il est meilleur, puis l'écologie revient à l'équilibre (dispersion
  et compétition répétées). Les balayages s'enchaînent en **manches** : chaque manche dure le temps d'attente
  des mutations retenues (tiré dans une loi exponentielle de taux Λ / durée du pas) plus celui de leur
  balayage, ≈ 2 ln(N s) / s générations. On enchaîne les manches, jusqu'à 20, tant qu'il reste du temps dans le
  pas et qu'une mutation d'avantage s ≥ 1 % s'est fixée. Une enzyme peut ainsi être affinée bit après bit
  pendant un long pas, sans que la durée du pas fixe le nombre de mutations successives.

**Conséquence.** Les innovations dépendent maintenant de trois choses :

* la proximité des protéines dans l'espace des séquences, qui varie d'une planète à l'autre ;
* l'intérêt écologique du premier pas : une activité secondaire, même faible, s'améliore pas à pas si elle
  sert ;
* les cols : deux mutations dont la première, seule, n'aide pas.

Aucun passage n'est automatique : des innovations qui demandent plusieurs pas nuisibles d'affilée, ou une
séquence entièrement nouvelle, restent rares.

**Essais** (`outils/essai_cols.py`, résultats dans `docs/essais_cols/`, commentés dans `docs/reprise.md`).
Onze planètes ont évolué pendant 1 Ga dans le même environnement fixe (océan à 300 K, sources
hydrothermales ; six sans oxygène, cinq avec 21 % d'O2 imposés à 300 Ma). Seules leur biochimie et le hasard
diffèrent :

* la photosynthèse oxygénique apparaît sur une planète sur six (à 104 Ma), jamais sur les autres ;
* une adhésine faible (activité 0,03 à 0,16) apparaît sur cinq planètes sur onze ; deux d'entre elles
  forment des colonies de 1400 à 2400 cellules ;
* des organes naissent sur toutes (bouches, yeux, branchies, appendices), sans atteindre de stade fonctionnel
  en 1 Ga. Pour un prédateur de quelques dizaines de cellules, une bouche assez grande est pourtant
  avantageuse d'emblée (s ≈ +4 à +10 %, `outils/diag_organes.py`) : ce qui freine les organes est la rareté
  des prédateurs pluricellulaires et la petite taille des corps, plutôt qu'un col.

## 16. Organisation du vivant, individus et lignées (`genetics.body_plan`, `biosphere.py`, `individuals.py`, `lineage.py`)

### Le corps d'un organisme

Trois traits et un gène décrivent le corps :

* **taille des cellules** : rayon r = 0,5 µm × 10^(1,7 × trait), de 0,5 à 25 µm ;
* **programme de colonie** : nombre de divisions d après lesquelles les cellules filles restent attachées
  (jusqu'à 48, soit 3 × 10¹⁴ cellules). Sans **adhésine**, seules des grappes lâches tiennent (15 % de ces
  divisions, ≈ 2⁷ cellules au plus) : c'est ce qu'on observe chez les « levures flocons » obtenues en
  laboratoire en une seule mutation. Une adhésine active permet de grands corps ;
* **transport interne** (circulation, vaisseaux) : il n'existe que dans un corps de plus de mille cellules,
  et il coûte jusqu'à 15 % de l'énergie.

Masse = nombre de cellules × 1000 kg/m³ × 4/3 π r³ ; rayon du corps = r × n^⅓. Le temps de génération
suit la masse (t ≈ 1 an × (M / 1 kg)^¼).

### Ce qui limite la taille : la diffusion

Un corps de rayon R consomme ∝ R³ mais ne reçoit son substrat qu'à travers sa surface, par diffusion. Au-delà
de la longueur R_d = √(6 D C / q), son centre en manque. L'efficacité de chaque métabolisme est donc
multipliée par 1 / (1 + (R_eff / R_d)²), où :

* **D × C** se calcule pour chaque substance de chaque cellule du globe : loi de Henry dans l'eau
  (D ≈ 2 × 10⁻⁹ m²/s), air sur les terres (D ≈ 2 × 10⁻⁵ m²/s, C = p / RT, soit 10⁴ à 10⁵ fois mieux). Le
  substrat limitant est celui de la réaction : O2 pour la respiration aérobie, sulfate, fer ferrique, CO2 et
  nutriments pour la photosynthèse (les nutriments au centième du carbone, rapport de Redfield) ;
* **q**, la consommation par volume, vaut 10 mol/(m³·s) pour une bactérie et baisse avec la masse
  (loi de Kleiber, q ∝ M^-¼) ;
* **R_eff** est le plus grand du rayon d'une cellule et du rayon du corps divisé par 1 + 3000 × transport².

Avec 21 % d'O2, un animal sans circulation reste sous le millimètre ; avec 0,2 %, sous une centaine de
microns. **Le lien entre oxygène et grands animaux n'est pas imposé : il découle de la diffusion.** Sur une
planète dont l'océan regorge de sulfate, de grands organismes anaérobies sont possibles ; sur terre, l'air
facilite tout. Inversement, les petites cellules captent mieux les nutriments dilués : la diffusion
favorise aussi les petits.

Un grand corps se protège lui-même : il perd son eau moins vite (rapport surface / volume) et ses couches
externes font écran aux UV.

### Ce qui pousse à grandir : la prédation

La **phagocytose** est une protéine propre à chaque planète. Elle donne accès à deux ressources :

* la **matière organique en particules** (cellules mortes, débris : 30 % de la matière libérée), que nul ne
  peut avaler sans elle. C'est le premier pas, rentable même sans proie ;
* les **proies**. Un prédateur mange selon le rapport des masses L = log10(M_prédateur / M_proie), avec la
  préférence φ(L) = exp(−((L − 3) / 1,5)²) : un optimum vers 1000 fois plus léger (un protiste et une
  bactérie, un poisson et une crevette), rien au-delà de 10⁶, presque rien à taille égale.

Pour une proie j, la pression vaut P_j = Σ_i φ_ij w_i B_i, et la part mangée par génération vaut 1 − e^(−P_j).
Deux limites :

* une proie rare devient difficile à trouver (refuge, demi-saturation à 0,05) ;
* un prédateur rassasié chasse moins (au plus 50 % de sa biomasse gagnée par génération).

Le prédateur gagne ε fois ce qu'il mange. ε vaut 0,1 pour les seules briques de la proie (acides aminés,
lipides), et monte jusqu'à 0,4 selon le métabolisme qui la digère : la respiration aérobie rend bien mieux
que la fermentation.

Pour être chassé moins, il faut être plus gros que ce que mangent les prédateurs ; pour manger plus, il faut
être plus gros que ses proies. Grandes cellules, colonies et corps multicellulaires deviennent ainsi
avantageux sans qu'aucune règle ne les récompense. Un photosynthétiseur qui chasse aussi (mixotrophe) paie
un coût. Tout cela est évalué pour chaque mutant, dans sa cellule, face aux prédateurs et aux proies qui y vivent.

### Organisation et transitions

L'organisation d'une espèce est **décrite** d'après son corps : unicellulaire, grande cellule (≥ 5 µm),
cellule prédatrice, colonie (≥ 16 cellules), multicellulaire (≥ 1000 cellules), algue ou plante
(photosynthétique), animal (prédateur ≥ 10 mg), grand animal (prédateur ≥ 1 kg). Les transitions de la
section 14 sont la première fois qu'une de ces organisations dépasse 0,5 % de la biomasse.

### Forme du corps et organes (`morphology.py`)

Un organisme multicellulaire a une **forme** : un tronc ellipsoïdal (allongement de 1 à 20, aplatissement)
et une liste d'**organes** codés par des gènes. Chaque organe a :

* un **type** : œil, appendice, bouche, carapace, branchies ou lame photosynthétique ;
* une **place le long du corps** (0 = avant, là où l'animal se dirige ; 1 = arrière) et **autour du corps**
  (dos, flanc, ventre) ;
* une **taille relative** à la longueur du corps (de 0,1 % à 200 %) ;
* un **développement** (d'une tache sensible à un œil à lentille, d'un moignon à un membre articulé, d'une
  ouverture à une mâchoire à dents) ;
* une **puissance** (part de muscle, épaisseur), une **symétrie** (seul ou en paire) et une **répétition**
  le long du corps (organes en série, comme des segments).

Un organe ne peut pas être plus élaboré que le nombre de ses cellules ne le permet (10⁴ cellules pour le
stade le plus élaboré). Trois protéines propres à la planète le rendent fonctionnel : un **photorécepteur**
(parent des photosystèmes) pour voir, une **protéine contractile** (parente de la machinerie de la
phagocytose) pour les muscles, la **biominéralisation** pour les dents, les carapaces et les os. Un système
nerveux (trait) coordonne les organes élaborés ; il coûte jusqu'à 15 % de l'énergie.

**Rien n'est décrété utile : chaque fonction se calcule par la physique, à partir de la forme.**

| fonction | calcul |
|---|---|
| nage | puissance musculaire (50 W/kg) des appendices et de l'ondulation du tronc, contre la traînée (forme profilée ou non, régime visqueux des petits organismes : les cils l'emportent alors). Une nageoire compte selon sa taille, sa place (queue à l'arrière ; rames sur les flancs, en paire : seul sur un flanc, un appendice fait tourner l'animal) et ses muscles. L'ondulation du tronc pousse par une nageoire à l'arrière. Au plus 10 longueurs de corps par seconde |
| marche | seules des pattes sous le ventre portent le poids (gravité de la planète) ; résistance du tissu mou 10⁶ Pa, minéralisé 10⁸ Pa ; vitesse limitée par la longueur des pattes (nombre de Froude). Hors de l'eau, un corps mou de plus de quelques dizaines de grammes s'affaisse sans squelette |
| vue | diamètre de l'œil × 10^(1 + 3 × développement) × √lumière (de 10 à 10⁴ diamètres d'œil, du scénario de Nilsson et Pelger) ; vers l'avant pour chasser, sur les flancs et en paire pour surveiller ; au plus 30 m dans l'eau, 2 km dans l'air. Sans yeux : l'odorat et la perception des remous portent à 3 longueurs de corps |
| saisie | un appendice saisit s'il atteint la bouche : sa longueur doit dépasser la distance qui l'en sépare. Un bras de 1 cm à l'arrière d'un corps de 2 m ne sert à rien pour manger |
| morsure | la bouche fixe la taille maximale des proies (ouverture) ; développée et minéralisée, elle perce les carapaces. Sans bouche, on ne mange que ce que ses cellules englobent |
| protection | une carapace couvre une part du corps ; minéralisée, elle résiste aux morsures, mais elle pèse |
| respiration | des branchies multiplient la surface d'échange : la limite de diffusion recule |
| lumière | un gros corps photosynthétique s'ombrage lui-même (0,2 mm de tissu éclairé) ; des lames tournées vers la lumière (frondes, feuilles) augmentent la surface utile |

**La prédation devient une rencontre.** Pour un chasseur i et une proie j, la probabilité qu'une rencontre
finisse en capture est le produit de :

* la préférence de taille φ ;
* la poursuite : v_i² / (v_i² + (v_j × alerte_j)²), où l'alerte compare la portée de surveillance de la proie
  à la portée de chasse du chasseur ;
* la tenue : une proie de plus d'un centième de la masse du chasseur doit être saisie ;
* la morsure face à la carapace ;
* la bouche : la proie doit y entrer.

La fréquence des rencontres croît avec la vitesse et la portée de détection du chasseur, comparées à celles
d'un organisme de même taille qui n'aurait que des cils et l'odorat.

**Mutations d'organes.** Chaque bit fort de chaque champ peut muter (place, angle, taille, développement,
puissance), ainsi que la symétrie et la répétition. Un organe peut se perdre ou se dupliquer, et un nouvel
organe peut naître (0,2 % des mutations : une région de tissu qui se spécialise), avec une place, une taille
et une puissance tirées au hasard et un développement faible ; trois ébauches par type sont évaluées. Les noms des organes (« œil à lentille », « bras préhensile », « nageoire paire »,
« patte articulée », « queue ») sont donnés **après coup**, d'après leur forme et leur place.

Le rapport dessine les organismes marquants (bestiaire, de profil) et décrit leur corps. Ces dessins sont
schématiques : ils montrent la forme calculée (proportions, organes à leur place et à leur taille), pas une
anatomie détaillée.

### Individus

* **La première population, cellule par cellule.** La première cellule et ses descendantes sont simulées
  une à une. Chacune accumule de l'énergie, se divise quand elle a doublé (avec une variabilité de 20 %), et
  peut mourir : 3 % par génération par accident, beaucoup plus faute d'énergie. À chaque division, chaque
  fille reçoit Poisson(μ) **mutations tirées au hasard** : un bit quelconque d'un trait ou d'un gène, une
  duplication ou une perte de gène. Au-delà de 4000 cellules, la population passe au modèle par génotypes.
  Si elle s'éteint avant, la vie devra réapparaître par la chimie. Le récit suit une cellule et, à chaque
  division, l'une de ses filles.
* **Vies d'individus.** À chaque grande étape d'organisation, puis en fin de simulation, un individu est
  suivi de sa naissance à sa mort dans l'environnement du moment. On simule :
  * sa croissance, selon le modèle ontogénétique de West : dm/dt ∝ m^¾ (1 − (m/M)^¼) ;
  * ses déplacements : il dérive avec les vrais courants marins et nage au hasard selon son gène de
    dispersion ;
  * ses risques, par unité de temps :
    * la prédation, calculée avec les vrais prédateurs de sa région et de sa taille du moment ;
    * le milieu défavorable (température, dessèchement) ;
    * le vieillissement et les accidents ;
  * sa reproduction : une cellule se divise, un organisme multicellulaire se reproduit une fois adulte.

### Lignées

Chaque mutation qui s'établit crée une **lignée**. Le registre (`lignees.csv`) garde pour chacune :

* son parent, ses dates de naissance et de disparition, sa région et son espèce ;
* le nombre maximal d'individus qu'elle a atteint ;
* la mutation qui l'a créée : bit d'un trait (avec l'ancienne et la nouvelle valeur), affinage d'une
  protéine, gène remanié, duplication, transfert horizontal (avec l'espèce donneuse), naissance d'un gène,
  perte d'un gène.

On peut ainsi remonter l'**ascendance** de n'importe quel organisme jusqu'à la première cellule. Le rapport
donne celle des organismes les plus complexes et du plus abondant, avec leurs étapes majeures : une
fonction qui change de plus de 0,1, ou un plan du corps qui change.

**Ce que montre le rendu du vivant** (`Biosphere.life_summary`, `portraits.py`).
* **Dominance.** Une espèce domine par sa biomasse, celle de toutes ses souches réunies et pondérée par l'aire
  des cellules de la grille. Le rendu montre les six premières espèces.
* **Territoire.** Une cellule de la grille appartient à l'espèce dont la biomasse y est la plus forte parmi ces
  six. Elle est vide si la biomasse locale est inférieure au millionième du maximum.
* **Portrait.** Il est tiré du phénotype de la souche la plus abondante de l'espèce : rayon et nombre des
  cellules, allongement, aplatissement, phagocytose, nage, organes (type, place, taille, développement).
  C'est un dessin schématique ; seules les proportions et les organes viennent de la simulation. La couleur
  du cytoplasme indique la famille du métabolisme.

**Vues rapprochées** (`zooms.py`). La visionneuse dessine quatre échelles plus petites que le globe :
* **Site et molécules.** Ils montrent le réacteur prébiotique le plus avancé (`PrebioticWorld.summary`) :
  température, molécules grasses et seuil des vésicules, nombre de vésicules, réseau autocatalytique et ses
  catalyseurs, polymères les plus nombreux. Ce résumé ne tire aucun nombre aléatoire et ne change donc rien
  à la simulation.
* **Première cellule.** Elle montre ce qu'a enfermé la vésicule qui a donné la vie (`Simulation.first_cell`) :
  les catalyseurs de son réseau, puis ses polymères les plus nombreux.
* **Cellules.** Ce sont les espèces dominantes de `life_summary`, à une échelle linéaire. Une cellule typique
  y fait ~12 pixels, le plus grand organisme 80 au plus.

Le décor (positions, trajectoires, cellules en division) est tiré d'une graine fixe et animé par l'horloge de
l'écran. Les quantités, les tailles et les formes viennent de la simulation. Ces résumés sont enregistrés à
chaque image (`film.npz` : `chem`, et `life` pour la première cellule).

## 17. Fin de la planète

* **Engloutissement.** Il a lieu quand le rayon de la géante rouge dépasse le périhélie. Avant cela, les
  marées de l'étoile géante font spiraler la planète vers elle (k ∝ (R★/a)⁸).
* **Surchauffe.** Elle survient sur la branche des géantes : perte des océans puis de l'atmosphère,
  surface en fusion.
* **Survie autour d'une naine blanche.** La planète, désormais lointaine et gelée, est suivie 300 Ma de plus.
* **Supernova** (étoiles massives) : l'atmosphère est soufflée et la planète probablement éjectée.
* **Impact destructeur** : très improbable.

## 18. Limites assumées

* **Échelles.** Les cellules mesurent plusieurs centaines de kilomètres et les pas de temps de un à dix
  millions d'années. Les processus plus fins sont paramétrés.
* **Simulation en direct.** Son pas dépend de la vitesse de lecture : deux séances avec la même graine,
  regardées à des vitesses différentes, donnent deux histoires différentes. Ses points de reprise portent les
  pas d'origine du préréglage, pas ceux qu'a imposés la lecture : un passage recalculé en relecture n'y repart
  donc pas exactement de l'histoire vue en direct.
* **Vapeur d'impact.**
  * Ni vapeur de roche ni fonte de la surface : la surface est plafonnée à 1 300 K. Pas de CO2 libéré par les
    carbonates chauffés.
  * À la fin de la pluie, le climat reprend l'état qu'il avait avant l'impact. L'océan chaud (~150 °C) ne
    refroidit pas peu à peu. Sans cette reprise, le climat calculé au pas de l'impact, sur un fond de mer à
    sec, laissait un état froid, et le retour de l'océan faisait basculer la planète dans la glace (−35 °C au
    lieu de +11 °C dans l'essai).
  * Le modèle n'a pas de profondeur : sous le seuil de la zone éclairée, la vie est suspendue pendant la vapeur,
    au lieu de survivre en profondeur et de mourir en surface.
  * Pendant le pas de l'impact, le climat sans vapeur est calculé avec le fond des mers déjà à sec.
  * Les seuils d'emballement de la vapeur (limite en g^0,2, albédo 0,3) et du modèle de climat (limite en g^0,12)
    diffèrent un peu, comme à la fin de la naissance.
* **Saisons résolues.** La glace de mer et la neige suivent la moyenne de l'année écoulée, et non la saison : la
  banquise ne s'étend pas en hiver pour reculer en été. Une glace de mer thermodynamique (gel à −1,8 °C, épaisseur
  qui croît et fond selon le bilan d'énergie) le permettrait, mais il faudrait la caler à nouveau sur le climat
  annuel.
* **Suivi au ralenti.**
  * Sous un jour par pas, rien de plus n'apparaît : l'insolation est une moyenne journalière, et le cycle du
    jour et de la nuit n'est pas résolu.
  * Le relief, les continents et le volcanisme restent gelés pendant une tranche de 1 000 ans, puis avancent
    d'un coup au rattrapage. Le relief affiché change donc par sauts tous les 1 000 ans suivis, imperceptibles
    à cette échelle.
  * Entre 10 et 1 000 ans par pas, la vie est suivie au pas de dix ans des populations : c'est juste, mais
    plus lent que ne le demanderait la lecture.
  * En direct, on ne revient en arrière qu'à partir des clichés récents, ceux de l'avance en cours. Si l'on
    recule dans l'histoire déjà calculée, puis qu'on ralentit, on revoit les images calculées au pas d'alors,
    interpolées : le passé n'est pas recalculé, et l'histoire déjà vue reste celle qui est enregistrée. Le
    recalcul fin d'un passage passé se fait en relecture.
  * Le premier pas du suivi part d'un équilibre bien convergé, comme un épisode. Le climat du dernier pas
    géologique, moins convergé (`climate_iterations`), peut en différer de quelques dixièmes de degré à
    quelques degrés : on voit un petit saut au moment où l'on ralentit.
* **Passages recalculés.** Pendant la vie géologique, un passage recalculé au pas fin est une nouvelle
  réalisation de l'histoire. Les événements tirés au hasard n'y tombent pas aux mêmes instants qu'avec le pas
  d'origine : à la fin de la fenêtre, l'état diffère donc un peu de l'histoire enregistrée, et la visionneuse
  le signale quand elle y revient. La chimie prébiotique garde une faible dépendance au pas au-dessus de
  1 Ma : un nombre d'étapes de réacteur en n·Δt/5 + 1 et un essai de formation de vésicule par pas.
* **Naissance entre deux impacts.** Une fois l'océan formé et la vapeur condensée, la planète garde jusqu'au
  prochain impact la température atteinte, 110 à 125 °C sous ~100 bar de CO₂ selon les graines, et cela
  parfois pendant plusieurs millions d'années. Le lent retrait du CO₂ par l'altération des roches n'est
  calculé qu'à partir de la boucle principale.
* **Climat.** C'est un équilibre annuel, sans météo ni nuages explicites. L'atmosphère est grise et non
  radiative-convective. Le transport diffusif de la chaleur rend la bascule vers la boule de neige plus
  abrupte que dans les modèles 3D : sous le Soleil jeune, il faut 0,1 à 0,3 bar de CO2 pour rester tempéré
  (section 8). Les planètes de type terrestre y passent donc plus souvent par des glaciations globales.
* **Rotation.** Le freinage par la lune suit une loi empirique (P^2,5 croît linéairement avec le temps, à un
  rythme proportionnel à la masse de la lune), sans orbite lunaire ni dissipation dans les océans : une
  journée initiale de 5 h atteint ~29 h à 4,6 Ga, contre 24 h pour la Terre.
* **Océan.** Il est barotrope, à une couche, sans circulation thermohaline explicite.
* **Tectonique.** Les plaques sont rigides et mues par l'équilibre de leurs forces, mais la convection du
  manteau n'est représentée que par un champ de température de grande échelle sous la lithosphère, et non par
  une convection 3D. La vitesse moyenne des plaques vient du bilan de chaleur global (couche limite). La
  déformation interne des plaques (larges zones de montagnes, bassins) n'est pas calculée.
* **Génétique des populations.** Ne est une loi empirique en fonction de la masse, et non le résultat des
  balayages simulés. Le tunnel stochastique est évalué pour des paires de mutations seulement : les cols qui
  demandent trois mutations ou plus, dont aucune n'aide seule, ne passent que par des étapes quasi neutres
  successives (dérive), ou par une séquence nouvelle (naissance d'un gène, transfert horizontal). Dans les
  très grandes populations microbiennes (10²³ individus par cellule de la grille), un col de trois ou quatre
  pas serait pourtant franchi presque aussitôt. Les mutations sont échantillonnées : l'espérance du taux est
  juste, mais un passage très probable mal tiré peut attendre plusieurs pas.
  Les lignées trop rares (moins de 10⁻⁹ de la biomasse) sont élaguées, et 160 à 300 lignées au plus sont
  suivies : la réserve de variants à l'équilibre mutation-sélection n'est représentée que par le tunnel.
* **Vie.** La génétique et la chimie sont abstraites. Plusieurs valeurs sont des choix et non des mesures :
  rayons d'activité, coûts des protéines, pression de prédation, refuge des proies, rendement des
  particules. Elles fixent la vitesse des innovations. Les tendances (diffusion, fenêtres de taille,
  allométrie) sont physiques, mais leurs coefficients restent indicatifs.
* **Corps.** Un corps est un ellipsoïde portant des organes positionnés, mais sans développement
  embryonnaire ni anatomie interne détaillée (os, organes internes, tissus). Les fonctions des organes sont
  calculées par des lois physiques simples (traînée, résistance des matériaux, optique), avec des
  coefficients indicatifs. Les bits de poids faible des traits et des organes ne sont pas évalués comme
  mutations, car leur effet est négligeable.
