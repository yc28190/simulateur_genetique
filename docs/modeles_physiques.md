# Modèles physiques, chimiques et biologiques

Ce document décrit ce que calcule chaque module, avec les équations utilisées, les ordres de grandeur de
calibration et les principales simplifications. Les références citées sont celles dont les relations ont été
reprises, souvent sous une forme simplifiée.

## 1. Vue d'ensemble

La simulation couple deux phases.

1. **Naissance** (`star.py`, `accretion.py`, `formation.py`) : l'étoile est tirée au sort (ou imposée), puis
   quelques dizaines d'embryons planétaires entrent en collision jusqu'à former une planète. Celle-ci
   se différencie et passe par un océan de magma.
2. **Vie de la planète** (`simulation.py`) : une boucle à pas de temps adaptatif couple, à chaque pas,
   l'étoile, l'orbite et la Lune, puis l'intérieur, la tectonique, les impacts, le niveau marin, le
   volcanisme, le climat, les courants, l'atmosphère, la chimie prébiotique et la biosphère.

| période | pas de temps |
|---|---|
| 300 premiers millions d'années | 1 Ma (2 Ma en préréglage `rapide`) |
| ensuite | 5 Ma (10 Ma en `rapide`) |
| épisode rapide après une perturbation (section 15) | de quelques jours à 10 ans, choisi automatiquement |
| phases rapides de l'étoile (géante) | réduit selon la vitesse de variation de la luminosité, jusqu'à 0,25 Ma |
| planète morte et figée | jusqu'à 25 à 50 Ma |

La simulation n'a **qu'une horloge**, dont le pas s'adapte à la situation (section 15). Elle s'arrête quand la
planète est détruite (avalée par l'étoile, pulvérisée ou soufflée par une supernova), 300 Ma après la formation
de la naine blanche, ou à la durée maximale demandée. Elle peut aussi être suspendue (Ctrl+C, `--duree-max`,
`--pas-max`), puis reprise exactement là où elle s'était arrêtée (`--continuer`).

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

## 4. Formation et océan de magma (`formation.py`)

* **Rayon.** On utilise la relation masse-rayon de Zeng et al. (2016) : R/R⊕ = (1,07 − 0,21 CMF)(M/M⊕)^(1/3,7).
* **Noyau.** La différenciation libère de l'énergie gravitationnelle, qui fixe les températures initiales du
  noyau et du manteau.
* **Océan de magma** (Hamano et al. 2013).
  * Si le flux stellaire absorbé reste sous la limite d'emballement, la vapeur se condense et le magma se
    solidifie en quelques millions d'années (type I).
  * Sinon, l'océan de magma persiste et l'eau s'échappe (type II).
* **Volatils.** L'eau, le carbone et l'azote sont répartis entre le manteau et la surface. L'état redox du
  manteau (ΔIW) est tiré au hasard, puis évolue avec l'oxydation.

## 5. Intérieur (`interior.py`)

Le modèle est une convection paramétrée à une couche (Stevenson et al. 1983 ; Schubert, Turcotte et Olson).

```
M_m c_m dT_m/dt = H(t) M_m + A_c q_c − A_s q_s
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
* **Vitesse des plaques.** Elle découle du flux : v ∝ (q / kΔT)², refroidissement d'un demi-espace.
* **Dynamo.** Elle existe si le flux au noyau dépasse le flux adiabatique, ou si une graine solide cristallise
  (convection compositionnelle). Sans dynamo, le vent stellaire érode l'atmosphère.

## 6. Tectonique des plaques (`tectonics.py`)

Chaque plaque est un corps rigide qui tourne autour d'un pôle d'Euler. Elle porte sa carte « de référence » :
épaisseur et âge de la croûte, nature continentale ou océanique, édifices volcaniques et rugosité. Une
cellule de la grille interroge chaque plaque, en lisant la carte de la plaque au point Qᵀx.

* **Aucune plaque** (divergence) : une dorsale crée de la croûte océanique neuve.
* **Deux plaques ou plus** (convergence) : la croûte océanique la plus vieille, donc la plus dense, plonge
  (subduction). Le continent, trop léger, s'empile : c'est la collision qui forme une chaîne de montagnes.
* **Arcs volcaniques.** La subduction épaissit la croûte des arcs, qui deviennent peu à peu de la croûte
  continentale. Les premiers continents naissent ainsi d'arcs insulaires.
* **Points chauds.** Fixes dans le manteau, ils tracent des chaînes d'îles.
* **Recyclage.** L'érosion de la base et la subduction des sédiments amincissent lentement les continents
  (0,006 km/Ma, modulé par l'érosion). La croûte trop amincie redevient océanique, ce qui maintient
  un équilibre entre continents et océans.
* **Érosion.** Pilotée par la pluie et la pente, elle diffuse le relief et dépose des sédiments sur les
  marges.
* **Altitude.** Elle résulte de l'isostasie : profondeur des fonds océaniques d ≈ 2,6 km + 0,345 √âge(Ma), et
  équilibre d'Airy pour les continents.
* **Fragmentation et fusion.** Les plaques se fragmentent (rifting, plus probable sous un supercontinent qui
  isole thermiquement le manteau) et les petites plaques fusionnent. Un supercontinent est détecté quand un
  seul continent porte plus de 75 % des terres.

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
* **Calibration.** Avec 280 ppm de CO2, une planète de type terrestre atteint 15 °C.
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

## 12. Chimie prébiotique (`prebiotic.py`)

C'est une « chimie artificielle » de polymères sur un alphabet {A, B}, analogue abstrait d'un monde à ARN.
Elle est simulée par tau-leaping dans des réacteurs placés sur de vrais sites de la planète :

* sources hydrothermales sous-marines ;
* mares volcaniques sur les terres émergées (cycles humide/sec) ;
* rivages exposés aux UV sous une atmosphère réductrice (type Miller-Urey).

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
**Premier génome.** Il est construit uniquement à partir des polymères enfermés (A = 0, B = 1). Aucun gène
d'enzyme n'est placé près de sa forme fonctionnelle : la première cellule ne sait ni capter la lumière, ni
utiliser l'hydrogène. Deux grandeurs viennent de son lieu de naissance, parce qu'elles y sont mesurées :

* son optimum thermique est la température de l'habitat où elle s'installe, le plus proche du site d'origine
  (pour une source, la source la plus active du voisinage) ;
* sa capacité à se nourrir des molécules organiques abiotiques est l'expression de son réseau, c'est-à-dire
  la part de la nourriture qu'il transforme.

Tout métabolisme efficace doit ensuite être découvert par mutation et sélection. Une protocellule peut donc
naître puis s'éteindre aussitôt, faute de métabolisme viable.

Selon les lois chimiques tirées et l'environnement, la vie apparaît donc vite, tard ou jamais.

## 13. Génétique (`genetics.py`)

Un génome compte 16 loci de 16 bits.

* **Gènes quantitatifs** : optimum et largeur thermiques, hétérotrophie, tolérance à l'O2, résistance à la
  dessiccation, protection UV, taille, dispersion, taux de mutation et efficacité nutritive. Leur valeur
  est décodée en code de Gray, de sorte qu'une mutation a un effet petit ou grand.
* **Gènes enzymatiques** : chimiolithotrophie, méthanogenèse, photosystèmes I et II, et oxydase de la
  respiration aérobie. L'activité vaut a = max(0, 1 − d/7)², où d est la distance de Hamming à un motif
  propre à la « biochimie » de la planète. Un gène aléatoire est inactif : la sélection doit le faire
  émerger mutation après mutation.
* **Homologies.** PS-II est proche de PS-I (6 bits d'écart) et l'oxydase est proche de PS-II (4 bits). La
  **duplication de gènes** (probabilité de 8 % par mutation) copie un gène enzymatique sur un autre locus, ce
  qui permet le recrutement de nouvelles fonctions. La photosynthèse oxygénique, qui exige deux
  photosystèmes, apparaît donc après l'anoxygénique. Cet ordre n'est pas imposé.

## 14. Biosphère, sélection naturelle et évolution (`biosphere.py`)

**Représentation.** Une matrice B[souche, cellule] donne la biomasse de chaque génotype dans chaque cellule.

**Ressources par cellule.**

| ressource | provenance | exploitée par |
|---|---|---|
| H2 | sources hydrothermales, H2 volcanique | chimiolithotrophes, méthanogènes |
| lumière × nutriments | insolation × remontées d'eau et apports des rivières ; sur terre, insolation × pluie | phototrophes |
| matière organique | autotrophes, et un peu de synthèse abiotique | hétérotrophes ; la respiration aérobie est bien plus efficace avec de l'O2 |

**Dynamique.**

* **Générations.** Un pas planétaire (1 à 10 Ma) est découpé en sous-pas biologiques : 1 Ma en `rapide`,
  0,5 Ma en `standard`, 0,25 Ma en `fin`. À chaque sous-pas : dispersion, compétition pour les ressources,
  puis apparition de mutants individuels. Même 0,25 Ma représente des millions de générations microbiennes :
  simuler chaque génération sur des milliards d'années est hors de portée.
* **Gain.** Chaque ressource R est partagée entre les souches selon gain_i = B_i e_i² R / Σ_j B_j e_j. La
  biomasse d'une cellule est donc limitée par ses ressources.
* **Efficacité.** L'efficacité e combine l'activité enzymatique et la tolérance locale : température
  (gaussienne autour de T_opt), UV, toxicité de l'O2, dessiccation sur les terres et coûts métaboliques de
  chaque fonction. La toxicité de l'O2 est calculée par cellule. Près des sources hydrothermales, les
  fluides réduits gardent des refuges anoxiques ; et partout sous le fond marin, quelques centimètres de
  sédiment restent anoxiques. Les anaérobes survivent ainsi à la Grande Oxydation. Les photosynthétiseurs
  oxygéniques, qui fabriquent l'O2 dans leurs propres cellules, sont en partie protégés contre lui. Une
  grande taille est coûteuse, sauf avec la respiration aérobie, qui la rend avantageuse.
* **Sélection naturelle.** C'est une dynamique de réplicateur : les génotypes les mieux adaptés localement
  remplacent les autres.
* **Dispersion et transport.** Les organismes se dispersent entre cellules voisines, selon leur gène de
  dispersion, et sont transportés par les courants marins.
* **Mutants individuels.** À chaque sous-pas, des mutants sont tirés (20 à 40 par Ma selon le préréglage,
  davantage si le taux de mutation moyen est élevé) :
  1. un parent est choisi en proportion de sa biomasse et de son propre taux de mutation, qui est un gène ;
  2. le mutant naît dans une cellule où vit son parent, tirée en proportion de la biomasse du parent ;
  3. son génome reçoit 1 + Poisson(0,5 + 3 × taux de mutation) bits inversés ; parfois, un gène d'enzyme
     est dupliqué (8 %) ou copié depuis une souche de la même cellule (transfert horizontal, 20 %) ;
  4. on calcule sa croissance par unité de biomasse dans cette cellule, face à la communauté qui y vit, et on
     la compare à celle de la communauté : c'est sa valeur sélective relative m ;
  5. un seul individu peut disparaître par malchance même s'il est meilleur. Sa lignée s'établit avec la
     probabilité d'un processus de branchement, 1 − q, où q = exp(−m (1 − q)) : environ 2s pour un petit
     avantage s (Haldane), 0 pour un désavantage. Un mutant neutre s'établit par dérive avec une probabilité
     de 2 %, ce qui permet de traverser les plateaux du paysage adaptatif ;
  6. s'il s'établit, il devient une souche de faible biomasse dans sa cellule. Sa propagation dans l'espèce
     et sur la planète découle ensuite de la compétition et de la dispersion.

  Les mutants testés ne sont qu'un échantillon : une vraie population produit à chaque génération toutes les
  mutations ponctuelles possibles. Environ un mutant tiré sur dix s'établit.
* **Spéciation.** Une souche fonde une nouvelle espèce quand elle s'écarte de 10 bits ou plus du fondateur de
  son espèce. La phylogénie complète est conservée et chaque espèce reçoit un nom latin généré.
* **Grandes transitions.** Elles sont détectées quand un phénotype atteint un seuil de biomasse : chimiotrophie,
  méthanogenèse, photosynthèses, respiration, cellules complexes, multicellularité, tapis terrestres,
  plantes, animaux et grands animaux. Les plus complexes exigent de l'oxygène.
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
au solstice d'hiver nord, comme sur Terre.

**Climat transitoire.** La température suit C dT/dt = flux absorbé − flux émis + transport. C vaut
2,1 × 10⁸ J/m²/K sur l'océan libre (couche de mélange de 50 m) et 10⁷ J/m²/K sur les terres et sur la
banquise, qui isole l'océan. L'océan libre répond en quelques années ; les continents et la glace en quelques
semaines. Chaque pas résout l'équation implicite par les mêmes itérations amorties que l'équilibre. Un
épisode part d'un équilibre bien convergé, avec des courants marins résolus avec soin et recalculés seulement
si les vents changent.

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

**Mutations** (`_mutate_neighbors`, tous régimes). Pour les lignées principales (au moins 0,5 % de la
biomasse, dix au plus), **toutes** les mutations possibles sont évaluées dans les cellules où elles vivent :
les 256 mutations ponctuelles, les 20 duplications de gènes d'enzymes, et le transfert horizontal de chaque
gène d'enzyme des voisines. Pour la mutation j de la souche p dans la cellule c :

* son avantage est s = g_mutant / ḡ − 1, calculé avec les ressources et la consommation réelles de la cellule ;
* sa probabilité de fixation est celle de Kimura, u = (1 − e^(−2s)) / (1 − e^(−2Ns)) ;
* le nombre attendu de fixations pendant le pas vaut Λ = N × G × μ_j × u, où μ_j est le taux de cette mutation
  par génération ;
* elle se fixe avec la probabilité 1 − e^(−Λ).

Parmi les mutants avantagés qui se fixent, seuls les trois meilleurs par lignée sont retenus : c'est
l'interférence clonale, où, dans une grande population asexuée, le mutant le plus avantageux gagne la course. Au
plus une mutation neutre par lignée et par pas remplace son génotype parent (dérive génétique).

* **Pas courts.** Un mutant fixé démarre avec environ 1/s individus et se répand par la dynamique.
* **Régime stable** (`step_stable`). Un balayage sélectif ne dure que quelques années : le mutant prend
  directement la place de son parent là où il est meilleur, puis l'écologie revient à l'équilibre (dispersion
  et compétition répétées).

**Conséquence importante.** Avec des populations de 10²⁵ microbes, toutes les mutations ponctuelles
apparaissent en permanence, et les innovations accessibles en une ou deux mutations surviennent en quelques
semaines à quelques années. Sur la planète de test, la méthanogenèse apparaît après trois semaines, et la
photosynthèse oxygénique après une dizaine d'années. C'est la limite du génome actuel : des gènes de 16 bits,
où une enzyme active n'est jamais qu'à quelques mutations de distance. Dans le vivant réel, l'espace des
séquences est immense et une nouvelle fonction est beaucoup plus difficile à trouver. L'étape suivante
prévue, des fonctions issues de la chimie propre à chaque planète, doit corriger cela.

## 16. Fin de la planète

* **Engloutissement.** Il a lieu quand le rayon de la géante rouge dépasse le périhélie. Avant cela, les
  marées de l'étoile géante font spiraler la planète vers elle (k ∝ (R★/a)⁸).
* **Surchauffe.** Elle survient sur la branche des géantes : perte des océans puis de l'atmosphère,
  surface en fusion.
* **Survie autour d'une naine blanche.** La planète, désormais lointaine et gelée, est suivie 300 Ma de plus.
* **Supernova** (étoiles massives) : l'atmosphère est soufflée et la planète probablement éjectée.
* **Impact destructeur** : très improbable.

## 17. Limites assumées

* **Échelles.** Les cellules mesurent plusieurs centaines de kilomètres et les pas de temps de un à dix
  millions d'années. Les processus plus fins sont paramétrés.
* **Climat.** C'est un équilibre annuel, sans météo ni nuages explicites. L'atmosphère est grise et non
  radiative-convective.
* **Océan.** Il est barotrope, à une couche, sans circulation thermohaline explicite.
* **Tectonique.** C'est une cinématique imposée par l'intérieur, et non une convection 3D.
* **Vie.** La génétique et la chimie sont abstraites. Les paramètres écologiques sont calibrés pour produire,
  sur une planète semblable à la Terre, des ordres de grandeur plausibles (apparition de la vie en quelques
  centaines de millions d'années, oxygénation en quelques milliards), mais sans aucune garantie.
