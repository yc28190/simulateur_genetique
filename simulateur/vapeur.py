"""Atmosphère de vapeur laissée par un impact qui vaporise tout ou partie de l'océan.

Un gros impact dépose son énergie dans l'océan : une part (30 %, ``impacts.py``) le vaporise. Si la vapeur
dépasse ~1 bar, elle forme une atmosphère épaisse et chaude au-dessus d'un fond marin à sec. Cette atmosphère
rayonne vers l'espace au plus à la limite de Simpson-Nakajima (~282 W/m², car la vapeur saturée fixe la
température de la couche qui rayonne), moins ce qu'elle absorbe de l'étoile. Elle se refroidit d'abord jusqu'à
la saturation, puis se condense en pluie au rythme de ce qu'elle perd en rayonnant :

    dm/dt = (OLR − ASR) · A / L_vap

Pour un océan terrestre entier (1,4 × 10²¹ kg) sous le Soleil actuel, OLR − ASR ≈ 40 W/m², et la pluie dure
~4 500 ans ; sous le Soleil jeune, ~1 800 ans (Sleep et al. 1989, Nature 342 : « quelques milliers d'années »).
C'est la physique de la naissance (``birth.py`` : ``olr``, saturation, capacité de la croûte), appliquée à la
vapeur d'un impact. Quand il ne reste plus que 2 % de la vapeur, ou que la vapeur n'émet plus assez pour se
condenser, le reste revient à l'océan et le modèle de climat reprend la main (comme à la fin de la naissance).
"""
from __future__ import annotations

from .birth import C_CRUST, CP_VAPOR, olr, t_saturation
from .constants import L_VAP, YEAR

ALBEDO_STEAM = 0.3          # albédo d'une atmosphère de vapeur (nuages, diffusion), comme à la naissance
MIN_STEAM_PA = 1.0e5        # en dessous de ~1 bar, la vapeur ne domine pas : le climat ordinaire suffit
T_MAX_STEAM = 1300.0        # au-delà, la surface fondrait (non modélisé hors de la naissance) [K]
DONE_FRACTION = 0.02        # la phase s'achève quand il reste moins de 2 % de la vapeur
# Vaporiser la zone éclairée de l'océan (~200 m d'eau, 2 × 10⁵ kg/m²) stérilise sa surface (Sleep et al. 1989) ;
# en dessous, la vie des eaux plus profondes survit à une courte phase de vapeur (quelques années à un siècle)
PHOTIC_KG_M2 = 2.0e5


def absorbed_flux(S):
    """Flux de l'étoile absorbé par une atmosphère de vapeur [W/m²]."""
    return float(S) * (1.0 - ALBEDO_STEAM) / 4.0


class ImpactSteam:
    """Vapeur d'eau d'un impact : masse dans l'atmosphère [kg], température de surface [K]."""

    def __init__(self, W_kg, T_s, area, g, t_myr):
        self.W = float(W_kg)
        self.W0 = float(W_kg)
        self.T = float(min(T_s, T_MAX_STEAM))
        self.A = float(area)
        self.g = float(g)
        self.t_start = float(t_myr)
        self.done = False
        self.raining = False
        self.rain_kg_s = 0.0            # pluie pendant le dernier sous-pas [kg/s]
        self.elapsed_s = 0.0            # durée de la phase jusqu'ici [s]

    # ------------------------------------------------------------------ état
    def p_w(self):
        """Pression partielle de la vapeur [Pa]."""
        return self.W * self.g / self.A

    @property
    def p_bar(self):
        return self.p_w() / 1e5

    @property
    def sterilizing(self):
        """Assez de vapeur pour avoir vaporisé la zone éclairée de l'océan : la surface est stérilisée."""
        return self.W0 / self.A >= PHOTIC_KG_M2

    def heat_capacity(self):
        """Capacité thermique de la vapeur et de la croûte qui suit la surface [J/(m² K)]."""
        return self.W / self.A * CP_VAPOR + C_CRUST

    def add(self, W_kg, excess_J=0.0):
        """Vapeur d'un nouvel impact ; ``excess_J`` : énergie de l'impact au-delà de celle qui a vaporisé l'eau,
        qui chauffe la vapeur et la croûte."""
        self.W += float(W_kg)
        self.W0 = max(self.W0, self.W)
        self.T = max(self.T, t_saturation(self.p_w()))
        if excess_J > 0:
            self.T += excess_J / (self.A * self.heat_capacity())
        self.T = min(self.T, T_MAX_STEAM)
        self.done = False

    # ------------------------------------------------------------------ évolution
    def condensable(self, asr, p_c_pa=0.0):
        """La vapeur émet plus qu'elle n'absorbe : elle peut se refroidir et retomber en pluie. Sinon (quelques bar
        seulement, ou étoile trop brillante), elle est déjà à l'équilibre avec le climat ordinaire, qui la garde."""
        return olr(self.T, self.p_w(), self.g, p_c_pa) - asr > 0.0

    def remaining_s(self, asr, p_c_pa=0.0):
        """Durée restante estimée de la phase [s] : refroidissement jusqu'à la saturation, puis pluie."""
        p = self.p_w()
        F = olr(self.T, p, self.g, p_c_pa) - asr
        if F <= 0:
            return 0.0
        t_cool = max(self.T - t_saturation(p), 0.0) * self.heat_capacity() / F
        t_rain = max(self.W - DONE_FRACTION * self.W0, 0.0) * L_VAP / (F * self.A)
        return t_cool + t_rain

    def advance(self, dt_s, asr, p_c_pa=0.0):
        """Avance de ``dt_s`` secondes ; renvoie la masse d'eau condensée (rendue à l'océan) [kg]. À la fin de la
        phase (``done``), toute la vapeur restante est rendue."""
        left = float(dt_s)
        cond = 0.0
        self.raining = False
        guard = 0
        while left > 0.0 and not self.done and guard < 100000:
            guard += 1
            p = self.p_w()
            F = olr(self.T, p, self.g, p_c_pa) - asr
            T_sat = t_saturation(p)
            if F <= 0.0:
                # la vapeur n'émet plus assez pour se condenser : elle est à l'équilibre, le climat reprend la main
                self.done = True
                break
            if self.T > T_sat + 0.5:
                # refroidissement de la vapeur et de la croûte jusqu'à la saturation (au plus 10 K par sous-pas)
                rate = F / self.heat_capacity()
                d = min(left, max(10.0 / rate, 1e-3 * YEAR), (self.T - T_sat) / rate)
                self.T -= rate * d
                left -= d
                continue
            # pluie : la chaleur latente fixe la température à la saturation (au plus 2 % de la vapeur par sous-pas)
            self.raining = True
            rate = F * self.A / L_VAP
            self.rain_kg_s = rate
            d = min(left, max(0.02 * self.W0 / rate, 1e-3 * YEAR))
            dm = min(rate * d, self.W)
            self.W -= dm
            cond += dm
            left -= d
            if self.W <= DONE_FRACTION * self.W0:
                self.done = True
                break
            self.T = t_saturation(self.p_w())
        self.elapsed_s += float(dt_s) - max(left, 0.0)
        if self.done:
            cond += self.W
            self.W = 0.0
        return cond
