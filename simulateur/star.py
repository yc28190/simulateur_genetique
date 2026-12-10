"""Évolution stellaire simplifiée (séquence principale -> géante -> naine blanche).

Modèle semi-analytique calibré sur le Soleil :

* séquence principale : luminosité croissante selon la loi de Gough (1981),
  ``L(τ) = L_ref / (1 + 0.4 (1 - τ/0.457))`` avec τ = t / t_MS ;
* durée de vie sur la séquence principale ``t_MS ≈ 10.9 Gyr · M^-2.5`` ;
* sous-géante, branche des géantes rouges (croissance quasi exponentielle de L
  jusqu'à ~2500 L☉ et R ∝ L^0.72), branche horizontale, branche asymptotique ;
* perte de masse de Reimers, puis superventi AGB jusqu'à la masse finale de
  naine blanche (relation masse initiale - masse finale) ;
* refroidissement de la naine blanche (loi de Mestel ~ t^-1.4) ;
* étoiles > 8 M☉ : supernova en fin de vie ;
* émission XUV : saturée (1e-3 L) pendant ~100 Myr puis décroissance ∝ t^-1.23.

Avant la séquence principale (étoile T Tauri), l'étoile se contracte et rayonne l'énergie gravitationnelle
libérée (Kelvin-Helmholtz). Le temps 0 est la naissance de l'étoile (ligne de naissance, rayon ~5 R☉ pour
1 M☉) ; la planète se forme pendant cette contraction.

* **piste de Hayashi** (étoile entièrement convective) : température de surface presque constante,
  T_H ≈ 4300 K × M^0,22 ; L = 4π R² σ T_H⁴ décroît avec R. Le viriel d'un polytrope n = 1,5 donne
  E = −(3/7) G M²/R, donc dR/dt = −(7/3) L R² / (G M²), et R ∝ t^(−1/3) aux temps longs (Hayashi 1961) ;
* **piste de Henyey** (cœur radiatif) : quand la luminosité radiative L_rad = L_ZAMS (R/R_ZAMS)^(−1/2)
  (opacité de Kramers) dépasse celle de la piste de Hayashi, l'étoile se contracte à luminosité presque
  constante vers la séquence principale ; polytrope n = 3, E = −(3/4) G M²/R ;
* la combustion du carbone 12 en azote 14 (cycle CN hors équilibre), qui ralentit la fin de la contraction,
  n'est pas calculée : un facteur ``HENYEY_BUDGET`` sur le budget d'énergie de la phase radiative la
  représente. Il est réglé pour que le Soleil atteigne la séquence principale vers 40 Ma, comme dans les
  modèles d'évolution détaillés (Iben 1965 ; Baraffe et al. 2015).

Les tables sont précalculées une fois puis interpolées.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASE_NAMES = {
    -1: "pré-séquence principale (T Tauri)",
    0: "séquence principale",
    1: "sous-géante",
    2: "géante rouge",
    3: "branche horizontale",
    4: "branche asymptotique",
    5: "naine blanche",
    6: "supernova",
}


T_HAYASHI_1 = 4300.0       # température de la piste de Hayashi d'une étoile de 1 M☉ [K]
R_BIRTH_1 = 5.0            # rayon sur la ligne de naissance d'une étoile de 1 M☉ [R☉]
HENYEY_BUDGET = 2.4        # budget d'énergie de la piste de Henyey (combustion du ¹²C) ; Soleil : ~40 Ma


def pre_main_sequence(M, L_zams, R_zams, n=600):
    """Contraction avant la séquence principale : (t [Myr], L [L☉], R [R☉]) de la naissance à la ZAMS."""
    from .constants import G as G_SI, L_SUN, M_SUN, R_SUN, SIGMA_SB
    T_H = T_HAYASHI_1 * M ** 0.22
    Mk = M * M_SUN
    GM2 = G_SI * Mk * Mk
    R = max(R_BIRTH_1 * M ** 0.5, 1.5 * R_zams) * R_SUN
    R_end = R_zams * R_SUN
    t = 0.0
    out_t, out_L, out_R = [], [], []
    # pas en rayon : la contraction ralentit, on avance par petites fractions de R
    while R > R_end * 1.0005:
        L_hay = 4 * np.pi * R * R * SIGMA_SB * T_H ** 4
        L_rad = L_zams * L_SUN * (R / R_end) ** -0.5
        if L_hay >= L_rad:                       # piste de Hayashi (convective)
            L, alpha = L_hay, 3.0 / 7.0
        else:                                    # piste de Henyey (radiative)
            L, alpha = L_rad, 0.75 * HENYEY_BUDGET
        out_t.append(t / 3.15576e13)
        out_L.append(L / L_SUN)
        out_R.append(R / R_SUN)
        dR = max(R - R_end, 1e-6 * R_end) / n * 6.0
        dR = min(dR, 0.01 * R)
        # dE = alpha G M² dR / R² rayonné à la luminosité L
        t += alpha * GM2 * dR / (R * R) / L
        R -= dR
    out_t.append(t / 3.15576e13)
    out_L.append(L_zams)
    out_R.append(R_zams)
    return np.array(out_t), np.array(out_L), np.array(out_R)


@dataclass
class StarState:
    time_myr: float
    luminosity: float      # L☉
    radius: float          # R☉
    mass: float            # M☉
    teff: float            # K
    xuv_fraction: float    # L_XUV / L_bol
    phase: int

    @property
    def phase_name(self) -> str:
        return PHASE_NAMES[self.phase]


class Star:
    def __init__(self, mass: float, rng: np.random.Generator | None = None):
        if mass <= 0.08:
            raise ValueError("Une étoile doit dépasser ~0.08 M☉")
        self.M0 = float(mass)
        jitter = 1.0 if rng is None else float(np.exp(rng.normal(0.0, 0.03)))
        self.t_ms = 10.9e3 * self.M0 ** -2.5 * jitter            # Myr (durée de la séquence principale)
        self.massive = self.M0 > 8.0
        self.t_zams = 0.0                                          # Myr (arrivée sur la séquence principale)
        self._build_tables()

    # --------------------------------------------------------------- relations
    def _l_ref(self, M):
        if M < 0.43:
            return 0.23 * M ** 2.3
        if M < 2.0:
            return M ** 4.0
        return 1.4 * M ** 3.5

    def _r_zams(self, M):
        return 0.89 * M ** 0.8 if M < 1.2 else 0.89 * 1.2 ** 0.8 * (M / 1.2) ** 0.57

    def _wd_mass(self, M):
        return min(1.35, 0.109 * M + 0.394)

    # ----------------------------------------------------------------- tables
    def _build_tables(self):
        M = self.M0
        tms = self.t_ms
        Lref = self._l_ref(M)
        R0 = self._r_zams(M)

        # Séquence principale
        tau = np.linspace(0.0, 1.0, 1500)
        t_list = [tau * tms]
        L_list = [Lref / (1.0 + 0.4 * (1.0 - tau / 0.457))]
        R_list = [R0 * (1.0 + 0.57 * tau ** 2)]
        ph_list = [np.zeros_like(tau, dtype=int)]
        L_tams = L_list[0][-1]
        R_tams = R_list[0][-1]

        if self.massive:
            # supergéante brève puis supernova
            x = np.linspace(0, 1, 200)[1:]
            t_list.append(tms * (1.0 + 0.1 * x))
            L_list.append(L_tams * (1.0 + 2.0 * x))
            R_list.append(R_tams * np.exp(np.log(500.0 / R_tams) * x))
            ph_list.append(np.full_like(x, 2, dtype=int))
            self.t_end = tms * 1.1
            self.t_wd = None
        else:
            # phases post-séquence principale (fractions de t_MS calibrées sur le Soleil)
            # La durée de la branche des géantes dépend du coeur dégénéré : pour les
            # étoiles massives, elle est relativement plus courte.
            f_sg, f_rgb, f_hb, f_agb = 0.07, 0.052, 0.010, 0.002
            if M > 2.2:
                f_rgb *= 0.3
            L_base = max(2.8 * L_tams, L_tams * 1.5)
            R_base = 1.8 * R_tams
            L_tip = 2500.0 if M < 2.2 else 2500.0 * (M / 2.2) ** 1.5
            L_agb = 5000.0 if M < 2.2 else 5000.0 * (M / 2.2) ** 1.5

            t0 = tms
            # sous-géante
            x = np.linspace(0, 1, 300)[1:]
            t_list.append(t0 + f_sg * tms * x)
            L_list.append(L_tams * (L_base / L_tams) ** x)
            R_list.append(R_tams * (R_base / R_tams) ** x)
            ph_list.append(np.full_like(x, 1, dtype=int))
            t0 += f_sg * tms
            # branche des géantes rouges : croissance lente puis explosive (x^4)
            x = np.linspace(0, 1, 1500)[1:]
            t_list.append(t0 + f_rgb * tms * x)
            Lr = L_base * (L_tip / L_base) ** (x ** 4)
            L_list.append(Lr)
            R_list.append(R_base * (Lr / L_base) ** 0.72)
            ph_list.append(np.full_like(x, 2, dtype=int))
            t0 += f_rgb * tms
            self.t_rgb_tip = t0
            R_tip = R_list[-1][-1]
            # flash de l'hélium -> branche horizontale
            x = np.linspace(0, 1, 200)[1:]
            t_list.append(t0 + f_hb * tms * x)
            L_hb, R_hb = 45.0 * max(1.0, M) ** 1.5, 11.0 * max(1.0, M) ** 0.5
            trans = np.clip(x / 0.05, 0, 1)
            L_list.append(np.exp((1 - trans) * np.log(L_tip) + trans * np.log(L_hb)))
            R_list.append(np.exp((1 - trans) * np.log(R_tip) + trans * np.log(R_hb)))
            ph_list.append(np.full_like(x, 3, dtype=int))
            t0 += f_hb * tms
            # branche asymptotique
            x = np.linspace(0, 1, 800)[1:]
            t_list.append(t0 + f_agb * tms * x)
            La = L_hb * (L_agb / L_hb) ** (x ** 2)
            L_list.append(La)
            R_list.append(R_hb * (La / L_hb) ** 0.70)
            ph_list.append(np.full_like(x, 4, dtype=int))
            t0 += f_agb * tms
            self.t_end = t0
            # naine blanche : nébuleuse planétaire puis refroidissement
            dt_wd = np.concatenate([np.linspace(1e-3, 1.0, 100), np.geomspace(1.0, 2.0e4, 300)[1:]])
            t_list.append(t0 + dt_wd)
            Lw = np.minimum(L_agb * np.exp(-dt_wd / 0.02), 1e3) + 0.05 * (np.maximum(dt_wd, 0.1) / 10.0) ** -1.4
            L_list.append(np.maximum(Lw, 1e-5))
            R_list.append(np.maximum(0.0126, R_list[-1][-1] * np.exp(-dt_wd / 0.01)))
            ph_list.append(np.full_like(dt_wd, 5, dtype=int))
            self.t_wd = t0

        t = np.concatenate(t_list)
        L = np.concatenate(L_list)
        R = np.concatenate(R_list)
        ph = np.concatenate(ph_list)

        # perte de masse : forme temporelle de Reimers (dM/dt ∝ L R / M), normalisée
        # pour que la branche des géantes emporte ~60 % de l'enveloppe (≈0.3 M☉
        # pour le Soleil), puis superventi AGB jusqu'à la masse de naine blanche.
        Mt = np.full_like(t, M)
        if not self.massive:
            M_wd = self._wd_mass(M)
            dt_yr = np.diff(t, prepend=t[0]) * 1e6
            rate = np.where(np.isin(ph, (1, 2, 3)), L * R / M * dt_yr, 0.0)
            cum = np.cumsum(rate)
            loss_rgb = 0.6 * (M - M_wd)
            if cum[-1] > 0:
                Mt = M - loss_rgb * cum / cum[-1]
            # AGB : décroissance jusqu'à la masse de naine blanche
            agb = ph == 4
            if agb.any():
                ta = t[agb]
                frac = (ta - ta[0]) / max(ta[-1] - ta[0], 1e-9)
                m_start = Mt[np.flatnonzero(agb)[0] - 1]
                Mt[agb] = m_start + (M_wd - m_start) * frac ** 3
            Mt[ph == 5] = M_wd
        # pré-séquence principale : la contraction précède tout le reste, qui est décalé d'autant
        tp, Lp, Rp = pre_main_sequence(M, float(L[0]), float(R[0]))
        tz = float(tp[-1])
        self.t_zams = tz
        t = np.concatenate([tp[:-1], t + tz])
        L = np.concatenate([Lp[:-1], L])
        R = np.concatenate([Rp[:-1], R])
        Mt = np.concatenate([np.full(len(tp) - 1, M), Mt])
        ph = np.concatenate([np.full(len(tp) - 1, -1, dtype=int), ph])
        self.t_end += tz
        if getattr(self, "t_rgb_tip", None) is not None:
            self.t_rgb_tip += tz
        if self.t_wd is not None:
            self.t_wd += tz
        self._t = t
        self._logL = np.log(L)
        self._logR = np.log(R)
        self._M = Mt
        self._ph = ph

    # ------------------------------------------------------------------ requête
    def state(self, t_myr: float) -> StarState:
        t = float(t_myr)
        if self.massive and t >= self.t_end:
            return StarState(t, 1e5, 1000.0, self.M0, 3500.0, 1e-3, 6)
        tt = min(max(t, 0.0), self._t[-1])
        L = float(np.exp(np.interp(tt, self._t, self._logL)))
        R = float(np.exp(np.interp(tt, self._t, self._logR)))
        Mm = float(np.interp(tt, self._t, self._M))
        k = int(np.clip(np.searchsorted(self._t, tt), 0, len(self._ph) - 1))
        ph = int(self._ph[k])
        teff = 5772.0 * (L / R ** 2) ** 0.25
        t_sat = self.t_zams + 100.0 * self.M0 ** -1.0
        if ph == -1:                 # étoile T Tauri : activité magnétique saturée (Pizzolato et al. 2003)
            xuv = 1e-3
        elif ph == 0:
            xuv = 1e-3 if tt < t_sat else 1e-3 * ((tt - self.t_zams) / (t_sat - self.t_zams)) ** -1.23
            xuv = max(xuv, 1e-7)
        elif ph in (1, 2, 3, 4):
            xuv = 1e-5
        else:
            xuv = 1e-2  # naine blanche chaude : surtout UV
        return StarState(t, L, R, Mm, teff, xuv, ph)

    def luminosity_rate(self, t_myr: float, h: float = 1.0) -> float:
        """|d ln L / dt| [1/Myr], pour adapter le pas de temps."""
        a = self.state(max(t_myr - h, 0.0)).luminosity
        b = self.state(t_myr + h).luminosity
        return abs(np.log(b / a)) / (2 * h)

    def describe(self) -> str:
        if self.massive:
            return (f"Étoile massive de {self.M0:.2f} M☉ : contraction de {self.t_zams:.2f} Myr, vie de "
                    f"{self.t_end:.0f} Myr puis supernova.")
        return (f"Étoile de {self.M0:.2f} M☉ : contraction jusqu'à {self.t_zams:.0f} Myr, "
                f"séquence principale {self.t_ms/1e3:.1f} Gyr, "
                f"géante rouge vers {self.t_rgb_tip/1e3:.2f} Gyr, naine blanche à {self.t_wd/1e3:.2f} Gyr.")
