"""Climat : modèle de bilan d'énergie (EBM) bidimensionnel sur la sphère.

Pour chaque cellule, à l'équilibre (le climat s'ajuste en ~1000 ans, bien
plus vite qu'un pas géologique) :

    Q (1 - α_p) - OLR(T) + D ∇²T + H_océan = 0

* Q : insolation moyenne annuelle selon la latitude, l'obliquité et
  l'excentricité (intégrée sur l'orbite) ;
* α_p : albédo planétaire = surface (océan, glace de mer, neige, sol nu,
  végétation) combinée aux nuages ; brume organique si CH4/CO2 élevé ;
* OLR = σT⁴ / (1 + ¾τ) : atmosphère grise, profondeur optique
  τ = τ_CO2(p) + τ_H2O(T) + τ_CH4 + τ_base. La vapeur d'eau suit
  Clausius-Clapeyron : la rétroaction vapeur produit naturellement un
  maximum d'OLR ≈ 290 W/m² → **emballement de l'effet de serre** si le flux
  absorbé le dépasse (limite de Simpson-Nakajima). La colonne de vapeur est
  bornée par l'eau disponible : une fois les océans vaporisés, la température
  se stabilise (atmosphère de vapeur de type « Vénus primitive ») ;
* D ∇²T : transport méridien de chaleur par l'atmosphère et l'océan, D croît
  avec la pression et diminue avec la vitesse de rotation ;
* H_océan : advection de chaleur par les courants de surface (gyres).

Résolution : itérations de Newton amorties, inversion approchée de
(B - D∇²) par directions alternées (solveur dense en latitude, FFT en
longitude), forme résiduelle → l'état stationnaire est exact.

Diagnostics : températures d'été/hiver (amplitude saisonnière selon la
continentalité), glace de mer, calottes, précipitations (cellules de Hadley,
déserts subtropicaux, rails des dépressions, continentalité, effet orographique).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (L_VAP, R_VAPOR, SIGMA_SB, OMEGA_EARTH, RHO_SEAWATER, CP_WATER, YEAR,
                        saturation_vapor_pressure)

ESAT_288 = float(saturation_vapor_pressure(288.0))
# réflexion par les nuages (fraction nuageuse × albédo des nuages), calée pour un albédo
# planétaire ≈ 0,3 (Terre) et ≈ 0,28 pour une planète entièrement océanique
CLOUD_ALBEDO = 0.33 * 0.55
CLOUD_WARM_EXTRA = 0.10


def annual_insolation(lat, obliquity_deg, ecc, S, n=96):
    """Insolation moyenne journalière (moyenne annuelle, max et min saisonniers) [W/m²]."""
    eps = np.radians(obliquity_deg)
    lam = (np.arange(n) + 0.5) * 2 * np.pi / n
    dec = np.arcsin(np.sin(eps) * np.sin(lam))[:, None]
    phi = lat[None, :]
    x = np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0)
    h0 = np.arccos(x)
    Q = S / np.pi * (h0 * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(h0))
    Q = np.maximum(Q, 0.0)
    f = 1.0 / np.sqrt(max(1.0 - ecc ** 2, 1e-6))
    return Q.mean(axis=0) * f, Q.max(axis=0) * f, Q.min(axis=0) * f


def seasonal_insolation(lat, obliquity_deg, ecc, S, t0, dt, n=8):
    """Insolation moyenne journalière sur une fraction d'année [t0, t0 + dt] (0 = équinoxe de printemps).

    La déclinaison du soleil suit la longitude orbitale ; la distance à l'étoile varie avec
    l'excentricité (périhélie placé au solstice d'hiver de l'hémisphère nord, comme sur Terre).
    """
    eps = np.radians(obliquity_deg)
    lam = 2 * np.pi * (t0 + (np.arange(n) + 0.5) * dt / n)
    dec = np.arcsin(np.sin(eps) * np.sin(lam))[:, None]
    phi = lat[None, :]
    x = np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0)
    h0 = np.arccos(x)
    Q = S / np.pi * (h0 * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(h0))
    # distance : (a/r)² = ((1 + e cos ν) / (1 − e²))², ν mesurée depuis le périhélie
    nu = (lam - 1.5 * np.pi)[:, None]
    dist2 = ((1.0 + ecc * np.cos(nu)) / max(1.0 - ecc ** 2, 1e-6)) ** 2
    return np.maximum(Q * dist2, 0.0).mean(axis=0)


def hadley_extent_deg(gravity, radius, rotation_period_h):
    """Extension de la cellule de Hadley (Held & Hou 1980), calée sur la Terre (~30°)."""
    omega = 2 * np.pi / (rotation_period_h * 3600.0)
    val = 5 * gravity * 15000.0 * (1.0 / 6.0) / (3 * omega ** 2 * radius ** 2)
    return float(np.clip(np.degrees(np.sqrt(val)) * 1.2, 10.0, 90.0))


HEAT_CAP_OCEAN = 2.1e8      # J/m²/K : couche de mélange océanique de 50 m
HEAT_CAP_LAND = 1.0e7       # J/m²/K : sol superficiel et colonne d'air


@dataclass
class ClimateState:
    T0: np.ndarray            # température « niveau de la mer » [K]
    T: np.ndarray             # température de surface (avec gradient d'altitude) [K]
    T_summer: np.ndarray
    T_winter: np.ndarray
    sea_ice: np.ndarray       # fraction 0..1
    snow: np.ndarray          # neige/glace permanente sur terre 0..1
    precip: np.ndarray        # m/an
    albedo: np.ndarray        # albédo planétaire local
    insolation: np.ndarray    # W/m² (moyenne annuelle, sommet de l'atmosphère)
    T_mean: float
    albedo_mean: float
    olr_mean: float
    asr_mean: float
    p_vapor: float            # bar
    liquid_fraction: float    # fraction de l'eau de surface sous forme liquide
    runaway: bool
    ice_fraction: float
    hadley_deg: float
    D: float
    iterations: int
    tau_mean: float
    sensitivity: float        # K par e-folding de pCO2 (estimation)


class Climate:
    def __init__(self, grid, radius, gravity):
        self.grid = grid
        self.R = radius
        self.g = gravity
        nlat = grid.nlat
        dphi = grid.dlat
        c = np.maximum(grid.coslat, 1e-6)
        self.cn = grid.cos_faces[1:] / (c * dphi ** 2)
        self.cs = grid.cos_faces[:-1] / (c * dphi ** 2)
        L = np.zeros((nlat, nlat))
        for j in range(nlat):
            L[j, j] = -(self.cn[j] + self.cs[j])
            if j + 1 < nlat:
                L[j, j + 1] = self.cn[j]
            if j - 1 >= 0:
                L[j, j - 1] = self.cs[j]
        self.Lphi = L
        k = np.fft.rfftfreq(grid.nlon, d=1.0 / grid.nlon)
        self.zonal_eig = (2 - 2 * np.cos(k * grid.dlon))[None, :] / ((np.maximum(grid.coslat, 1e-3)[:, None] * grid.dlon) ** 2)
        self.T0 = None
        self.T_run = None           # température moyenne sur l'année écoulée (saisons résolues)
        self.H_ocean = np.zeros(grid.shape)

    # ------------------------------------------------------------- physique
    @staticmethod
    def optical_depth(T, rh, p_co2, p_ch4, p_total, p_w_max):
        P = max(p_total, 0.01)
        fP = P ** 0.25
        tau_co2 = (0.049 * np.log1p(p_co2 / 1.7e-6) * fP + 0.6 * p_co2)
        es = saturation_vapor_pressure(T) / 1e5          # bar
        e_eff = np.minimum(es, p_w_max)
        # élargissement par la pression sèche seulement (la vapeur est déjà dans e_eff)
        P_dry = max(p_total - float(np.mean(e_eff)), 0.01)
        tau_h2o = 0.55 * (rh / 0.8) * (e_eff / (ESAT_288 / 1e5)) ** 0.45 * P_dry ** 0.25
        tau_ch4 = 0.015 * np.log1p(p_ch4 / 1e-6) * fP
        tau = tau_co2 + tau_h2o + tau_ch4 + 0.03
        dtau = np.where(es < p_w_max, tau_h2o * 0.45 * L_VAP / (R_VAPOR * T ** 2), 0.0)
        return tau, dtau

    def runaway_limit(self):
        """Limite de Simpson-Nakajima : flux sortant maximal d'une atmosphère saturée en vapeur."""
        return 282.0 * (self.g / 9.81) ** 0.12

    def olr(self, T, rh, p_co2, p_ch4, p_total, p_w_max):
        tau, dtau = self.optical_depth(T, rh, p_co2, p_ch4, p_total, p_w_max)
        den = 1.0 + 0.75 * tau
        F = SIGMA_SB * T ** 4 / den
        dF = 4 * SIGMA_SB * T ** 3 / den - SIGMA_SB * T ** 4 * 0.75 * dtau / den ** 2
        # Au-delà de ~330 K, une atmosphère au-dessus d'un océan devient opaque mais son
        # rayonnement sortant plafonne (≈ 282 W/m²) au lieu de diminuer : un emballement
        # n'a lieu que si le flux absorbé dépasse ce plafond.
        es = saturation_vapor_pressure(T) / 1e5
        if p_w_max > 0:
            P = max(p_total, 0.01)
            tau_dry = 0.049 * np.log1p(p_co2 / 1.7e-6) * P ** 0.25 + 0.6 * p_co2 + 0.03
            F_dry = SIGMA_SB * T ** 4 / (1.0 + 0.75 * tau_dry)
            F_floor = np.minimum(F_dry, self.runaway_limit())
            w = np.clip((T - 320.0) / 30.0, 0.0, 1.0) * (es < p_w_max)
            floor = w * F_floor
            use = floor > F
            dF_floor = np.where(F_dry < self.runaway_limit(), 4 * SIGMA_SB * T ** 3 / (1.0 + 0.75 * tau_dry), 0.0) * w
            F = np.where(use, floor, F)
            dF = np.where(use, dF_floor, dF)
        return F, dF, tau

    def _adi_solve(self, rhs, d):
        """Inverse approchée de (I - d∇²) appliquée à rhs (d : vecteur par latitude)."""
        M = np.eye(self.grid.nlat) - d[:, None] * self.Lphi
        X = np.linalg.solve(M, rhs)
        Xh = np.fft.rfft(X, axis=1)
        Xh /= (1.0 + d[:, None] * self.zonal_eig)
        return np.fft.irfft(Xh, n=self.grid.nlon, axis=1)

    def ocean_heat_transport(self, T0, u, v, ocean):
        """Convergence de chaleur par les courants de surface [W/m²] (schéma amont)."""
        g = self.grid
        dx = self.R * np.maximum(g.COSLAT, 0.05) * g.dlon
        dy = self.R * g.dlat
        Te, Tw, Tn, Ts = g.shift_east(T0), g.shift_west(T0), g.shift_north(T0), g.shift_south(T0)
        dTdx = np.where(u > 0, (T0 - Tw) / dx, (Te - T0) / dx)
        dTdy = np.where(v > 0, (T0 - Ts) / dy, (Tn - T0) / dy)
        H = -RHO_SEAWATER * CP_WATER * 60.0 * (u * dTdx + v * dTdy)
        return np.clip(H, -80.0, 80.0) * ocean

    # ------------------------------------------------------------------ solve
    def solve(self, *, S, obliquity, ecc, rotation_period_h, elevation, sea_level, ocean,
              vegetation, p_co2, p_ch4, p_total, p_w_max, water_factor, currents=None,
              dist_ocean=None, max_iter=120, tol=0.03, transient_dt_s=None,
              aerosol_albedo=0.0, season=None) -> ClimateState:
        """Climat d'équilibre, ou, avec ``transient_dt_s``, avance d'un pas de temps réel.

        En mode transitoire, la température suit C dT/dt = ASR − OLR + transport, avec la capacité
        calorifique de la couche de mélange océanique (50 m d'eau) ou du sol et de l'air sur les
        terres : l'océan répond en quelques années, les continents en quelques semaines.
        ``aerosol_albedo`` ajoute la réflexion des aérosols volcaniques stratosphériques.
        ``season`` = (début, durée) en fractions d'année : l'insolation est celle de cette période
        (saisons résolues) au lieu de la moyenne annuelle.

        Glace de mer et neige : leur paramétrisation est calée sur la température moyenne annuelle (avec une
        amplitude saisonnière sous-maille). Quand les saisons sont résolues, elle reçoit donc la moyenne glissante
        de la température sur l'année écoulée (``T_run``), et non la température du moment : appliquée à la
        température instantanée, elle laisserait l'océan liquide jusqu'à −5 °C en hiver et ferait fondre la glace
        en été ; le climat à saisons résolues dériverait alors loin de l'équilibre annuel (+13 °C en quinze ans
        sur une planète océan analogue à la Terre).
        """
        g = self.grid
        nlat, nlon = g.shape
        Qm, Qmax, Qmin = annual_insolation(g.lat, obliquity, ecc, S)
        dQ_ice = np.repeat((Qmax - Qmin)[:, None], nlon, axis=1)       # amplitude annuelle (glace et neige)
        if season is not None:
            # saisons résolues pas à pas : plus d'amplitude saisonnière sous-maille
            Qm = seasonal_insolation(g.lat, obliquity, ecc, S, season[0], season[1])
            Qmax = Qmin = Qm
        Q = np.repeat(Qm[:, None], nlon, axis=1)
        dQ = np.repeat((Qmax - Qmin)[:, None], nlon, axis=1)
        omega = 2 * np.pi / (rotation_period_h * 3600.0)
        land = ~ocean
        elev_above = np.clip(elevation - sea_level, 0.0, None) * land

        # humidité relative (colonne) : forte au-dessus de l'océan, décroît vers l'intérieur
        if dist_ocean is None:
            dist_ocean = np.zeros(g.shape)
        rh_local = np.where(ocean, 0.8, 0.8 * (0.3 + 0.7 * np.exp(-dist_ocean / 1.5e6)))
        rh = g.smooth(rh_local, n=3) * float(np.clip(water_factor, 0.0, 1.0))
        rh = np.maximum(rh, 0.0)

        # amplitude saisonnière : continentalité (océan lissé)
        oc_s = g.smooth(ocean.astype(float), n=2)
        B_season = 6.0 + 54.0 * oc_s

        if self.T0 is None or self.T0.shape != g.shape:
            self.T0 = np.full(g.shape, 288.0)
            self.T_run = None
        T0 = self.T0.copy()
        T_run = getattr(self, "T_run", None)
        if T_run is None or T_run.shape != g.shape:
            T_run = T0.copy()
        # poids de l'état du moment dans la moyenne sur l'année écoulée (1 sans saisons résolues)
        f_run = (float(min(transient_dt_s / YEAR, 1.0))
                 if (season is not None and transient_dt_s is not None) else 1.0)

        p_vap_guess = 0.0
        transient = transient_dt_s is not None
        if transient:
            T_old = T0.copy()
            # la banquise isole l'océan : sa surface a la faible inertie des terres
            ice0 = np.clip((268.0 - (T_run + (T_old - T_run) * f_run)) / 10.0, 0.0, 1.0)
            cap = np.where(ocean, HEAT_CAP_OCEAN * (1.0 - ice0) + HEAT_CAP_LAND * ice0, HEAT_CAP_LAND)
            cap_dt = cap / float(transient_dt_s)
            max_iter = max(max_iter, 80)
        hadley = hadley_extent_deg(self.g, self.R, rotation_period_h)
        H = self.H_ocean if currents is not None else np.zeros(g.shape)
        it = 0
        alpha_p = np.full(g.shape, 0.3)
        for it in range(1, max_iter + 1):
            Tmean = float((T0 * g.weights).sum())
            p_vap_guess = float(min(saturation_vapor_pressure(Tmean) / 1e5, p_w_max))
            P_eff = p_total + p_vap_guess
            D = float(np.clip(0.45 * P_eff ** 0.8 * (OMEGA_EARTH / omega) ** 0.6, 0.05, 40.0))
            T_ice = T0 if f_run >= 1.0 else T_run + (T0 - T_run) * f_run
            alpha_p, sea_ice, snow, Ts_sum, Tw = self._albedo(T_ice, elev_above, ocean, vegetation, dQ_ice,
                                                              B_season, p_co2, p_ch4, p_vap_guess, g)
            if aerosol_albedo:
                alpha_p = np.clip(alpha_p + aerosol_albedo, 0.0, 0.95)
            asr = Q * (1.0 - alpha_p)
            F, dF, tau = self.olr(T0, rh, p_co2, p_ch4, P_eff, p_w_max)
            if currents is not None and (it == 1 or it % 15 == 0):
                Hn = self.ocean_heat_transport(T0, currents[0], currents[1], ocean & (sea_ice < 0.5))
                H = 0.5 * H + 0.5 * np.nan_to_num(Hn)
            res = asr - F + H + D * g.laplacian(T0)
            b = np.maximum(dF, 0.5)
            if transient:
                # Euler implicite : C (T − T_old)/dt = flux net. L'équation est résolue par les mêmes
                # itérations amorties que l'équilibre, ce qui reste stable même quand les rétroactions
                # (vapeur d'eau, glace) rendent le climat presque instable.
                res = res - cap_dt * (T0 - T_old)
                b_row = (b + cap_dt).max(axis=1) + 3.0
                delta = self._adi_solve(res / b_row[:, None], D / b_row)
                delta = np.clip(delta, -4.0, 4.0)
                T0 = np.clip(T0 + delta, 30.0, 3000.0)
                if np.abs(delta).max() < tol:
                    break
                continue
            b_row = b.max(axis=1) + 3.0
            delta = self._adi_solve(res / b_row[:, None], D / b_row)
            # pas limité : évite de sauter d'un bassin d'attraction (glacé/chaud) à l'autre
            lim = 4.0 if it < 60 else 2.0
            delta = np.clip(delta, -lim, lim) if Tmean < 400 else np.clip(delta, -25.0, 25.0)
            T0 = np.clip(T0 + delta, 30.0, 3000.0)
            if np.abs(delta).max() < tol:
                break
        self.T0 = T0
        self.T_run = T0.copy() if f_run >= 1.0 else T_run + (T0 - T_run) * f_run
        self.H_ocean = H

        # diagnostics finaux
        Tmean0 = float((T0 * g.weights).sum())
        T = T0 - 0.0065 * elev_above
        A = dQ * (1 - alpha_p) / B_season
        T_summer = T + A / 2
        T_winter = T - A / 2
        p_vap = float(min(saturation_vapor_pressure(Tmean0) / 1e5, p_w_max))
        liquid = 0.0 if p_w_max <= 0 else max(0.0, 1.0 - p_vap / p_w_max)
        from .constants import boiling_point
        T_boil = float(boiling_point((p_total + p_vap) * 1e5))
        if Tmean0 > T_boil:
            liquid = 0.0
        asr_m = float((Q * (1 - alpha_p) * g.weights).sum())
        runaway = (p_w_max > 0) and (p_vap > 0.3 * p_w_max or (asr_m > 0.98 * self.runaway_limit()
                                                                 and Tmean0 > 340.0))
        precip = self._precip(T, Tmean0, ocean, dist_ocean, elevation, hadley, water_factor * liquid, T0)
        F, dF, tau = self.olr(T0, rh, p_co2, p_ch4, p_total + p_vap, p_w_max)
        ice_frac = float(((sea_ice * ocean + snow * land) * g.weights).sum())
        sens = self._sensitivity(Q, alpha_p, rh, p_co2, p_ch4, p_total + p_vap, p_w_max, Tmean0)
        return ClimateState(
            T0=T0, T=T, T_summer=T_summer, T_winter=T_winter, sea_ice=sea_ice * ocean,
            snow=snow * land, precip=precip, albedo=alpha_p, insolation=Q,
            T_mean=float((T * g.weights).sum()),
            albedo_mean=float((alpha_p * Q * g.weights).sum() / max((Q * g.weights).sum(), 1e-9)),
            olr_mean=float((F * g.weights).sum()), asr_mean=float((Q * (1 - alpha_p) * g.weights).sum()),
            p_vapor=p_vap, liquid_fraction=float(liquid), runaway=bool(runaway), ice_fraction=ice_frac,
            hadley_deg=hadley, D=D, iterations=it, tau_mean=float((tau * g.weights).sum()),
            sensitivity=sens)

    def _albedo(self, T0, elev_above, ocean, veg, dQ, B_season, p_co2, p_ch4, p_vap, g):
        T = T0 - 0.0065 * elev_above
        A = dQ * 0.7 / B_season
        Ts = T + A / 2
        Tw = T - A / 2
        lat = np.abs(g.LAT)
        a_ocean = 0.06 + 0.06 * (1 - np.cos(lat))
        sea_ice = np.clip((268.0 - T0) / 10.0, 0.0, 1.0)
        a_sea = a_ocean * (1 - sea_ice) + 0.50 * sea_ice
        perm = np.clip((273.5 - Ts) / 6.0, 0.0, 1.0)
        seasonal = 0.35 * np.clip((268.0 - Tw) / 10.0, 0.0, 1.0)
        snow = np.maximum(perm, seasonal)
        a_land = 0.27 - 0.13 * veg
        a_land = a_land * (1 - snow) + 0.70 * snow
        a_s = np.where(ocean, a_sea, a_land)
        # climats chauds et humides : plus de nuages bas réfléchissants (rétroaction négative
        # des nuages vue dans les modèles 3D, qui retarde la serre humide)
        ac = CLOUD_ALBEDO + CLOUD_WARM_EXTRA * np.clip((T0 - 295.0) / 40.0, 0.0, 1.0)
        alpha = ac + (1 - ac) ** 2 * a_s / (1 - ac * a_s)
        # brume organique (rapport CH4/CO2 élevé, type Titan / Archéen) : il faut aussi beaucoup
        # de méthane (≳ 1e-4 bar), sinon des traces de CH4 sous un CO2 épuisé suffiraient
        if p_co2 > 0:
            r = p_ch4 / p_co2
            alpha = alpha + 0.15 * np.clip((r - 0.1) / 0.5, 0.0, 1.0) * np.clip(p_ch4 / 3e-4, 0.0, 1.0)
        # atmosphère de vapeur épaisse : diffusion Rayleigh et nuages
        if p_vap > 1.0:
            alpha = np.maximum(alpha, 0.3 + 0.25 * (1 - np.exp(-p_vap / 30.0)))
        return np.clip(alpha, 0.05, 0.9), sea_ice, perm, Ts, Tw

    def _precip(self, T, Tmean, ocean, dist_ocean, elevation, hadley, water, T0):
        g = self.grid
        lat = g.lat_deg
        zonal = (T0 * g.COSLAT).sum(axis=1) / g.COSLAT.sum(axis=1)
        itcz = float(np.clip(lat[np.argmax(zonal)], -25, 25))
        p = (0.35 + 1.5 * np.exp(-((lat - itcz) / 9.0) ** 2)
             - 0.55 * np.exp(-((np.abs(lat) - hadley) / 9.0) ** 2)
             + 0.55 * np.exp(-((np.abs(lat) - (hadley + 22.0)) / 12.0) ** 2))
        p = np.clip(p * (0.4 + 0.6 * np.cos(np.radians(lat))), 0.05, None)
        base = 1.0 * np.exp(0.03 * (min(Tmean, 340.0) - 288.0)) * float(np.clip(water, 0, 1))
        P = np.repeat(p[:, None], g.nlon, axis=1) * base
        cont = 0.25 + 0.75 * np.exp(-dist_ocean / 1.2e6)
        P = np.where(ocean, P, P * cont)
        # effet orographique selon le sens des vents zonaux
        u = -np.cos(np.radians(lat) * 90.0 / max(hadley, 10.0))
        sign = np.sign(u)[:, None]
        e = np.maximum(elevation, 0.0)
        upwind = np.where(sign > 0, g.shift_west(e), g.shift_east(e))
        dx = self.R * np.maximum(g.COSLAT, 0.05) * g.dlon
        slope = (e - upwind) / dx
        P = P * np.where(ocean, 1.0, np.clip(1 + slope * 1500.0, 0.3, 2.5))
        P = np.where(T < 230, P * 0.2, P)
        return P

    def _sensitivity(self, Q, alpha_p, rh, p_co2, p_ch4, P, p_w_max, Tmean):
        """Sensibilité 0D : variation de T pour pCO2 × e (pour le cycle du carbone)."""
        g = self.grid
        asr = float((Q * (1 - alpha_p) * g.weights).sum())
        rh_m = float((rh * g.weights).sum())

        def solve0d(pc):
            T = Tmean
            for _ in range(40):
                F, dF, _ = self.olr(np.array([T]), rh_m, pc, p_ch4, P, p_w_max)
                step = (asr - F[0]) / max(dF[0], 0.3)
                T = float(np.clip(T + np.clip(step, -20, 20), 50, 3000))
            return T

        a = solve0d(max(p_co2, 1e-9))
        b = solve0d(max(p_co2, 1e-9) * np.e)
        return float(np.clip(b - a, 0.0, 30.0))
