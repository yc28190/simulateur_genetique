"""Tectonique des plaques sur la sphère.

Chaque plaque est un corps rigide en rotation autour d'un pôle d'Euler. Elle
garde sa propre carte « de référence » (épaisseur de croûte, âge, nature
continentale ou océanique, édifices volcaniques, rugosité) et une rotation
cumulée Q. À chaque pas :

1. on fait tourner chaque plaque (Q ← R(ω dt) Q) ;
2. chaque cellule de la grille globale demande à chaque plaque si elle la
   recouvre (lecture de la carte de référence en Qᵀx) ;
3. **0 plaque** → divergence : une dorsale crée de la croûte océanique neuve ;
   **2 plaques ou plus** → convergence : la croûte océanique la plus vieille
   (la plus dense) plonge en subduction ; la croûte continentale, trop
   légère pour plonger, s'empile (collision, chaîne de montagnes) ;
4. la subduction nourrit des arcs volcaniques qui épaississent la croûte :
   les arcs insulaires deviennent peu à peu de la croûte continentale
   (c'est ainsi que naissent les premiers continents) ;
5. les points chauds, fixes dans le manteau, construisent des chaînes
   d'îles sur les plaques qui défilent au-dessus ;
6. l'érosion (pilotée par les précipitations) aplanit les reliefs et
   transporte des sédiments vers les marges.

L'altitude résulte de l'isostasie : relation âge-profondeur des fonds
océaniques (refroidissement de la lithosphère, d ≈ 2.6 km + 0.345 √âge) et
équilibre d'Airy pour la croûte continentale.

Les plaques se fragmentent (rifting) là où le manteau, isolé sous un grand
continent, s'est réchauffé (voir mantle.py), et fusionnent (petites plaques
absorbées, collisions continentales prolongées).

**Ce qui fait bouger les plaques** (mantle.py) : l'équilibre des moments des
forces sur chaque plaque — traction des panneaux plongeants aux fosses, poussée
des dorsales, frottement à la base et entraînement par le manteau, résistance
des collisions — donne son pôle d'Euler et sa vitesse angulaire. La vitesse
moyenne de toutes les plaques est celle que fixe le flux de chaleur du manteau
(interior.py). Seuls le découpage initial des plaques et la forme fine des
lignes de rupture sont tirés au hasard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import MYR, YEAR
from .grid import SphericalGrid, rotation_matrix, random_unit_vector
from .mantle import THETA_RIFT, Mantle, plate_rotations, rms_speed

FIELDS = ("thick", "birth", "cont", "rough", "volc", "felsic")
ARC_FLUX = 60.0            # magmatisme d'arc par km de fosse à 5 cm/an [km³/(km Ma)]
FELSIC_CONT = 10.0         # croûte felsique (moyenne de la cellule) qui fait une croûte continentale [km]
ARC_FELSIC = 0.5           # part du magma d'arc qui devient croûte felsique
FELSIC_BUOYANCY = 200.0    # résistance à la subduction par km de croûte felsique (en Ma d'âge équivalents)


class Plate:
    def __init__(self, pid: int, axis: np.ndarray, speed_factor: float, size: int):
        self.pid = pid
        self.axis = axis / np.linalg.norm(axis)
        self.speed_factor = speed_factor
        self.ang_speed = 0.0          # rad/Myr
        self.Q = np.eye(3)
        self.owned = np.zeros(size, dtype=bool)
        self.thick = np.zeros(size, dtype=np.float32)
        self.birth = np.zeros(size, dtype=np.float32)
        self.cont = np.zeros(size, dtype=bool)
        self.rough = np.zeros(size, dtype=np.float32)
        self.volc = np.zeros(size, dtype=np.float32)
        self.felsic = np.zeros(size, dtype=np.float32)

    def rotation_angle(self) -> float:
        c = (np.trace(self.Q) - 1.0) / 2.0
        return float(np.arccos(np.clip(c, -1.0, 1.0)))


@dataclass
class Hotspot:
    xyz: np.ndarray
    strength: float
    birth: float
    life: float


@dataclass
class TectonicReport:
    new_crust_cells: np.ndarray            # indices aplatis
    new_crust_area: float                  # m²
    subduction_cells: np.ndarray
    subducted_area: float                  # m²
    subducted_cont_arc_cells: np.ndarray
    arc_cells: np.ndarray
    collision_cells: np.ndarray
    hotspot_cells: list                    # (indice, force)
    lips: list = field(default_factory=list)   # (indice central, volume m³)
    rifts: list = field(default_factory=list)  # messages
    n_plates: int = 0


class Tectonics:
    REF_CONT_THICK = 35.0      # km
    OCEAN_BASE_THICK = 7.0
    RECYCLING = 0.006          # km/Myr : perte de croûte continentale (sédiments subduits)

    def __init__(self, grid: SphericalGrid, radius_m: float, rng: np.random.Generator,
                 t0: float, h_crust_km: float, n_plates: int = 12):
        self.grid = grid
        self.R = radius_m
        self.rng = rng
        C = grid.size
        self.area = grid.area(radius_m).ravel()
        self.thick = np.full(C, h_crust_km, dtype=np.float32)
        self.birth = (t0 - rng.uniform(0, 40, C)).astype(np.float32)
        self.cont = np.zeros(C, dtype=bool)
        self.rough = grid.random_field(rng, smooth_passes=2, octaves=4).ravel().astype(np.float32)
        self.volc = np.zeros(C, dtype=np.float32)
        self.felsic = np.zeros(C, dtype=np.float32)   # croûte felsique (légère, continentale) [km]
        self.plate_id = np.zeros(C, dtype=np.int32)
        self.plates: dict[int, Plate] = {}
        self.next_pid = 0
        self.hotspots: list[Hotspot] = []
        self.last_rebase = t0
        self.erosion_factor = np.ones(C)
        self.frozen = False
        self.collision_memory: dict = {}     # (pid, pid) -> cellules en collision (mémoire ~20 Myr)
        self.rift_pairs: dict = {}           # (pid, pid) -> date du rifting (pas de suture immédiate)
        self.mantle = Mantle(grid, radius_m)  # anomalie de température du manteau sous la lithosphère
        self.trenches: list = []             # (plaque qui plonge, cellule, âge) du dernier pas
        self.collision_cells = np.zeros(0, dtype=int)
        self._init_plates(n_plates)

    # ------------------------------------------------------------------ outils
    def _new_plate(self, axis=None, speed_factor=None) -> Plate:
        if axis is None:
            axis = random_unit_vector(self.rng)
        if speed_factor is None:
            speed_factor = float(self.rng.uniform(0.6, 1.4))
        p = Plate(self.next_pid, axis, speed_factor, self.grid.size)
        self.plates[p.pid] = p
        self.next_pid += 1
        return p

    def _init_plates(self, n):
        seeds = np.array([random_unit_vector(self.rng) for _ in range(n)])
        warp = self.grid.random_field(self.rng, smooth_passes=4, octaves=3).ravel() * 0.08
        warp2 = self.grid.random_field(self.rng, smooth_passes=4, octaves=3).ravel() * 0.08
        x = self.grid.xyz_flat + np.stack([warp, warp2, -warp], axis=1)
        d = x @ seeds.T
        weights = self.rng.uniform(0.85, 1.15, n)
        assign = np.argmax(d * weights[None, :], axis=1)
        for k in range(n):
            p = self._new_plate()
            self.plate_id[assign == k] = p.pid
        self.rebase()

    def rebase(self):
        """Réinitialise les cartes de référence des plaques sur la grille globale."""
        for pid, p in list(self.plates.items()):
            mask = self.plate_id == pid
            if not mask.any():
                del self.plates[pid]
                continue
            p.Q = np.eye(3)
            p.owned = mask.copy()
            p.thick = self.thick.copy()
            p.birth = self.birth.copy()
            p.cont = self.cont.copy()
            p.rough = self.rough.copy()
            p.volc = self.volc.copy()
            p.felsic = self.felsic.copy()

    def cont_volume(self) -> float:
        return float((self.area * self.thick * self.cont).sum())

    def plate_areas(self):
        return {pid: float(self.area[self.plate_id == pid].sum()) for pid in self.plates}

    # --------------------------------------------------------------- altitude
    def elevation(self, t: float) -> np.ndarray:
        """Altitude [m] par rapport au niveau de référence (crête de dorsale = -2.6 km)."""
        age = np.clip(t - self.birth, 0.0, None)
        depth = np.minimum(2600.0 + 345.0 * np.sqrt(age), 5800.0)
        dh = self.thick - self.OCEAN_BASE_THICK
        e_oc = -depth + dh * 1000.0 * 0.12 + self.volc * 600.0
        e_ct = 400.0 + (self.thick - self.REF_CONT_THICK) * 1000.0 * 0.15 + self.volc * 300.0
        amp = np.where(self.cont, 450.0, 200.0)
        e = np.where(self.cont, e_ct, e_oc) + self.rough * amp
        return e.reshape(self.grid.shape)

    # -------------------------------------------------------------------- pas
    def step(self, t: float, dt: float, plate_speed_cm_yr: float, h_new_km: float,
             regime: str, core_flux_rel: float = 1.0, arc_melt: float = 1.0) -> TectonicReport:
        grid = self.grid
        rng = self.rng
        C = grid.size
        self._h_new = h_new_km
        self._t_now = t
        prev_plate = self.plate_id.copy()
        vol_before = self.cont_volume()

        # mouvement des plaques : équilibre des moments des forces (mantle.py), vitesse moyenne fixée par le
        # flux de chaleur du manteau (couche limite, interior.py)
        pids = list(self.plates.keys())
        if regime == "stagnant" or plate_speed_cm_yr <= 0:
            for pid in pids:
                self.plates[pid].ang_speed = 0.0
        else:
            om = plate_rotations(grid, self.R, self.plate_id, pids, self.cont, self.birth, t, self.trenches,
                                 self.collision_cells, self.mantle.flow())
            v_rms = rms_speed(grid, self.R, self.plate_id, om)
            scale = (plate_speed_cm_yr * 1e-2 / YEAR) / max(v_rms, 1e-30) * MYR      # → rad/Ma
            for pid in pids:
                p = self.plates[pid]
                w = om.get(pid, np.zeros(3)) * scale
                # les forces changent avec la géométrie des plaques ; on lisse sur un pas (pas d'à-coups)
                w = 0.5 * (p.axis * p.ang_speed) + 0.5 * w
                speed = float(np.linalg.norm(w))
                if speed > 1e-12:
                    p.axis, p.ang_speed = w / speed, speed
                else:
                    p.ang_speed = 0.0
        for pid in pids:
            p = self.plates[pid]
            p.Q = rotation_matrix(p.axis, p.ang_speed * dt) @ p.Q

        # lecture de chaque plaque sur la grille globale
        P = len(pids)
        ref_idx = np.empty((P, C), dtype=np.int64)
        own = np.zeros((P, C), dtype=bool)
        for k, pid in enumerate(pids):
            p = self.plates[pid]
            src = grid.xyz_flat @ p.Q
            ref_idx[k] = grid.index_of(src)
            own[k] = p.owned[ref_idx[k]]
        claims = own.sum(axis=0)

        cand_thick = np.empty((P, C), dtype=np.float32)
        cand_birth = np.empty((P, C), dtype=np.float32)
        cand_cont = np.empty((P, C), dtype=bool)
        cand_rough = np.empty((P, C), dtype=np.float32)
        cand_volc = np.empty((P, C), dtype=np.float32)
        cand_fel = np.empty((P, C), dtype=np.float32)
        for k, pid in enumerate(pids):
            p = self.plates[pid]
            ri = ref_idx[k]
            cand_thick[k] = p.thick[ri]
            cand_birth[k] = p.birth[ri]
            cand_cont[k] = p.cont[ri]
            cand_rough[k] = p.rough[ri]
            cand_volc[k] = p.volc[ri]
            cand_fel[k] = p.felsic[ri]
        age = np.clip(t - cand_birth, 0, 4000)
        # la croûte continentale ne plonge pas ; parmi les croûtes océaniques, la plus
        # vieille (froide, dense) plonge, mais une croûte épaissie (arc, plateau) résiste
        score = np.where(cand_cont, 1e4 + cand_thick,
                         5000.0 - age + 15.0 * np.clip(cand_thick - 7.0, 0, None) + FELSIC_BUOYANCY * cand_fel)
        score = np.where(own, score, -np.inf)
        win = np.argmax(score, axis=0)
        cols = np.arange(C)
        claimed = claims > 0

        new_thick = cand_thick[win, cols]
        new_birth = cand_birth[win, cols]
        new_cont = cand_cont[win, cols]
        new_rough = cand_rough[win, cols]
        new_volc = cand_volc[win, cols]
        new_fel = cand_fel[win, cols]
        pid_arr = np.array(pids)
        new_pid = pid_arr[win]

        # convergence
        sub_mask = np.zeros(C, dtype=bool)
        coll_mask = np.zeros(C, dtype=bool)
        cont_over = np.zeros(C, dtype=bool)
        add_thick = np.zeros(C, dtype=np.float32)
        add_fel = np.zeros(C, dtype=np.float32)
        collision_pairs: dict = {}
        trenches: list = []
        multi = claims >= 2
        if multi.any():
            for k, pid in enumerate(pids):
                lose = multi & own[k] & (win != k)
                if not lose.any():
                    continue
                cells = np.flatnonzero(lose)
                lc = cand_cont[k, cells]
                # collision continentale : la croûte s'empile (conservation)
                cc = cells[lc]
                if cc.size:
                    add_thick[cc] += cand_thick[k, cc]
                    add_fel[cc] += cand_fel[k, cc]
                    coll_mask[cc] = True
                    for w, n in zip(*np.unique(win[cc], return_counts=True)):
                        key = (pids[int(w)], pid)
                        collision_pairs[key] = collision_pairs.get(key, 0) + int(n)
                # subduction océanique : la fosse tire la plaque qui plonge (mémoire pour le pas suivant)
                sc = cells[~lc]
                if sc.size:
                    sub_mask[sc] = True
                    ages_k = np.clip(t - cand_birth[k, sc], 0.0, None)
                    trenches.extend(zip([pid] * sc.size, sc.tolist(), ages_k.tolist()))
                self.plates[pid].owned[ref_idx[k, cells]] = False
        cont_over = sub_mask & new_cont
        new_thick = new_thick + add_thick
        new_fel = new_fel + add_fel
        new_cont = new_cont | (add_thick > 0)

        # divergence : nouvelle croûte océanique
        gap = ~claimed
        gap_cells = np.flatnonzero(gap)
        if gap_cells.size:
            gp = prev_plate[gap_cells]
            valid = np.isin(gp, pid_arr)
            # sinon : plaque majoritaire parmi les voisins revendiqués
            if (~valid).any():
                pid2d = np.where(claimed, new_pid, -1).reshape(grid.shape)
                cand = np.stack([grid.shift_east(pid2d), grid.shift_west(pid2d),
                                 grid.shift_north(pid2d), grid.shift_south(pid2d)]).reshape(4, -1)
                for c in gap_cells[~valid]:
                    opts = cand[:, c][cand[:, c] >= 0]
                    gp[np.searchsorted(gap_cells, c)] = opts[0] if opts.size else pid_arr[rng.integers(P)]
            new_pid[gap_cells] = gp
            new_thick[gap_cells] = h_new_km
            new_birth[gap_cells] = t
            new_cont[gap_cells] = False
            new_rough[gap_cells] = rng.standard_normal(gap_cells.size).astype(np.float32) * 0.8
            new_volc[gap_cells] = 0.0
            new_fel[gap_cells] = 0.0

        self.plate_id = new_pid.astype(np.int32)
        self.thick = new_thick.astype(np.float32)
        self.birth = new_birth.astype(np.float32)
        self.cont = new_cont
        self.rough = new_rough.astype(np.float32)
        self.volc = new_volc.astype(np.float32)
        self.felsic = new_fel.astype(np.float32)

        # correction de conservation de la croûte continentale (erreurs de rééchantillonnage)
        vol_after = self.cont_volume()
        if vol_after > 0 and vol_before > 0:
            ratio = np.clip(vol_before / max(vol_after, 1e-9), 0.9, 1.1)
            self.thick[self.cont] *= ratio

        # arcs volcaniques au-dessus des zones de subduction
        arc_mask = np.zeros(C, dtype=bool)
        if sub_mask.any() and regime != "stagnant":
            sub2d = sub_mask.reshape(grid.shape)
            near = grid.dilate(sub2d, 1).ravel()
            same_plate = np.zeros(C, dtype=bool)
            pid2d = self.plate_id.reshape(grid.shape)
            for sh in (grid.shift_east, grid.shift_west, grid.shift_north, grid.shift_south):
                neigh_sub = sh(sub2d).ravel()
                neigh_pid = sh(pid2d).ravel()
                same_plate |= neigh_sub & (neigh_pid == self.plate_id)
            arc_mask = (sub_mask | (near & same_plate))
            # magmatisme d'arc : ~60 km³ par km de fosse et par Ma à 5 cm/an (Clift et al. 2009 ; Reymer et
            # Schubert 1984), proportionnel à la vitesse de subduction, réparti sur la bande d'arc. C'est une
            # croûte andésitique, légère : elle s'ajoute à la croûte felsique.
            L_trench = self._convergent_length(sub2d, pid2d) / 1e3                         # km
            A_arc = float(self.area[arc_mask].sum()) / 1e6                                # km²
            rate = ARC_FLUX * (plate_speed_cm_yr / 5.0) * arc_melt * L_trench / max(A_arc, 1.0)   # km/Ma
            grow = arc_mask & (self.thick < 50.0)
            self.thick[grow] += rate * dt
            # la moitié du magma d'arc devient de la croûte felsique ; le reste forme une racine mafique dense
            # qui finit par se détacher (délamination)
            self.felsic[grow] += ARC_FELSIC * rate * dt
            self.volc[arc_mask & ~self.cont] += 0.05 * dt
            # érosion tectonique : la plaque plongeante rabote la marge continentale
            sub_cont = (sub_mask | (near & same_plate)) & self.cont
            self.thick[sub_cont] = np.maximum(self.thick[sub_cont] - 0.03 * dt * np.sqrt(max(plate_speed_cm_yr, 0.1) / 5.0), 10.0)

        self.trenches = trenches
        self.collision_cells = np.flatnonzero(coll_mask)

        # points chauds (panaches venus du noyau)
        hs_cells = self._update_hotspots(t, dt, core_flux_rel)

        # le manteau sous la lithosphère : isolé sous les continents, refroidi par les panneaux plongeants,
        # réchauffé par les panaches
        self.mantle.step(dt, self.cont, np.flatnonzero(sub_mask), hs_cells)
        for idx, strength in hs_cells:
            if self.cont[idx]:
                self.volc[idx] += 0.2 * strength * dt       # trapps / dômes continentaux
            else:
                self.volc[idx] += 1.0 * strength * dt       # volcan-bouclier océanique
                self.thick[idx] += 0.3 * strength * dt
            nb = self._neighbors(idx)
            self.volc[nb] += 0.25 * strength * dt
        np.minimum(self.volc, 12.0, out=self.volc)

        # grandes provinces magmatiques (LIP)
        lips = []
        p_lip = 1.0 - np.exp(-dt * 0.008 * min(core_flux_rel, 3.0))
        if rng.uniform() < p_lip:
            center = self._hot_point(rng)
            dots = grid.xyz_flat @ center
            region = dots > np.cos(np.radians(rng.uniform(5, 12)))
            vol = float(rng.uniform(0.5, 4.0) * 1e15)
            area = float(self.area[region].sum()) + 1.0
            self.thick[region] += vol / area / 1000.0
            self.volc[region & ~self.cont] += vol / area / 1000.0 * 0.5
            lips.append((int(grid.index_of(center[None, :])[0]), vol))

        # subsidence des édifices volcaniques océaniques (guyots)
        self.volc *= np.float32(np.exp(-dt / 60.0))
        self.volc[self.cont] *= np.float32(np.exp(-dt / 30.0))

        # maturation des arcs insulaires en croûte continentale : il faut ~12 km de
        # croûte retravaillée (felsique) au-delà de la croûte océanique normale
        newly = (~self.cont) & (self.felsic >= FELSIC_CONT)
        if newly.any():
            self.cont[newly] = True

        # érosion et étalement gravitaire
        self._erode(dt)

        self._pending_lips = []
        rifts = self._suture(collision_pairs, t, dt)
        rifts += self._reorganize(t, dt, plate_speed_cm_yr, regime)
        lips += self._pending_lips
        if rifts or max(p.rotation_angle() for p in self.plates.values()) > 2.5 * grid.dlat:
            self.rebase()
        else:
            self._write_back(ref_idx, pids)

        new_area = float(self.area[gap_cells].sum()) if gap_cells.size else 0.0
        sub_cells = np.flatnonzero(sub_mask)
        return TectonicReport(
            new_crust_cells=gap_cells,
            new_crust_area=new_area,
            subduction_cells=sub_cells,
            subducted_area=float(self.area[sub_cells].sum()),
            subducted_cont_arc_cells=np.flatnonzero(cont_over),
            arc_cells=np.flatnonzero(arc_mask),
            collision_cells=np.flatnonzero(coll_mask),
            hotspot_cells=hs_cells,
            lips=lips,
            rifts=rifts,
            n_plates=len(self.plates),
        )

    # ----------------------------------------------------------- sous-routines
    def _neighbors(self, idx):
        nlon = self.grid.nlon
        j, i = divmod(int(idx), nlon)
        out = [j * nlon + (i + 1) % nlon, j * nlon + (i - 1) % nlon]
        if j + 1 < self.grid.nlat:
            out.append((j + 1) * nlon + i)
        if j > 0:
            out.append((j - 1) * nlon + i)
        return np.array(out)

    def _write_back(self, ref_idx, pids):
        for k, pid in enumerate(pids):
            if pid not in self.plates:
                continue
            p = self.plates[pid]
            m = self.plate_id == pid
            ri = ref_idx[k][m]
            p.owned[ri] = True
            p.thick[ri] = self.thick[m]
            p.birth[ri] = self.birth[m]
            p.cont[ri] = self.cont[m]
            p.rough[ri] = self.rough[m]
            p.volc[ri] = self.volc[m]
            p.felsic[ri] = self.felsic[m]

    def _convergent_length(self, sub2d, pid2d) -> float:
        """Longueur des frontières de plaques convergentes [m] : segments entre deux plaques dont l'un des
        côtés vient d'être englouti (et non nombre de cellules englouties, que la grille grossière exagère)."""
        g = self.grid
        dx = self.R * np.maximum(g.COSLAT, 1e-3) * g.dlon
        dy = self.R * g.dlat
        L = 0.0
        for sh, w in ((g.shift_east, dy), (g.shift_north, dx)):
            other = sh(pid2d) != pid2d
            conv = other & (sub2d | sh(sub2d))
            if sh is g.shift_north:
                conv[-1] = False
            L += float((conv * w).sum())
        # une frontière tracée en escalier sur la grille est en moyenne 4/π fois plus longue que la vraie
        return L * np.pi / 4.0

    def _hot_point(self, rng):
        """Un lieu de naissance de panache : tiré parmi les régions où le manteau est le plus chaud
        (probabilité ∝ exp(θ / 30 K))."""
        th = self.mantle.theta.ravel()
        w = np.exp((th - th.max()) / 30.0) * self.area
        c = int(rng.choice(th.size, p=w / w.sum()))
        return self.grid.xyz_flat[c].copy()

    def _update_hotspots(self, t, dt, core_flux_rel):
        rng = self.rng
        self.hotspots = [h for h in self.hotspots if t - h.birth < h.life]
        target = int(np.clip(round(4 + 10 * core_flux_rel), 0, 30))
        if len(self.hotspots) < target and rng.uniform() < 1 - np.exp(-dt / 20.0):
            for _ in range(target - len(self.hotspots)):
                if rng.uniform() < 0.5:
                    self.hotspots.append(Hotspot(self._hot_point(rng), float(rng.lognormal(np.log(0.2), 0.6)),
                                                 t, float(rng.uniform(80, 300))))
        out = []
        for h in self.hotspots:
            idx = int(self.grid.index_of(h.xyz[None, :])[0])
            out.append((idx, h.strength))
        return out

    def _erode(self, dt):
        """Érosion et effondrement gravitaire des reliefs (conservatif).

        1. La croûte au-delà de 60 km s'effondre : l'excès est redistribué
           aux cellules continentales voisines (étalement des chaînes de collision).
        2. L'excès d'épaisseur au-dessus de 38 km diffuse (forme flux,
           pondérée par les aires) : les montagnes s'aplanissent et la matière
           s'étale vers les marges passives de la même plaque, qui deviennent
           continentales (croissance des continents en surface).
        3. Délamination des racines restant trop épaisses (> 80 km)."""
        grid = self.grid
        cont2d = self.cont.reshape(grid.shape)
        if not cont2d.any():
            return
        th = self.thick.reshape(grid.shape).astype(float)
        th_before = th.copy()
        area = self.area.reshape(grid.shape)
        shifts = (grid.shift_east, grid.shift_west, grid.shift_north, grid.shift_south)

        # 1. effondrement des surépaisseurs (vers les voisins continentaux)
        cmask = cont2d.astype(float)
        for _ in range(4):
            ex = np.clip(th - 60.0, 0.0, None) * cmask
            if not ex.any():
                break
            n_cont = sum(sh(cmask) for sh in shifts)
            give = 0.5 * ex * area * (n_cont > 0)
            th -= give / area
            share = np.where(n_cont > 0, give / np.maximum(n_cont, 1), 0.0)
            # chaque voisin continental reçoit une part égale du volume cédé
            for sh, inv in ((grid.shift_east, grid.shift_west), (grid.shift_west, grid.shift_east),
                            (grid.shift_north, grid.shift_south), (grid.shift_south, grid.shift_north)):
                th += cmask * sh(share * inv(cmask)) / area

        # 2. diffusion de l'excès > 38 km, forme flux
        ef = self.erosion_factor.reshape(grid.shape)
        kappa = 1.5e-4 * (0.3 + 0.7 * ef)          # [1/Myr] sur la sphère unité
        cz = np.maximum(grid.COSLAT, 0.3)
        d2x = (cz * grid.dlon) ** 2
        cosc = np.maximum(grid.coslat, 1e-6)[:, None]
        cn = grid.cos_faces[1:][:, None] / cosc / grid.dlat ** 2
        cs = grid.cos_faces[:-1][:, None] / cosc / grid.dlat ** 2
        nsub = int(np.ceil(float(kappa.max()) * dt / (0.2 * float(d2x.min()))))
        nsub = max(1, min(nsub, 40))
        h = dt / nsub
        cm = cont2d.astype(float)
        pid = self.plate_id.reshape(grid.shape)
        # faces actives : touchant un continent, à l'intérieur d'une même plaque
        # (marges passives ; on n'étale pas vers une plaque qui plonge)
        act = {}
        for name, sh in (("e", grid.shift_east), ("w", grid.shift_west),
                         ("n", grid.shift_north), ("s", grid.shift_south)):
            act[name] = np.maximum(cm, sh(cm)) * (sh(pid) == pid) * 0.5 * (kappa + sh(kappa))
        for _ in range(nsub):
            ex = np.clip(th - 38.0, 0.0, None)
            div = ((act["e"] * (grid.shift_east(ex) - ex) + act["w"] * (grid.shift_west(ex) - ex)) / d2x
                   + act["n"] * cn * (grid.shift_north(ex) - ex) + act["s"] * cs * (grid.shift_south(ex) - ex))
            th = th + h * div
        # les marges qui ont reçu assez de matériel deviennent continentales
        # la croûte felsique suit la matière qui s'étale : une cellule qui reçoit prend la composition de sa
        # voisine la plus felsique, une cellule qui perd garde la sienne
        fel = self.felsic.reshape(grid.shape).astype(float)
        phi = np.clip(fel / np.maximum(th_before, 1e-6), 0.0, 1.0)
        phi_nb = np.maximum.reduce([sh(phi) for sh in shifts])
        d = th - th_before
        fel = np.clip(fel + np.where(d > 0, d * np.maximum(phi, phi_nb), d * phi), 0.0, None)
        grown = (~cont2d) & (fel >= FELSIC_CONT) & grid.dilate(cont2d, 1)
        if grown.any():
            self.cont[grown.ravel()] = True

        # 3. délamination
        excess = np.clip(th - 80.0, 0.0, None)
        th -= excess * (1.0 - np.exp(-dt / 40.0))

        # 4. recyclage : l'érosion des continents produit des sédiments qui partent en
        #    subduction ; les marges trop amincies redeviennent de la croûte océanique.
        #    Avec la croissance par les arcs, cela donne un volume continental à l'équilibre.
        th_r = np.where(cont2d, th - self.RECYCLING * dt * (th / 35.0) * (0.3 + 0.7 * ef), th)
        fel = fel * np.where(th > 0, th_r / np.maximum(th, 1e-6), 1.0)
        th = th_r
        fel = np.minimum(fel, th)
        thin = cont2d & (fel < 0.5 * FELSIC_CONT)
        if thin.any():
            self.cont[thin.ravel()] = False
            self.birth[thin.ravel()] = np.float32(self._t_now)
        self.thick = th.ravel().astype(np.float32)
        self.felsic = fel.ravel().astype(np.float32)

    def _suture(self, pairs, t, dt):
        """Collision continentale prolongée : les deux plaques se soudent.

        La suture exige une collision soutenue (mémoire de ~20 Myr), n'a pas
        lieu entre deux plaques issues d'un rifting récent, et ne crée pas de
        plaque couvrant plus de 45 % de la planète."""
        msgs = []
        decay = np.exp(-dt / 20.0)
        mem = {k: v * decay for k, v in self.collision_memory.items() if v * decay > 0.5}
        for (pw, pl), n in pairs.items():
            key = (min(pw, pl), max(pw, pl))
            mem[key] = mem.get(key, 0.0) + n
        self.collision_memory = mem
        thresh = max(6.0, 0.004 * self.grid.size)
        total = float(self.area.sum())
        areas = None
        for key, n in sorted(mem.items(), key=lambda kv: -kv[1]):
            a, b = key
            if n < thresh or a not in self.plates or b not in self.plates:
                continue
            if t - self.rift_pairs.get(key, -1e9) < 150.0:
                continue
            if areas is None:
                areas = self.plate_areas()
            if (areas.get(a, 0) + areas.get(b, 0)) / total > 0.45:
                continue
            big, small = (a, b) if areas.get(a, 0) >= areas.get(b, 0) else (b, a)
            self.plate_id[self.plate_id == small] = big
            del self.plates[small]
            areas[big] = areas.get(big, 0) + areas.pop(small, 0)
            self.collision_memory.pop(key, None)
            msgs.append(("suture", big, small))
        return msgs

    def _reorganize(self, t, dt, speed, regime):
        """Rifting et fusion de plaques. Retourne une liste de messages."""
        rng = self.rng
        msgs = []
        self._t_now = t
        if regime == "stagnant":
            return msgs
        total = self.area.sum()
        areas = self.plate_areas()
        cont_total = float((self.area * self.cont).sum()) + 1.0
        target_n = int(np.clip(round(6 + 6 * np.sqrt(max(speed, 0.1) / 5.0)), 5, 16))
        n = len(self.plates)
        # fusion des plaques trop petites
        for pid, a in sorted(areas.items(), key=lambda kv: kv[1]):
            if len(self.plates) <= 3:
                break
            if a / total < 0.006 or (len(self.plates) > target_n + 3 and a / total < 0.03):
                m = (self.plate_id == pid).reshape(self.grid.shape)
                ring = self.grid.dilate(m, 1) & ~m
                neigh = self.plate_id.reshape(self.grid.shape)[ring]
                neigh = neigh[neigh != pid]
                if neigh.size == 0:
                    continue
                vals, counts = np.unique(neigh, return_counts=True)
                into = int(vals[np.argmax(counts)])
                self.plate_id[self.plate_id == pid] = into
                del self.plates[pid]
                msgs.append(("merge", pid, into))
        # rifting : une plaque se rompt au-dessus d'une remontée chaude du manteau (le plus souvent sous un
        # supercontinent qui l'a isolé), ou quand elle est démesurée (> 30 % de la planète)
        areas = self.plate_areas()
        th = self.mantle.theta.ravel()
        for pid, a in list(areas.items()):
            frac = a / total
            m = self.plate_id == pid
            if frac < 0.04 or not m.any():
                continue
            hot = float(th[m].max())
            if hot > THETA_RIFT or frac > 0.30:
                msg = self._split(pid, speed)
                if msg:
                    msgs.append(msg)
        return msgs

    def _split(self, pid, speed):
        """Rupture d'une plaque : la ligne de rift passe par le point le plus chaud du manteau sous elle,
        en travers de sa plus grande dimension ; seule sa forme fine est irrégulière (bruit)."""
        rng = self.rng
        grid = self.grid
        m = self.plate_id == pid
        pts = grid.xyz_flat[m]
        c = pts.sum(axis=0)
        if np.linalg.norm(c) < 1e-9:
            return None
        c /= np.linalg.norm(c)
        th = self.mantle.theta.ravel()
        hot = grid.xyz_flat[np.flatnonzero(m)[int(np.argmax(th[m]))]]
        # grand axe de la plaque (dans le plan tangent en son centre)
        d = pts - (pts @ c)[:, None] * c[None, :]
        w, vecs = np.linalg.eigh(d.T @ (d * self.area[m][:, None]))
        e1 = vecs[:, int(np.argmax(w))]
        n = e1 - (e1 @ hot) * hot
        if np.linalg.norm(n) < 1e-9:
            return None
        n /= np.linalg.norm(n)
        noise = grid.random_field(rng, smooth_passes=3, octaves=2).ravel() * 0.06
        side = (((grid.xyz_flat - hot[None, :]) @ n) + noise > 0) & m
        if side.sum() < 0.2 * m.sum() or side.sum() > 0.8 * m.sum():
            side = ((grid.xyz_flat @ (e1 - (e1 @ c) * c)) + noise > 0) & m      # à défaut, par le centre
            if side.sum() < 0.2 * m.sum() or side.sum() > 0.8 * m.sum():
                return None
        old = self.plates[pid]
        new = self._new_plate(axis=old.axis.copy(), speed_factor=1.0)
        new.ang_speed = old.ang_speed            # les forces donneront dès le pas suivant leurs mouvements
        # la remontée sous le rift se vide en partie : fusion par décompression, épanchements basaltiques
        # (grande province magmatique, comme celle qui accompagna l'ouverture de l'Atlantique)
        near = (grid.xyz_flat @ hot) > np.cos(np.radians(15.0))
        theta_peak = float(th[m].max())
        vol = 2.0e15 * max(theta_peak, 0.0) / THETA_RIFT
        region = (grid.xyz_flat @ hot) > np.cos(np.radians(8.0))
        area = float(self.area[region].sum()) + 1.0
        self.thick[region] += vol / area / 1000.0
        self.volc[region & ~self.cont] += vol / area / 1000.0 * 0.5
        self._pending_lips.append((int(grid.index_of(hot[None, :])[0]), vol))
        self.mantle.theta.ravel()[near] *= 0.5
        self.plate_id[side] = new.pid
        self.rift_pairs[(min(pid, new.pid), max(pid, new.pid))] = self._t_now
        split_cont = float((self.area * self.cont * side).sum())
        rest_cont = float((self.area * self.cont * (m & ~side)).sum())
        return ("rift", pid, new.pid, split_cont, rest_cont)
