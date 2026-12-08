"""Grille latitude-longitude sur la sphère et opérateurs différentiels.

Les champs de surface sont des tableaux numpy de forme ``(nlat, nlon)`` ;
l'indice 0 en latitude est au pôle Sud. La longitude est périodique.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class SphericalGrid:
    def __init__(self, nlat: int, nlon: int):
        self.nlat = int(nlat)
        self.nlon = int(nlon)
        self.shape = (self.nlat, self.nlon)
        self.size = self.nlat * self.nlon
        self.dlat = np.pi / self.nlat
        self.dlon = 2.0 * np.pi / self.nlon
        self.lat = -0.5 * np.pi + (np.arange(self.nlat) + 0.5) * self.dlat
        self.lon = (np.arange(self.nlon) + 0.5) * self.dlon
        self.lat_deg = np.degrees(self.lat)
        self.lon_deg = np.degrees(self.lon)
        self.LAT, self.LON = np.meshgrid(self.lat, self.lon, indexing="ij")
        self.coslat = np.cos(self.lat)
        self.COSLAT = np.cos(self.LAT)
        self.xyz = np.stack([np.cos(self.LAT) * np.cos(self.LON),
                             np.cos(self.LAT) * np.sin(self.LON),
                             np.sin(self.LAT)], axis=-1)
        self.xyz_flat = self.xyz.reshape(-1, 3)
        # aire des cellules sur la sphère unité (somme = 4π)
        lat_s = self.lat - 0.5 * self.dlat
        lat_n = self.lat + 0.5 * self.dlat
        band = self.dlon * (np.sin(lat_n) - np.sin(lat_s))
        self.area_unit = np.repeat(band[:, None], self.nlon, axis=1)
        self.weights = self.area_unit / self.area_unit.sum()
        # cosinus aux interfaces méridiennes (pour la forme flux du laplacien)
        faces = -0.5 * np.pi + np.arange(self.nlat + 1) * self.dlat
        self.cos_faces = np.cos(faces)
        self.cos_faces[0] = 0.0
        self.cos_faces[-1] = 0.0

    # ------------------------------------------------------------------ indices
    def index_of(self, xyz: np.ndarray) -> np.ndarray:
        """Indice aplati de la cellule contenant chaque vecteur unitaire."""
        x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
        lat = np.arcsin(np.clip(z, -1.0, 1.0))
        lon = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        j = np.clip(((lat + 0.5 * np.pi) / self.dlat).astype(np.int64), 0, self.nlat - 1)
        i = np.clip((lon / self.dlon).astype(np.int64), 0, self.nlon - 1)
        return j * self.nlon + i

    def cell_of_latlon(self, lat_deg: float, lon_deg: float):
        j = int(np.clip((lat_deg + 90.0) / np.degrees(self.dlat), 0, self.nlat - 1))
        i = int(np.clip((lon_deg % 360.0) / np.degrees(self.dlon), 0, self.nlon - 1))
        return j, i

    # --------------------------------------------------------------- moyennes
    def mean(self, field: np.ndarray, mask: np.ndarray | None = None) -> float:
        w = self.weights if mask is None else self.weights * mask
        s = w.sum()
        if s <= 0:
            return float("nan")
        return float((field * w).sum() / s)

    def fraction(self, mask: np.ndarray) -> float:
        return float((self.weights * mask).sum())

    def area(self, radius: float) -> np.ndarray:
        return self.area_unit * radius ** 2

    # --------------------------------------------------------------- voisins
    @staticmethod
    def shift_north(f):
        """Valeur de la cellule voisine au nord (bord : recopie)."""
        return np.concatenate([f[1:], f[-1:]], axis=0)

    @staticmethod
    def shift_south(f):
        return np.concatenate([f[:1], f[:-1]], axis=0)

    @staticmethod
    def shift_east(f):
        return np.roll(f, -1, axis=-1)

    @staticmethod
    def shift_west(f):
        return np.roll(f, 1, axis=-1)

    def neighbor_mean(self, f):
        return 0.25 * (self.shift_north(f) + self.shift_south(f) +
                       self.shift_east(f) + self.shift_west(f))

    # ------------------------------------------------------------- opérateurs
    def laplacian(self, f: np.ndarray, min_cos: float = 0.0) -> np.ndarray:
        """Laplacien sur la sphère unité (forme conservative, flux nul aux pôles)."""
        dphi = self.dlat
        fn = self.shift_north(f)
        fs = self.shift_south(f)
        cn = self.cos_faces[1:][:, None]
        cs = self.cos_faces[:-1][:, None]
        c = np.maximum(self.coslat, 1e-6)[:, None]
        merid = (cn * (fn - f) - cs * (f - fs)) / (c * dphi ** 2)
        cz = np.maximum(self.coslat, max(min_cos, 1e-6))[:, None]
        zonal = (self.shift_east(f) - 2.0 * f + self.shift_west(f)) / ((cz * self.dlon) ** 2)
        return merid + zonal

    def gradient(self, f: np.ndarray, radius: float):
        """Gradient (d/dx vers l'est, d/dy vers le nord) en unités de f par mètre."""
        dx = radius * np.maximum(self.COSLAT, 1e-3) * self.dlon
        dy = radius * self.dlat
        gx = (self.shift_east(f) - self.shift_west(f)) / (2.0 * dx)
        gy = (self.shift_north(f) - self.shift_south(f)) / (2.0 * dy)
        gy[0] = (f[1] - f[0]) / dy
        gy[-1] = (f[-1] - f[-2]) / dy
        return gx, gy

    def smooth(self, f: np.ndarray, n: int = 1, alpha: float = 0.5) -> np.ndarray:
        g = f.astype(float, copy=True)
        for _ in range(n):
            g = (1 - alpha) * g + alpha * self.neighbor_mean(g)
        return g

    # ------------------------------------------------------------- topologie
    def distance_to(self, mask: np.ndarray, radius: float, max_iter: int | None = None) -> np.ndarray:
        """Distance approchée [m] (chemins sur la grille) à la cellule ``True`` la plus proche."""
        dx = radius * np.maximum(self.COSLAT, 0.05) * self.dlon
        dy = radius * self.dlat
        big = 1e30
        d = np.where(mask, 0.0, big)
        if not mask.any():
            return d
        n_iter = max_iter or (self.nlat + self.nlon)
        for _ in range(n_iter):
            cand = np.minimum.reduce([
                d,
                self.shift_east(d) + dx,
                self.shift_west(d) + dx,
                np.concatenate([d[1:], np.full((1, self.nlon), big)], axis=0) + dy,
                np.concatenate([np.full((1, self.nlon), big), d[:-1]], axis=0) + dy,
            ])
            if np.array_equal(cand, d):
                break
            d = cand
        return d

    def label_components(self, mask: np.ndarray):
        """Composantes connexes (4-voisinage, longitude périodique).

        Retourne (labels, tailles) ; labels = -1 hors masque."""
        nlat, nlon = self.shape
        labels = -np.ones(self.shape, dtype=np.int64)
        flat_mask = mask.ravel()
        flat_labels = labels.ravel()
        sizes = []
        current = 0
        for start in np.flatnonzero(flat_mask):
            if flat_labels[start] >= 0:
                continue
            q = deque([start])
            flat_labels[start] = current
            count = 0
            while q:
                k = q.popleft()
                count += 1
                j, i = divmod(k, nlon)
                for jj, ii in ((j, (i + 1) % nlon), (j, (i - 1) % nlon), (j + 1, i), (j - 1, i)):
                    if 0 <= jj < nlat:
                        kk = jj * nlon + ii
                        if flat_mask[kk] and flat_labels[kk] < 0:
                            flat_labels[kk] = current
                            q.append(kk)
            sizes.append(count)
            current += 1
        return labels, np.array(sizes, dtype=np.int64)

    def boundary_mask(self, labels: np.ndarray) -> np.ndarray:
        """Cellules dont un voisin (est ou nord) porte une étiquette différente."""
        b = labels != self.shift_east(labels)
        b |= labels != self.shift_north(labels)
        return b

    def dilate(self, mask: np.ndarray, n: int = 1) -> np.ndarray:
        m = mask.copy()
        for _ in range(n):
            m = m | self.shift_east(m) | self.shift_west(m) | self.shift_north(m) | self.shift_south(m)
        return m

    def random_field(self, rng: np.random.Generator, smooth_passes: int = 6, octaves: int = 4) -> np.ndarray:
        """Bruit lisse multi-échelles de moyenne nulle et d'écart-type 1."""
        total = np.zeros(self.shape)
        amp = 1.0
        for o in range(octaves):
            f = rng.standard_normal(self.shape)
            f = self.smooth(f, n=max(1, smooth_passes // (o + 1)))
            f /= f.std() + 1e-12
            total += amp * f
            amp *= 0.5
        total -= (total * self.weights).sum()
        return total / (total.std() + 1e-12)


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Matrice de rotation (formule de Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15 or abs(angle) < 1e-15:
        return np.eye(3)
    k = axis / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)
