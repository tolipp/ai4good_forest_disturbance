"""Native ERA5/IFS grid assignment used by the hourly-weather experiment."""

import numpy as np

BUCKET = "openmeteo/data"


class Era5Grid:
    """Regular 0.25 deg grid, 721 x 1440, from (-90, -180). Arrays are (lat, lon, time);
    a cell is y * 1440 + x."""

    name = "era5"
    folder = "copernicus_era5"
    reach = 2  # search +-2 cells (+-0.5 deg) for land

    def candidates(self, lat: np.ndarray, lon: np.ndarray):
        """Yield (cell, cell_lat, cell_lon) for every grid point in a window around each sample."""
        y0 = np.round((lat + 90) / 0.25).astype(np.int64)
        x0 = np.round((lon + 180) / 0.25).astype(np.int64)
        for dy in range(-self.reach, self.reach + 1):
            for dx in range(-self.reach, self.reach + 1):
                y, x = np.clip(y0 + dy, 0, 720), (x0 + dx) % 1440
                yield y * 1440 + x, y * 0.25 - 90, x * 0.25 - 180


class IfsGrid:
    """ECMWF reduced Gaussian grid O1280: 2560 rings north to south, ring i holds 20 + 4i
    points (mirrored in the south), longitudes from 0 deg east. Arrays are (1, cell, time);
    a cell is the flat index over all rings."""

    name = "ifs"
    folder = "ecmwf_ifs"
    n = 1280
    reach = 6  # search +-6 rings and points (~+-50 km) for land

    def __init__(self) -> None:
        nodes, _ = np.polynomial.legendre.leggauss(2 * self.n)
        self.lats = np.degrees(np.arcsin(nodes))[::-1]
        half = 20 + 4 * np.arange(self.n)
        self.nx = np.concatenate([half, half[::-1]])
        self.offsets = np.concatenate([[0], np.cumsum(self.nx)[:-1]])

    def candidates(self, lat: np.ndarray, lon: np.ndarray):
        ring = np.abs(self.lats[None, :] - lat[:, None]).argmin(axis=1)
        for dy in range(-self.reach, self.reach + 1):
            y = np.clip(ring + dy, 0, 2 * self.n - 1)
            nx = self.nx[y]
            x0 = np.round((lon % 360) / 360 * nx).astype(np.int64)
            for dx in range(-self.reach, self.reach + 1):
                x = (x0 + dx) % nx
                yield self.offsets[y] + x, self.lats[y], (x * 360 / nx + 180) % 360 - 180


def nearest_land(grid, elevation: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Closest grid cell that is land, i.e. has an elevation (sea cells are -999).

    The plain nearest cell can be sea for samples near a coast, and a sea cell has no soil
    moisture and a maritime temperature and wind.
    """
    best = np.full(len(lat), -1)
    best_d = np.full(len(lat), np.inf)
    for cell, c_lat, c_lon in grid.candidates(lat, lon):
        d = haversine_km(lat, lon, c_lat, c_lon)
        d = np.where(elevation[cell] == -999, np.inf, d)
        better = d < best_d
        best[better], best_d[better] = cell[better], d[better]
    if np.isinf(best_d).any():
        raise SystemExit(f"{grid.name}: {np.isinf(best_d).sum()} samples have no land cell nearby")
    return best


def load_elevation(fs, grid) -> np.ndarray:
    """Model orography per cell, flat in the same order as the cell index; -999 = sea."""
    from omfiles import OmFileReader

    return OmFileReader.from_fsspec(fs, f"{BUCKET}/{grid.folder}/static/HSURF.om")[:].reshape(-1)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371 * np.arcsin(np.sqrt(a))
