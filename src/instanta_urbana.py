from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from instanta_realista import Instanta
from instante_retea import haversine_km
from puncte_lansare import CRS_M, _osmium, zone_construite
from retea_realista import construieste_retea

RAD = Path(__file__).resolve().parent.parent
CACHE = RAD / "cache" / "instante"
CLIENTI_URBANI = RAD / "data" / "urban_customers.csv"
ORASE = {
    "bacau": (1, 4.0),
    "piatra": (94, 3.5),
}
TIPURI_LOCUIT = {"house", "apartments", "residential", "detached", "semidetached_house",
                 "terrace", "yes"}
DIST_MIN_M = 150.0


@lru_cache(maxsize=1)
def _cladiri():
    rand = []
    for p, g in _osmium(["w/building"], "cladiri", "polygon"):
        if p.get("building") in TIPURI_LOCUIT:
            c = g.centroid
            rand.append((c.y, c.x))
    return np.array(rand)


def _clienti(oras, n, seed, lat0, lon0, raza):
    if CLIENTI_URBANI.exists():
        df = pd.read_csv(CLIENTI_URBANI)
        x = df[(df.oras == oras) & (df.n == n) & (df.seed == seed)].sort_values("k")
        if len(x) == n:
            return x[["lat", "lon"]].to_numpy()
    C = _cladiri()
    C = C[haversine_km(lat0, lon0, C[:, 0], C[:, 1]) <= raza]
    pts = gpd.GeoSeries(gpd.points_from_xy(C[:, 1], C[:, 0]), crs=4326).to_crs(CRS_M)
    C = C[pts.within(zone_construite()).to_numpy()]
    rng = np.random.default_rng(seed)
    xy = gpd.GeoSeries(gpd.points_from_xy(C[:, 1], C[:, 0]), crs=4326).to_crs(CRS_M)
    xy = np.c_[xy.x, xy.y]
    ales = []
    for i in rng.permutation(len(C)):
        if all(np.hypot(*(xy[i] - xy[j])) >= DIST_MIN_M for j in ales):
            ales.append(i)
            if len(ales) == n:
                break
    assert len(ales) == n, f"doar {len(ales)} cladiri in {oras}"
    C = C[ales]
    nou = pd.DataFrame(dict(oras=oras, n=n, seed=seed, k=np.arange(n), lat=C[:, 0], lon=C[:, 1]))
    nou.to_csv(CLIENTI_URBANI, mode="a", header=not CLIENTI_URBANI.exists(), index=False)
    return C


def construieste(oras="bacau", n=60, seed=0, zona_km=3.0, factor_trafic=1.0, raze_cat=None,
                 eticheta_zone=None, t_servire_min=0.0):
    from zone_restrictie import Restrictii

    id_oras, raza = ORASE[oras]
    L = pd.read_csv(RAD / "data" / "localitati_noduri.csv").set_index("id")
    lat0, lon0, nod0 = L.lat[id_oras], L.lon[id_oras], int(L.nod_osm[id_oras])
    R = construieste_retea()

    C = _clienti(oras, n, seed, lat0, lon0, raza)

    nr = R.n_rutiere
    arbore = cKDTree(np.c_[np.asarray(R.lat[:nr]), np.asarray(R.lon[:nr])
                           * np.cos(np.radians(lat0))])
    _, idx_c = arbore.query(np.c_[C[:, 0], C[:, 1] * np.cos(np.radians(lat0))])

    assert not raze_cat or eticheta_zone, "raze_cat cere o eticheta pentru cache"
    Rz = Restrictii(raza_km=zona_km, raze_cat=raze_cat)
    P = R.puncte[R.puncte.sursa.isin(["parcare", "refugiu"])]
    P = P[haversine_km(lat0, lon0, P.lat.to_numpy(), P.lon.to_numpy()) <= raza + 1.0]
    P = P[~Rz.in_zona(P.lat.to_numpy(), P.lon.to_numpy())]

    lat = np.concatenate([[lat0], C[:, 0], P.lat.to_numpy()])
    lon = np.concatenate([[lon0], C[:, 1], P.lon.to_numpy()])
    idx_graf = np.array([R.poz[nod0], *idx_c, *P.idx.to_numpy()])
    sursa = ["depozit"] + ["client"] * n + P.sursa.tolist()

    nume = f"URB-{oras}-n{n}-s{seed}-{eticheta_zone or f'z{zona_km:g}'}"
    cale = CACHE / f"{nume}.npz"
    if cale.exists():
        z = np.load(cale)
        T, zbor_ok = z["T"], z["zbor_ok"]
    else:
        T = R.timpi(idx_graf, idx_graf)
        N = len(lat)
        i, j = np.triu_indices(N, 1)
        ok = Rz.zbor_permis(lat[i], lon[i], lat[j], lon[j])
        zbor_ok = np.eye(N, dtype=bool)
        zbor_ok[i, j] = zbor_ok[j, i] = ok
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cale, T=T, zbor_ok=zbor_ok)
    assert np.isfinite(T).all()
    T = T * factor_trafic
    if t_servire_min:
        T = T.copy()
        T[:, 1:n + 1] += t_servire_min
        T[np.arange(1, n + 1), np.arange(1, n + 1)] -= t_servire_min

    Dkm = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    cerere = np.round(np.random.default_rng(1000 + seed).uniform(0.0, 5.0, n), 2)
    nume += (f"-t{factor_trafic:g}" if factor_trafic != 1 else "") + \
        (f"-sv{t_servire_min:g}" if t_servire_min else "")
    return Instanta(nume, n,
                    [id_oras] + [None] * n, [oras] + [f"cladire {k}" for k in range(1, n + 1)],
                    cerere, lat, lon, sursa, ~Rz.in_zona(lat, lon), T, Dkm, zbor_ok,
                    dict(oras=oras, zona_km=zona_km, factor_trafic=factor_trafic, t_servire_min=t_servire_min,
                         idx_graf=idx_graf))


if __name__ == "__main__":
    for oras in ORASE:
        for z in (0.0, 3.0):
            I = construieste(oras, zona_km=z)
            ok = I.lansare_ok[1:I.n + 1]
            print(f"{I.nume}: {I.N - I.n - 1} parcari admise, clienti in zone {(~ok).sum()}, "
                  f"eligibili {(ok & (I.cerere <= 3)).sum()}, depozit admis {bool(I.lansare_ok[0])}, "
                  f"T median {np.median(I.T[:I.n + 1, :I.n + 1]):.1f} min")
