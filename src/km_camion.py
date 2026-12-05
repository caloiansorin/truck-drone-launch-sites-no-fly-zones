import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

RAD = Path(__file__).resolve().parent.parent
IESIRE = RAD / "results" / "km_camion.csv"


def sarcini():
    reg = [("regional", sc, "", cfg, seed, 3000) for sc in ("fara", "r3")
           for cfg in ("clienti", "parcari", "toate") for seed in range(3)]
    urb = [("urban", sc, oras, "parcari", seed, 2000) for oras in ("bacau", "piatra")
           for sc in ("fara", "r3", "aviatie") for seed in range(5)]
    return reg + urb


def km_ruta(R, I, noduri):
    g = I.info["idx_graf"]
    return sum(R.km_drum(int(g[u]), int(g[v])) for u, v in zip(noduri, noduri[1:]))


def lucreaza(t):
    nivel, sc, oras, cfg, seed, it = t
    r = dict(nivel=nivel, scenariu=sc, oras=oras, config=cfg, seed=seed, iteratii=it)
    try:
        from euristica import Euristica
        from parametri_operationali import BAZA_REALIST as op
        from politica import _instanta
        from retea_realista import construieste_retea
        from split_dp import ils_split, ordine_din_solutie
        R = construieste_retea()
        I0, tur = _instanta(nivel, sc, oras, seed if nivel == "urban" else 0, 1.0,
                            3.0 if nivel == "urban" else 0.0)
        I = I0.restrange(cfg)
        eu = Euristica(I, op)
        s0 = eu.solutie_camion(tur)
        t0 = time.perf_counter()
        sg = eu.inserare_lacoma(eu.solutie_camion(tur))
        s, m = ils_split(eu, ordine_din_solutie(sg, I.n), iteratii=it, seed=seed)
        eu.verifica(s)
        Rm = dict(s.R)
        r.update(makespan_camion=eu.makespan(s0), makespan=m,
                 km_camion_singur=km_ruta(R, I, [v for _, v in s0.R]),
                 km_camion=km_ruta(R, I, [v for _, v in s.R]),
                 km_drona=sum(I.Dkm[Rm[ua], c] + I.Dkm[c, Rm[ub]]
                              for ua, (ub, c) in s.misiuni.items()),
                 misiuni=len(s.misiuni), timp_s=time.perf_counter() - t0, eroare="")
    except Exception:
        r["eroare"] = traceback.format_exc(limit=3).replace("\n", " | ")
    return r


def main(procese=6):
    with Pool(procese) as pool:
        rez = []
        for r in pool.imap_unordered(lucreaza, sarcini()):
            rez.append(r)
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()
                   if k != "eroare"}, r["eroare"][:300], flush=True)
    df = pd.DataFrame(rez)
    df.to_csv(IESIRE, index=False)
    df = df[df.eroare == ""]
    df["reducere_km_pct"] = 100 * (1 - df.km_camion / df.km_camion_singur)
    print(df.groupby(["nivel", "oras", "scenariu", "config"])[
        ["km_camion_singur", "km_camion", "reducere_km_pct", "km_drona", "misiuni"]]
          .mean().round(1).to_string())


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
