import csv
import sys
import time
import traceback
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

RAD = Path(__file__).resolve().parent.parent
SCENARII = {
    "fara": (0.0, None),
    "r1": (1.0, None),
    "r2": (2.0, None),
    "r3": (3.0, None),
    "r5": (5.0, None),
    "aviatie": (3.0, {"militar": 0.0, "penitenciar": 0.0}),
}
URBANE = {1, 2, 3, 4, 5, 6, 7, 8, 94, 95, 96, 97, 98}
ORASE = ("bacau", "piatra")
FACTORI_TRAFIC = (1.0, 1.5)
SERVIRE_MIN = (0.0, 2.0, 3.0)
PROTOCOL = {"regional": dict(seeds=3, iteratii=3000), "urban": dict(seeds=5, iteratii=2000)}
CAMPURI = ["nivel", "scenariu", "oras", "factor_trafic", "t_servire_min", "config", "seed", "iteratii",
           "clienti_in_zone", "urbani_in_zone", "eligibili_drona", "urbani_eligibili",
           "puncte_suplimentare", "depozit_lansare", "camion_min", "lacom_min", "split_ils_min",
           "castig_lacom_pct", "castig_pct", "misiuni", "misiuni_urbane", "km_zbor",
           "capete_depozit", "capete_client", "capete_parcare", "capete_refugiu",
           "capete_acostament", "timp_s", "eroare"]


def iesire(nivel):
    return RAD / "results" / f"politica_{nivel}.csv"


def _zone(scenariu):
    z, cat = SCENARII[scenariu]
    return dict(zona_km=z, raze_cat=cat, eticheta_zone=None if cat is None else scenariu)


@lru_cache(maxsize=2)
def _instanta(nivel, scenariu, oras, seed, factor, servire):
    from tur_camion import tur_camion
    if nivel == "regional":
        from instanta_realista import construieste
        I0 = construieste(**_zone(scenariu))
    else:
        from instanta_urbana import construieste
        I0 = construieste(oras, seed=seed, factor_trafic=factor, t_servire_min=servire,
                          **_zone(scenariu))
    return I0, tur_camion(I0.T[: I0.n + 1, : I0.n + 1])


def sarcini(nivel):
    p = PROTOCOL[nivel]
    if nivel == "regional":
        from instanta_realista import CONFIGURATII
        return [(nivel, sc, "", 1.0, 0.0, cfg, seed, p["iteratii"]) for sc in SCENARII
                for cfg in CONFIGURATII for seed in range(p["seeds"])]
    return [(nivel, sc, oras, f, sv, cfg, seed, p["iteratii"]) for oras in ORASE
            for sc in SCENARII for sv in SERVIRE_MIN for f in FACTORI_TRAFIC
            if not (sv == 2.0 and f != 1.0)
            for seed in range(p["seeds"]) for cfg in ("clienti", "parcari")]


def lucreaza(sarcina):
    nivel, sc, oras, factor, servire, cfg, seed, iteratii = sarcina
    r = dict(nivel=nivel, scenariu=sc, oras=oras, factor_trafic=factor, t_servire_min=servire,
             config=cfg, seed=seed, iteratii=iteratii)
    try:
        from euristica import Euristica
        from experiment import capete
        from parametri_operationali import BAZA_REALIST as op
        from split_dp import ils_split, ordine_din_solutie
        I0, tur = _instanta(nivel, sc, oras, seed if nivel == "urban" else 0, factor, servire)
        I = I0.restrange(cfg)
        n = I.n
        urban = [nivel == "urban" or I.id_loc[c] in URBANE for c in range(n + 1)]
        ok = I.lansare_ok[: n + 1]
        elig = [c for c in range(1, n + 1) if ok[c] and I.cerere[c - 1] <= op.Q_max_kg]
        eu = Euristica(I, op)
        m_c = eu.makespan(eu.solutie_camion(tur))
        t0 = time.perf_counter()
        sg = eu.inserare_lacoma(eu.solutie_camion(tur))
        eu.verifica(sg)
        m_g = eu.makespan(sg)
        s, m = ils_split(eu, ordine_din_solutie(sg, n), iteratii=iteratii, seed=seed)
        eu.verifica(s)
        cap = capete(I, s)
        R = dict(s.R)
        zbor = sum(I.Dkm[R[ua], c] + I.Dkm[c, R[ub]] for ua, (ub, c) in s.misiuni.items())
        r.update(clienti_in_zone=int((~ok[1:]).sum()),
                 urbani_in_zone=sum(1 for c in range(1, n + 1) if urban[c] and not ok[c]),
                 eligibili_drona=len(elig), urbani_eligibili=sum(urban[c] for c in elig),
                 puncte_suplimentare=int(sum(1 for k in I.sursa[n + 1:])),
                 depozit_lansare=bool(ok[0]), camion_min=m_c, lacom_min=m_g, split_ils_min=m,
                 castig_lacom_pct=100 * (1 - m_g / m_c), castig_pct=100 * (1 - m / m_c),
                 misiuni=len(s.misiuni),
                 misiuni_urbane=sum(urban[c] for _, (_, c) in s.misiuni.items()),
                 km_zbor=zbor,
                 **{f"capete_{k}": cap.get(k, 0) for k in
                    ("depozit", "client", "parcare", "refugiu", "acostament")},
                 timp_s=time.perf_counter() - t0, eroare="")
    except Exception:
        r["eroare"] = traceback.format_exc(limit=3).replace("\n", " | ")
    return r


def _cheie(r):
    return (r["scenariu"], r["oras"], float(r["factor_trafic"]), float(r["t_servire_min"]),
            r["config"], int(r["seed"]))


def main(nivel="regional", procese=6):
    out = iesire(nivel)
    lista = sarcini(nivel)
    gata = set()
    if out.exists():
        with open(out) as f:
            gata = {_cheie(r) for r in csv.DictReader(f) if not r["eroare"]}
    lista = [t for t in lista if _cheie(dict(zip(("nivel", "scenariu", "oras", "factor_trafic",
                                                   "t_servire_min", "config", "seed"), t)))
             not in gata]
    for t in dict.fromkeys((t[0], t[1], t[2], t[6] if nivel == "urban" else 0, t[3], t[4])
                           for t in lista):
        _instanta(*t)
    _instanta.cache_clear()
    print(f"{len(lista)} sarcini", flush=True)
    nou = not out.exists()
    with open(out, "a", newline="") as f, Pool(procese) as pool:
        w = csv.DictWriter(f, fieldnames=CAMPURI)
        if nou:
            w.writeheader()
        for r in pool.imap_unordered(lucreaza, lista):
            w.writerow({k: r.get(k, "") for k in CAMPURI})
            f.flush()
            print(r["scenariu"], r["oras"], r["factor_trafic"], r["t_servire_min"], r["config"],
                  r["seed"],
                  round(r.get("castig_pct", float("nan")), 2), r.get("misiuni_urbane", ""),
                  "EROARE " + r["eroare"] if r["eroare"] else "", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "regional", int(a[1]) if len(a) > 1 else 6)
