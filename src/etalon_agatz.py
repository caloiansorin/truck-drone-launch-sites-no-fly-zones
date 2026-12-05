import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from euristica import Euristica
from instanta_realista import Instanta
from parametri_operationali import Operatiuni, V_REF_KMH
from split_dp import ils_split, ordine_din_solutie
from tur_camion import tur_camion

RAD = Path(__file__).resolve().parent.parent
SURSA = RAD / "data" / "externe" / "TSP-D-Instances"
SETURI = ("uniform", "singlecenter", "doublecenter")
ITER_ILS = 500


def citeste_instanta(cale):
    L = [l.strip() for l in open(cale) if l.strip() and not l.strip().startswith("/*")]
    ct, cd, n = float(L[0]), float(L[1]), int(L[2])
    P = np.array([list(map(float, l.split()[:2])) for l in L[3:3 + n]])
    return ct, cd, P


def cost_publicat(cale):
    for l in open(cale):
        m = re.search(r"Total cost : ([\d.eE+-]+)", l)
        if m:
            return float(m.group(1))
    raise ValueError(cale)


def instanta(cale):
    ct, cd, P = citeste_instanta(cale)
    N = len(P)
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    I = Instanta(cale.stem, N - 1, list(range(N)), [f"n{k}" for k in range(N)],
                 np.zeros(N - 1), np.zeros(N), np.zeros(N), ["depozit"] + ["client"] * (N - 1),
                 np.ones(N, bool), ct * D, D, np.ones((N, N), bool), dict(idx_graf=np.arange(N)))
    op = Operatiuni(alpha=60.0 / (cd * V_REF_KMH), autonomie_km=1e12, SL_km=0.0, Q_max_kg=1.0)
    return I, op


def main(iteratii=ITER_ILS, noduri_min=0):
    rand = []
    for set_ in SETURI:
        for sol in sorted((SURSA / set_ / "solutions").glob("*-DP.txt")):
            if "lim_" in sol.name:
                continue
            inst = SURSA / set_ / sol.name.replace("-DP.txt", ".txt")
            I, op = instanta(inst)
            if I.N < noduri_min:
                continue
            opt = cost_publicat(sol)
            t0 = time.perf_counter()
            eu = Euristica(I, op)
            s = eu.solutie_camion(tur_camion(I.T))
            m_c = eu.makespan(s)
            s = eu.inserare_lacoma(s)
            m_g = eu.makespan(s)
            s, m = ils_split(eu, ordine_din_solutie(s, I.n), iteratii=iteratii, seed=0)
            eu.verifica(s)
            r = dict(set=set_, instanta=inst.stem, noduri=I.N, optim=opt, camion=m_c, lacom=m_g,
                     euristica=m, gap_lacom_pct=100 * (m_g - opt) / opt,
                     gap_pct=100 * (m - opt) / opt, timp_s=time.perf_counter() - t0)
            assert m >= opt - 1e-6, ("sub optim", r)
            rand.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                  flush=True)
    df = pd.DataFrame(rand)
    nume = "etalon_agatz.csv" if iteratii == ITER_ILS and not noduri_min else \
        f"etalon_agatz_it{iteratii}.csv"
    df.to_csv(RAD / "results" / nume, index=False)
    g = df.groupby(["set", "noduri"]).agg(
        nr=("gap_pct", "size"), gap_mediu=("gap_pct", "mean"), gap_max=("gap_pct", "max"),
        optime=("gap_pct", lambda x: int((x < 1e-6).sum())), lacom=("gap_lacom_pct", "mean"),
        timp=("timp_s", "mean"))
    print(g.round(3).to_string())
    print("TOTAL: gap mediu %.3f%%, max %.3f%%, optim atins %d/%d" % (
        df.gap_pct.mean(), df.gap_pct.max(), (df.gap_pct < 1e-6).sum(), len(df)))


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:]])
