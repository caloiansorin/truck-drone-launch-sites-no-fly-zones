from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAD = Path(__file__).resolve().parent.parent
MAN = RAD / "results"
ORDINE = ["fara", "r1", "r2", "r3", "r5", "aviatie"]
ETICHETE = {"fara": "No zones", "r1": "1 km", "r2": "2 km", "r3": "3 km (baseline)",
            "r5": "5 km", "aviatie": "Airfields 3 km, others footprint"}
CFG = {"clienti": "C", "parcari": "P", "toate": "S"}


def citeste(nivel):
    df = pd.read_csv(RAD / "results" / f"politica_{nivel}.csv")
    df = df[df.eroare.isna() | (df.eroare == "")]
    df["cfg"] = df.config.map(CFG)
    return df


def tabel_regional(R):
    g = R.groupby(["scenariu", "cfg"]).castig_pct.mean().unstack()
    info = R[R.cfg == "S"].groupby("scenariu").agg(
        in_zone=("clienti_in_zone", "first"), urb_zone=("urbani_in_zone", "first"),
        elig=("eligibili_drona", "first"), dep=("depozit_lansare", "first"),
        mis_urb=("misiuni_urbane", "mean"))
    rand = []
    for sc in ORDINE:
        if sc not in g.index:
            continue
        i = info.loc[sc]
        rand.append(f"{ETICHETE[sc]} & {int(i.in_zone)} ({int(i.urb_zone)}) & {int(i.elig)} & "
                    f"{'yes' if i.dep else 'no'} & {g.loc[sc, 'C']:.1f} & {g.loc[sc, 'P']:.1f} & "
                    f"{g.loc[sc, 'S']:.1f} & {i.mis_urb:.1f}\\\\")
    (MAN / "tab_politica_regional.tex").write_text("\n".join(rand) + "\n")
    return g, info


def tabel_urban(U):
    b = U[(U.factor_trafic == 1.0) & (U.t_servire_min == 3.0)]
    rand = []
    rez = {}
    for oras, nume in (("bacau", "Bac\\u{a}u"), ("piatra", "Piatra Neam\\c{t}")):
        for k, sc in enumerate(ORDINE):
            x = b[(b.oras == oras) & (b.scenariu == sc)]
            if x.empty:
                continue
            C = x[x.cfg == "C"].castig_pct
            P = x[x.cfg == "P"].castig_pct
            xp = x[x.cfg == "P"]
            alt = U[(U.oras == oras) & (U.scenariu == sc) & (U.cfg == "P")]
            vf = alt[(alt.factor_trafic == 1.5) & (alt.t_servire_min == 3.0)].castig_pct.mean()
            s0 = alt[(alt.factor_trafic == 1.0) & (alt.t_servire_min == 0.0)].castig_pct.mean()
            s2 = alt[(alt.factor_trafic == 1.0) & (alt.t_servire_min == 2.0)].castig_pct.mean()
            rez[(oras, sc)] = P.mean()
            rand.append(f"{nume if k == 0 else ''} & {ETICHETE[sc]} & {xp.clienti_in_zone.mean():.1f} & "
                        f"{xp.puncte_suplimentare.mean():.0f} & {C.mean():.1f} & "
                        f"{P.mean():.1f} $\\pm$ {P.std():.1f} & {xp.misiuni.mean():.1f} & "
                        f"{vf:.1f} & {s2:.1f} & {s0:.1f}\\\\")
        rand.append("\\midrule")
    (MAN / "tab_politica_urban.tex").write_text("\n".join(rand[:-1]) + "\n")
    return b, rez


def figura(R, U):
    b = U[(U.factor_trafic == 1.0) & (U.t_servire_min == 3.0) & (U.cfg == "P")]
    serii = [("Region, site set S", R[R.cfg == "S"]),
             ("Bacău, site set P", b[b.oras == "bacau"]),
             ("Piatra Neamț, site set P", b[b.oras == "piatra"])]
    culori = ["#4C72B0", "#DD8452", "#55A868"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.26
    x = np.arange(len(ORDINE))
    for k, ((nume, d), col) in enumerate(zip(serii, culori)):
        m = d.groupby("scenariu").castig_pct
        med = m.mean().reindex(ORDINE)
        lo, hi = m.min().reindex(ORDINE), m.max().reindex(ORDINE)
        ax.bar(x + (k - 1) * w, med, w, color=col, label=nume,
               yerr=[med - lo, hi - med], capsize=2, error_kw=dict(lw=0.8))
    ax.set_xticks(x, ["No zones", "1 km", "2 km", "3 km\n(baseline)", "5 km",
                      "Airfields 3 km,\nothers footprint"], fontsize=8.5)
    ax.set_ylabel("Makespan reduction vs.\ntruck only (%)")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(MAN / "figuri" / "fig_politica.pdf")


def main():
    R, U = citeste("regional"), citeste("urban")
    g, info = tabel_regional(R)
    print("REGIONAL (castig mediu %)\n", g.reindex(ORDINE).round(2).to_string())
    print(info.reindex(ORDINE).to_string())
    b, rez = tabel_urban(U)
    piv = U.groupby(["oras", "scenariu", "t_servire_min", "factor_trafic", "cfg"]).agg(
        castig=("castig_pct", "mean"), sd=("castig_pct", "std"), mis=("misiuni", "mean"),
        zone=("clienti_in_zone", "mean"), elig=("eligibili_drona", "mean"),
        parcari=("puncte_suplimentare", "mean"), n=("seed", "count"))
    print("URBAN\n", piv.round(2).to_string())
    figura(R, U)


if __name__ == "__main__":
    main()
