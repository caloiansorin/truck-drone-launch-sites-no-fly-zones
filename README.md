# Where can delivery drones operate in a city-region? Rule-based launch sites and no-fly zones

Code, derived data and results for the paper

> S.-I. Caloian, *Where Can Delivery Drones Operate in a City-Region? Rule-Based Launch Sites, No-Fly Zones, and Their Urban Cost* (manuscript under review).

The study covers Bacău and Neamț counties (Romania): 175 customer localities, one depot in Bacău, a directed OpenStreetMap road graph with 50,013 nodes, 1318 candidate launch/recovery sites (parking lots, rest areas, road shoulders) and no-fly zones around 32 aviation, military and prison sites mapped in OpenStreetMap (3 km in the baseline). Airspace policy scenarios are evaluated on this regional instance and on address-level instances (60 residential buildings, five samples) in the cities of Bacău and Piatra Neamț.

## Contents

| Path | Content |
|---|---|
| `src/` | All code used for the paper (Python 3.12). |
| `data/customers.csv` | Customer localities, coordinates and parcel masses (depot first; masses drawn U[0, 5] kg, seed 42). |
| `data/localitati_noduri.csv` | Road-graph node attached to each locality. |
| `data/puncte_lansare.csv` | The 1318 candidate launch/recovery sites with OSM id, type (`parcare` = parking lot, `refugiu` = rest area / services, `acostament` = road shoulder), attachment node, road class, flags for built-up area and no-fly zone. |
| `data/risk_sites.csv`, `data/zone_restrictie.geojson` | The 32 risk sites (category, name, OSM id) and the 3 km no-fly zones. |
| `data/urban_customers.csv` | The urban customer samples (city, sample seed, building coordinates) drawn from OpenStreetMap buildings; used by `src/instanta_urbana.py`. |
| `data/bacau_neamt_drive.graphml.gz` | The routable road graph (largest strongly connected component). It is decompressed automatically on first use. |
| `data/osm/` | County boundary and the 15 km buffer used to cut the OSM extract. |
| `data/validare_distante.csv` | Comparison of road-graph travel distances with the distances of the earlier study. |
| `results/` | All result tables used in the paper (CSV) and the figures (`results/figuri/`). |

## Data source and date

Road network, parking lots, rest areas, built-up areas and risk sites come from OpenStreetMap (© OpenStreetMap contributors, ODbL 1.0), Geofabrik extract for Romania downloaded on 2 November 2026; the latest object timestamp in the extract is 2026-11-01T21:19:22Z. The derived files in `data/` are distributed under the same ODbL licence.

To rebuild the derived data from scratch, download the extract and cut it with `osmium` (the exact commands are in the string `PREGATIRE_OSM` in `src/retea_osm.py`), then run `src/puncte_lansare.py` and `src/zone_restrictie.py`.

## Installation

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`osmium-tool` is needed only to rebuild the data from the raw OSM extract.

## Reproducing the results

Run from the repository root. Instance matrices are cached in `cache/` on first use.

| Paper item | Command | Output |
|---|---|---|
| Table 5, Figure 2 (comparison with the exact optimum, 30 regional instances) | `.venv/bin/python src/etalon_dp.py 8 10` | `results/etalon_dp_n8.csv` |
| Table 6 (benchmark instances of Agatz et al., published optima; see below) | `.venv/bin/python src/etalon_agatz.py` and `.venv/bin/python src/etalon_agatz.py 3000 11` | `results/etalon_agatz.csv`, `results/etalon_agatz_it3000.csv` |
| Table 7, Figure 3 (main experiment, 10 ILS runs) | `OMP_NUM_THREADS=1 .venv/bin/python src/revizie.py rulari 7` | `results/revizie_rulari.csv` |
| Table 8 (ten parcel-mass draws) | `OMP_NUM_THREADS=1 .venv/bin/python src/revizie.py mase 7` | `results/revizie_mase.csv` |
| Table 9 (candidate-list size K) | `OMP_NUM_THREADS=1 .venv/bin/python src/revizie.py K 7` | `results/revizie_K.csv` |
| Table 10, Figure 5 (sensitivity) | `OMP_NUM_THREADS=1 .venv/bin/python src/rulari.py sensibilitate 6` | `results/sensibilitate.csv` |
| Table 11 (airspace policy scenarios, region) | `OMP_NUM_THREADS=1 .venv/bin/python src/politica.py regional 6` | `results/politica_regional.csv` |
| Table 12 (airspace policy scenarios, cities) | `OMP_NUM_THREADS=1 .venv/bin/python src/politica.py urban 6` | `results/politica_urban.csv` |
| Tables 11–12 as LaTeX rows, Figure 7 | `.venv/bin/python src/analiza_politica.py` | `results/tab_politica_*.tex`, `results/figuri/fig_politica.pdf` |
| Figure 6 (city maps) | `.venv/bin/python src/harta_orase.py` | `results/figuri/fig_harti_orase.pdf` |
| Table 13 (truck and drone kilometers) | `OMP_NUM_THREADS=1 .venv/bin/python src/km_camion.py 6` | `results/km_camion.csv` |
| Table 14, Figure 8 (36-configuration grid) | `OMP_NUM_THREADS=1 .venv/bin/python src/rulari.py mdpi 6` | `results/grila_mdpi.csv` |
| Re-runs of the grid cases where a larger site set did worse | `OMP_NUM_THREADS=1 .venv/bin/python src/revizie.py inversiuni 7` | `results/revizie_inversiuni.csv` |
| Figures 1–5, 8 | `.venv/bin/python src/figuri.py toate` | `results/figuri/` |

The last argument is the number of parallel processes.

### Benchmark instances from the literature

`src/etalon_agatz.py` uses the TSP-D instances of Agatz, Bouman and Schmidt and the exact solutions published with them (Bouman, Agatz and Schmidt, *Networks* 2018; https://doi.org/10.5281/zenodo.1204676). They are not redistributed here; clone them first:

```
git clone --depth 1 https://github.com/pcbouman-eur/TSP-D-Instances.git data/externe/TSP-D-Instances
```

### Airspace policy scenarios

Zone scenarios (`src/politica.py`): no zones; uniform buffers of 1, 2, 3 (baseline) and 5 km around all risk sites; and `aviatie` (3 km around aviation sites only, military sites and prisons restricted to their mapped footprint). Urban instances use a truck service time of 3 min (0 and 2 min as sensitivity) added on arrival at each customer, and a peak-hour factor of 1.5 on all truck travel times as a further scenario.

### Random seeds

- Parcel masses: seed 42 for the main instance (`data/customers.csv`); seeds 1–10 for the robustness test (`numpy.random.default_rng(seed).uniform(0, 5)`, rounded to 0.01 kg).
- Truck tour: nearest neighbour + 2-opt/Or-opt with 20 randomized restarts, `numpy.random.default_rng(0)`.
- Iterated local search: `numpy.random.default_rng(seed)` with the seed given in the `seed` column of each results file (0–9 for the main experiment, 0–2 for the other experiments, 0–1 for the sensitivity analysis, 0 for the 36-configuration grid).
- Small instances: groups of 9 neighbouring localities chosen with seeds 0–9; the ILS on instance `s` uses seed `s`.
- Urban instances: building samples with seeds 0–4 (stored in `data/urban_customers.csv`), parcel masses `default_rng(1000 + seed)`; the ILS on sample `s` uses seed `s`.
- Benchmark instances of Agatz et al.: one ILS run per instance with seed 0.

Every solution reported in the results files was checked by the independent feasibility routine `Euristica.verifica` (payload, range including hovering, admissible sites, no-fly zones, non-overlapping sorties, each customer served once).

## Main modules

| Module | Role |
|---|---|
| `retea_osm.py`, `retea_realista.py` | Road graph and class-dependent truck speeds. |
| `puncte_lansare.py` | Candidate sites: parking lots, rest areas and road shoulders. |
| `zone_restrictie.py` | Risk sites, 3 km no-fly zones, check of straight drone legs. |
| `instanta_realista.py` | Instance: travel-time and flight-distance matrices, site sets C, P, S. |
| `parametri_operationali.py` | Drone parameters (baseline, sensitivity, 36-configuration grid). |
| `tur_camion.py` | Truck-only tour. |
| `euristica.py` | Solution model, evaluation, feasibility check, greedy insertion. |
| `split_dp.py` | Split dynamic program with roadside sites and the iterated local search. |
| `dp_exact.py`, `etalon_dp.py` | Exact subset dynamic program and the comparison on small instances. |
| `experiment.py`, `rulari.py`, `revizie.py` | Experiments. |
| `figuri.py` | Figures. |

Identifiers in the code are in Romanian (`clienti` = customers, `parcari` = parking lots and rest areas, `toate` = all sites including road shoulders, `misiune` = drone sortie, `camion` = truck).
