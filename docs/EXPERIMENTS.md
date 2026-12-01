# Exhibit index

All paths are relative to the repository root. Run `python reproduce.py exhibits` for the complete set. The reference manuscript SHA-256 is `f9e3b8d03ed7c2f2be26265f97a9670e3b6ae9694eab42dbce5475b9c45aaa42`.

| Exhibit | Experiment and unit | Source or implementation |
|---|---|---|
| Table 1 | Three exact methods, branch bound and cost on 200 replication products | `tables/table01.tex` for the formulas; `data/solvers/` for the performance panel, shared with Table 5 |
| Table 2 | Three public databases; generated networks are a separate computational experiment | `settings/table02.csv`, `docs/DATA.md` |
| Table 3 | Matched inputs, time limits, scoring, runtime and RSS protocols | `settings/table03.csv`; `data/search/{ablation,factorial}/*.result.json` for individual settings and starts |
| Table 4 | Seven adapted partner-selection baselines, not seven solvers for the same objective | `settings/table04.csv`, `code/policies.py` |
| Table 5 | Cost of certifying the same objective; 200 replication products | `data/solvers/`, `code/trade_ip.py`, `code/solver_models.py`; independent enumeration in `code/trade.py` |
| Table 6 | Exact evaluations under four bounds; two disjoint 200-product cohorts | `data/search/trade_ablation.csv`; `reproduce.py ablation` |
| Table 7 | Three arms on 40 layered networks; 600 seconds per run | `data/search/ablation/`, `code/networks.py`, `code/cps_core.py` |
| Table 8 | Three arms on 40 matched factorial networks; 900 seconds per run | `data/search/factorial/`; ten further small verification networks in `data/search/gate/` |
| Table 9 | Holdout service and selection cost on 200 BACI products and **one** aggregate Comtrade market | `data/products/annual_service.csv`, `data/policies/`, `data/profiling/Comtrade/` |
| Table 10 | Risk-aware versus expected-capacity selection under six outage settings on frozen BACI portfolios | `data/stress/six_settings.json`; `tools/replay_frozen.py`; paired product bootstrap |
| Table 11 | OECD TiVA coverage, normalized by the best eligible triple in the same source and year | `data/external/coverage.csv`, `code/external.py`. Comtrade's companion result is in `reference/external_comtrade_text.csv`, not Table 10 |
| Figure 1 | Method diagram; no observations are plotted | `artwork/Fig1.vsdx`, `artwork/Fig1.svg`, `figures/Fig1.pdf` |
| Figure 2 | Ten pairs of upgrades in the four-scenario worked example | `code/fig2.py` encodes the instance and computes both endpoints of every segment |
| Figure 3 | Exact evaluations and times to certification (empirical distributions) | `code/fig3.py`; the 400 trade records and 40 matched CPS/NoScreen network pairs |
| Figure 4 | Current and running-peak increases in resident memory | `code/fig4.py`, `data/profiling/traces/`. Uses measured timestamps, not interpolation from table medians |
| Figure 5 | Frozen CPS portfolios across 17 availability levels and two outage regimes | `code/fig5.py`, `code/shocks.py`, `data/stress/grid_scores.json`; confidence bands are recalculated before plotting |

## Exact methods and measurement

The archive labels `Budget` (solver records) and `budget` (external results) identify CPS. `B9` is single-tree Benders, `B8` Pareto-oriented multicut Benders, `B10` clustered Benders, and `FULL` the extensive MILP. The implementations adapt the cited methods to the same objective. The formulations use identical partner menus and scenarios. The trade certificate is checked against enumeration; tied optima need not identify the same triple across integer solvers. For the CPS-versus-enumeration comparison, both selected triples and objective values are checked.

Time ratios are formed **within product or matched seed before taking the median**. The direct-enumeration experiment uses alternating execution order over three repetitions; the product records retain the individual repetitions, not just the reported 4.30 median ratio. Table 5 reports absolute batch peak RSS; Figure 4 reports an increase from the prepared process baseline. These are not interchangeable. In the separate high-resolution Comtrade figure run the sampler requested a poll every 0.5 ms and also recorded call boundaries; the standard resource-measurement protocol requests 2 ms. The timestamps of the archived traces govern the plots. Sampling is not a guarantee about unobserved peaks.

The trade runs reported in the article used an Intel Core i7-11800H, Windows 10, Python 3.12.7 and one numerical thread. Re-solving on another platform verifies decisions and certificates, not a fixed wall-clock duration. To typeset the editable tables outside the manuscript, run `pdflatex all`, `bibtex all`, and `pdflatex all` twice from `tables/`, using booktabs, tabularx, natbib and AMS math. The CSVs retain more precision than the typeset rows.
