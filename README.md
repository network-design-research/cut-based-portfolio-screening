# Cut-based portfolio screening for risk-averse network design

Replication materials for *Cut-based portfolio screening for risk-averse network design*, by Aidi Tang and Mengyang Zhao. CPS bounds the risk-adjusted value of a portfolio of network upgrades and can discard competing portfolios without evaluating their scenario flows individually.

## Reproduce the paper

Use Python 3.12. Create a fresh virtual environment; run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py exhibits
```

No network connection, commercial solver, provider account or GPU is required after installation to regenerate the exhibits. The command checks the SHA-256 manifest, writes the 11 table CSVs and five figure PDFs under `output/`, and recomputes the paired comparisons. Table 1's CSV contains its numerical panel; Tables 2–4 document the design rather than report measured outcomes. Figure 1 is the study diagram, not experimental output. All 11 editable typeset tables are under `tables/`; the Visio and SVG sources of Figure 1 are under `artwork/`.

- [Exhibit-by-exhibit map](docs/EXPERIMENTS.md): what each result tests, input files, units and commands.
- [Data sources and raw-data reconstruction](docs/DATA.md): cohorts, holdout years, provider versions, acquisition and independent checks.
- [Baseline definitions and sources](settings/table04.csv): the seven published criteria as implemented on the shared partner menu.
- [Reference results](reference/): unrounded results, including the Comtrade comparison reported in the text. [Figures](figures/) contains the exact manuscript artwork.

## Solve the instances again

```sh
python reproduce.py trade
python reproduce.py policies
python reproduce.py ablation
python reproduce.py stress
python tools/replay_frozen.py
python -m pip install -r requirements-solvers.txt
python reproduce.py integer
python reproduce.py networks
```

The first command solves CPS and independently enumerates the feasible triples on both BACI cohorts and the aggregate Comtrade market. The next two repeat the seven policies and the four trade screening variants. The stress commands simulate outages at the product-year level. The last two require SCIP through PySCIPOpt: they solve the four integer benchmarks on 200 replication products and run all arms of the layered, factorial and small-network exercises. For a short run, append `--limit 2` to any of these commands. Use ordinary Python, not `python -O`; correctness checks use assertions.

Published times and RSS come from the archived experiments. To obtain a **new** measurement, use, for example, `python tools/measure.py --method CPS --market baci`, or `python tools/profile_traces.py` for complete policy memory profiles. Fresh runs write separate outputs and do not replace published records. Do not compare new machine timings against archived baselines as a matched experiment.

## Layout

| Directory | Contents |
|---|---|
| `code/` | CPS, exact solvers, policy criteria, network generators, data processing and plotting |
| `settings/` | Experimental controls, sources and policy definitions |
| `data/` | Derived inputs, frozen choices, original per-instance records and memory traces |
| `reference/` | Table cells reconstructed from the archived records |
| `figures/`, `artwork/`, `tables/` | Manuscript figures, editable diagram and typeset tables |
| `tools/` | Optional raw-data checks and fresh resource measurements |

Raw vendor distributions are not included. Numerical replication does not require them. The third-party data retain their providers' terms; this archive does not grant a license to those databases.
