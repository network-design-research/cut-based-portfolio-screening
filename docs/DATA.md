# Data and reconstruction

**Three public trade databases.** BACI is the source of the 400 product instances, split into disjoint cohorts of 200. Comtrade supplies one independently fitted **aggregate** market and an external coverage measure. TiVA supplies a second external coverage measure; there are no HS6 TiVA network instances. Generated networks do not come from a fourth trade database.

| Source | Edition and acquisition | Use |
|---|---|---|
| [CEPII BACI](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37) | HS2012, version 202601. See Gaulier & Zignago (2010), CEPII Working Paper 2010-23, and the [release notes](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/release_notes_202601.pdf). | Product ranking in 2012–2017; 2015–2020 fitting; 2021–2024 annual holdout networks. |
| [UN Comtrade](https://comtradeplus.un.org/) | Annual merchandise exports, TOTAL commodity, 2015–2024. Access the original records from the provider under the [Comtrade license](https://comtrade.un.org/en/license-agreement). | Aggregate market fitting and testing; external two-leg coverage, 2021–2024. An unreported leg contributes no recorded support. |
| [OECD Trade in Value Added](https://www.oecd.org/en/topics/sub-issues/trade-in-value-added.html) | 2025 edition v1.1; IMGRVA, US gross imports, partner origin, world exporter, total activity; evaluation years 2021–2022. | Coverage relative to the largest partner-origin value added attainable within the product-specific candidate set. |

**Product selection.** The 2018 USTR Section 301 tariff lists, mapped to HS2012 using UNSD and WCO concordances, establish eligibility. The derived eligibility list is in `data/preparation/eligible_products.csv`. The six-year means of the three ranking variables are in `ranking_inputs.csv`: counts of alternative destinations and suppliers, and direct China–US trade. Ranking uses the smaller breadth count, then larger direct trade, then smaller product code. The main and replication cohorts change products, not observation years.

**Model-ready inputs.** Each `data/products/{primary,replication}/HHHHHH.npz` is one HS6 product. `c`: candidate country codes in model order; `g`: normalized two-leg capacity gains; `z`: the common 512-by-candidate matrix of first-leg availability; `b`: background flow; `D`: training service target. The primary inputs also contain `wx`, first-leg capacities used to identify the conditional-total-variation event. Each frozen portfolio has three partners. Demand-capped flow is scored under the same realizations. The trade risk weight is 0.15 and the tail comprises 103 of the 512 training draws.

**Holdout and simulated outages.** `annual_networks.json` contains four years of background and link gains as fractions of the annual target, with country codes giving their order. `annual_service.csv` records the observed service supported by the frozen choices. The stress experiment changes first-leg availability, not observed trade values; 8,192 draws are simulated per product, year and setting. `six_settings.json` stores product-year scores on the six paired settings (Table 10); `grid_scores.json` stores CPS scores on the 17-by-two grid (Figure 5). Both use products as bootstrap units, keeping their years together. Seeds are in the scripts and `simulation.json`.

**External evaluation.** `frozen_policies.csv` and `candidates.json` identify the portfolios and their eligible menus. `coverage.csv` holds ratios and observation flags, not original dollar-valued export records. Years are averaged within product first. The two-source comparison uses two 97.5% percentile intervals; the six stress comparisons use separate pointwise 95% intervals. Neither external source enters BACI partner selection.

## Optional checks against the original provider downloads

Acquire the provider files yourself. Do not commit them. All paper figures and tables can also be reproduced without these files.

1. For BACI, place the ten extracted `BACI_HS12_Yyyyy_V202601.csv` files (2015–2024) under a local directory. The archived `*_keys.csv.gz` provide the panel row identifiers and activity masks, not bilateral trade amounts. Run:

   ```sh
   python tools/rebuild_baci_panels.py /path/to/baci
   python code/verify_panels.py
   ```

   The first command reconstructs the panels under `output/panels/` using provider values. The second reconstructs ranks, candidates, training capacities and draws; on the main cohort it also checks all published policy holdout scores and the expected-capacity control. This route starts with the supplied tariff concordance and cohort-ranking inputs rather than downloading and parsing the legal notices.

2. For Comtrade, export annual bilateral merchandise exports, all commodities, both primary reporting partners unrestricted, second partner 0, all modes of transport, customs code C00. Name the annual files `TradeData_2015.csv` through `TradeData_2024.csv`. For TiVA use the archived world-exporter-by-origin extract `IMGRVA_USA_CHN_2015_2022.csv`. Exact provider file fingerprints are recorded in `data/external/source.json` and `data/profiling/Comtrade/training_manifest.json`. The check deliberately refuses a different release or serialization.

   ```sh
   python tools/provider_checks.py --comtrade /path/to/annual_exports --tiva /path/to/IMGRVA_USA_CHN_2015_2022.csv
   ```

   This verifies the Comtrade training arrays, all eight methods' annual services on the aggregate market, and all 10,800 product-year/method coverage ratios against the provider records. A third-party subscription, API token or provider software is not bundled.
