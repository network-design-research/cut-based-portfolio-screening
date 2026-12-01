# Reproduction checks

The numerical reference belongs to the archived runs. A new solution check tests decisions and objective values; it does not replace a timing or RSS measurement.

| Check | Scope | Finding |
|---|---|---|
| Trade optimization | All 400 BACI products and the separately fitted Comtrade market | Same CPS objective and partner choice as independent enumeration; recorded evaluation counts recovered |
| Exact solver comparison | Four integer-programming benchmarks × 200 replication products | All 800 objectives certified and matched enumeration within the solver tolerance |
| Policy comparisons | Seven baselines on 200 BACI products and one Comtrade market | All selected partner sets matched the archived choices |
| Trade ablations | Four screening rules × 400 products | Exact evaluation counts reproduced per product, including 4,369 and 4,709 for full CPS across the two cohorts |
| Network experiments | 40 layered × three methods; 40 factorial × three methods; ten small enumeration checks | Certificates matched the independent or recorded objectives; the archived runs reproduce the 29 no-master certificates on layered networks |
| Disruption tests | 200 products × four years; 17 levels × two regimes for CPS; six settings for frozen policies | Simulated product-year scores matched the archive; the paired product bootstrap reproduced the reported intervals |
| External data | 10,800 coverage records across two sources | Coverage was reconstructed from provider files, including missing-leg handling; the TiVA difference was +1.8491 points and the Comtrade difference was −0.2259 points |
| Figures | All five figures | Each reference figure's PDF content stream matched the artwork embedded in the manuscript. Default-resolution RGB renders regenerated locally matched the reference figures pixel for pixel |
| Trade inputs | Two disjoint cohorts | Reconstructed the panels from HS12 V202601 and checked candidate order, scenario draws and training arrays; verified holdout service for all eight main-cohort rules |
| Tables | 11 numbered tables plus the Comtrade comparison in the text | Compare the regenerated CSVs with `python tools/check_reference.py` after running `python reproduce.py exhibits` |

The archived 4.30 speedup over direct enumeration is the median of within-product ratios on the replication cohort. To repeat the same alternating-order protocol on the current machine, run `python tools/paired_enumeration.py`. It writes a separately named file under `output/measurements/`. A changed runtime on a new run is not a changed portfolio or certificate.
