# crimepy -- a python package for crime analysis

A python package to help conduct different various types of crime analysis. Mostly a collection of various functions I have used over the years.

Andrew Wheeler

[Crime De-Coder LLC](https://crimede-coder.com/)

![](https://raw.githubusercontent.com/apwheele/crimepy/main/images/PirateFlag.png)

## Installation

Requires Python 3.11 or newer.

```bash
pip install crimepy-cdc
```

The PyPI project name is `crimepy-cdc`. The import name is `crimepy`:

```python
import crimepy
```

Some heavier pieces are optional extras:

```bash
pip install "crimepy-cdc[network]"    # OpenStreetMap street networks (osmnx)
pip install "crimepy-cdc[opt]"        # districting, camera siting, contiguous WDD controls (PuLP, HiGHS, libpysal)
pip install "crimepy-cdc[search]"     # coordinated drone search paths (ortools)
pip install "crimepy-cdc[notebooks]"  # Jupyter, ipycytoscape, and contextily basemaps
pip install "crimepy-cdc[gbtm]"       # statsmodels for Poisson-mixture GBTM
pip install "crimepy-cdc[tableau]"    # Tableau dashboard scraping
pip install "crimepy-cdc[all]"        # every extra above
```

Patrol-district notebooks use both `[network]` (street distances) and `[opt]` (the solver). To work from a checkout:

```bash
git clone https://github.com/apwheele/crimepy.git
cd crimepy
pip install -e ".[all,test]"
```

The `[opt]` extra works with PuLP 3 and PuLP 4. PuLP 4 needs Python 3.12 or newer and does not bundle CBC. Districting and camera siting solve with HiGHS.

GitHub Actions runs the tests on Python 3.11, 3.12, and 3.13. A separate job runs ruff over `crimepy` and `tests`, and it only flags names and syntax that would crash.

## Examples

See the notebooks folder for example analyses:

 - [Aoristic analysis](https://github.com/apwheele/crimepy/blob/main/notebooks/AoristicAnalysis.ipynb)
 - [DBScan and HDBSCAN hotspots](https://github.com/apwheele/crimepy/blob/main/notebooks/DBScanHotspots.ipynb)
 - [Prioritizing Call Ins via Dominant Sets](https://github.com/apwheele/crimepy/blob/main/notebooks/DominantSetNetwork.ipynb)
 - [Time Series Charts](https://github.com/apwheele/crimepy/blob/main/notebooks/TimeSeriesCharts.ipynb)
 - [Patrol Districting with Workload Equality](https://github.com/apwheele/crimepy/blob/main/notebooks/PatrolDistricts.ipynb)
 - [Drone Base Site Selection](https://github.com/apwheele/crimepy/blob/main/notebooks/DroneSites.ipynb)
 - [SPPT Compare Pre to Post Crime](https://github.com/apwheele/crimepy/blob/main/notebooks/SPPT_Compare_PrePost.ipynb)
 - [Scalable SPPT by Crime Theme, Pre/Post](https://github.com/apwheele/crimepy/blob/main/notebooks/SPPT_ScaledByTheme_PrePost.ipynb)
 - [Group-Based Trajectory Modelling (GBTM)](https://github.com/apwheele/crimepy/blob/main/notebooks/GBTMExample.ipynb)
 - [Querying public Socrata or ESRI data](https://github.com/apwheele/crimepy/blob/main/notebooks/QueryData.ipynb)
 - [Example Interactive Maps with Folium](https://github.com/apwheele/crimepy/blob/main/notebooks/FoliumExample.ipynb)
 - [Weighted Displacement Difference to See Changes over Time](https://github.com/apwheele/crimepy/blob/main/notebooks/WDD_Examples.ipynb)
 - [Contiguous control areas for the WDD](https://github.com/apwheele/crimepy/blob/main/notebooks/WDDControl.ipynb)
 - [Fair camera siting](https://github.com/apwheele/crimepy/blob/main/notebooks/FairCameras.ipynb)
 - [Coordinated drone search paths](https://github.com/apwheele/crimepy/blob/main/notebooks/DroneSearch.ipynb)
 - [Analysis of Vandalism in Dallas (generated using Claude Code + Skills)](https://github.com/apwheele/crimepy/blob/main/notebooks/VandalismAnalysis.ipynb)
 - [Geographic profiling](https://github.com/apwheele/crimepy/blob/main/notebooks/GeographicProfiling.ipynb)
 - [Case linkage](https://github.com/apwheele/crimepy/blob/main/notebooks/CrimeLinkage.ipynb)
 - [Vehicle stops and violent crime in Durham (SPPT)](https://github.com/apwheele/crimepy/blob/main/notebooks/DurhamStops.ipynb)
 - [Small-sample day-of-week and Benford tests](https://github.com/apwheele/crimepy/blob/main/notebooks/SmallSampleExact.ipynb)
 - [Lasso synthetic control](https://github.com/apwheele/crimepy/blob/main/notebooks/SyntheticControl.ipynb)
 - [Binomial funnel charts](https://github.com/apwheele/crimepy/blob/main/notebooks/FunnelCharts.ipynb)
 - [Nearby chains](https://github.com/apwheele/crimepy/blob/main/notebooks/NearChains.ipynb)
 - [Folium lines and graduated circles](https://github.com/apwheele/crimepy/blob/main/notebooks/FoliumLinesCircles.ipynb)

## Serial crimes

Two modules for a series of crimes by one offender (or a few), with a simulator of burglary
series to try them on (`crimepy.linkage.simulate_series`):

 - `crimepy.geoprofile`: geographic profiling, where the offender most likely lives. Scores a grid
   by a journey-to-crime decay from each crime: negative exponential, truncated negative
   exponential, a buffer and plateau, Rossmo's CGT (Manhattan distance), or a curve calibrated on
   solved cases (`calibrate_distances`). Also centrographic estimates (mean center, center of
   minimum distance, Canter's circle), `hit_score` (the share of the area searched before the
   home), `profile_plot` (a static map of the surface), and `profile_map` (folium, on Esri's basemap, with `bands` coloring cumulative search ranks).
 - `crimepy.linkage`: case linkage. `pair_features` compares pairs of crimes (distance, days apart,
   time of day and day of week over each crime's window, matching categories, the Jaccard overlap
   of sets such as items taken, numeric differences), `fit_linkage` fits a logistic regression (or
   boosted trees) on solved pairs, `rank_series` ranks known series for one crime, and
   `cluster_series` groups unsolved crimes into likely series.

```python
from crimepy import geoprofile as gp, linkage as lk

crimes, offenders = lk.simulate_series(seed=7)
one = crimes[crimes["offender"] == "O01"]
profile = gp.geo_profile(one, x="x", y="y", method="negexp")   # sorted, most likely cell first
gp.hit_score(profile, (offenders.loc[0, "home_x"], offenders.loc[0, "home_y"]))
```

Both give leads for an analyst to read, not proof.

## Contiguous controls for the WDD

`crimepy.wdd.contiguous_control` draws one connected control area, outside a buffer around the treated place, whose monthly counts before the intervention track the treated area within Poisson noise. Among the areas that pass, it keeps the one nearest the treated area. `running_wdd` is the month-by-month counter of crimes prevented once that control is chosen. The solver is HiGHS (`pip install "crimepy-cdc[opt]"`).

The write-up and the city case studies are in [WDDControl](https://github.com/apwheele/WDDControl). The notebook uses the Queens case from that repo, Operation Restore Roosevelt on Roosevelt Avenue, with the census blocks and complaint counts saved under `notebooks/`.

## Fair camera siting

`crimepy.pmed.solve_cover` places K cameras to maximize crimes covered once each (Church and ReVelle's maximal covering problem). `max_minority` caps the minority share of residents living near the selected cameras, the same hard constraint as in allocating hot-spots patrol. Build the inputs with `CoverProblem`: a sparse cover matrix, crimes at each demand location, and the residents (total and minority) within range of each candidate site. This also needs the `[opt]` extra.

See [FairCameraSiting](https://github.com/apwheele/FairCameraSiting) for the Dallas street-network application.

## Drone search paths

`crimepy.pmed.plan_search` chooses several non-overlapping flight paths on a probability grid so the paths together cover as much probability as possible. Each path has a fixed length, moves to an 8-neighbor, and does not revisit a cell. `update_probability_after_no_detection` is the Bayesian update after a round that does not find the target. This needs OR-Tools (`pip install "crimepy-cdc[search]"`).

`SiteSelection` in the same module is a different problem: where to station drone bases. The paths are where a drone should fly once it is up. The formulation is in [optimal-search-drone-routing](https://github.com/apwheele/optimal-search-drone-routing).

## Stops and violent crime (SPPT)

`crimepy.sppt.sppt` compares two sets of points on the same areas: a chi-square test in each area, then a false-discovery adjustment (`q`). `Dif` is the second pattern's share of the city minus the first pattern's share. The Durham notebook counts 2024 vehicle stops and violent incidents (robbery, weapon offenses, homicide, sex offenses, aggravated assault) on a quarter-mile grid. The open-data extracts and a simplified city outline are in `notebooks/`. The hotspot map those weights come from is [DurhamHotspots](https://crimede-coder.com/graphs/DurhamHotspots).

## Small-sample day of week and Benford tests

`crimepy.exact.small_sample_test` builds the exact multinomial reference distribution for a small number of counts in bins. `test='G'` is the likelihood-ratio statistic, `'V'` is Kuiper's test (day of week is circular), `'Chi'` is Pearson's chi-square, and `'KS'` is the ptools Kolmogorov-Smirnov statistic. `benford_probs` and `leading_digits` set up a first-digit Benford test. `power_alternative` is the power at another set of probabilities. Ten events in seven bins is a few thousand compositions; the function refuses a distribution with more than `max_rows` rows (default 200,000).

The day-of-week paper is Wheeler (2016), Journal of Investigative Psychology and Offender Profiling. The Benford write-up is [Using the exact reference distribution for small sample Benford tests](https://andrewpwheeler.com/2017/03/31/using-the-exact-reference-distribution-for-small-sample-benford-tests/). The functions follow [ptools](https://github.com/apwheele/ptools).

## Synthetic control

`crimepy.synth` has the classic synthetic control (`fit_synth`: non-negative weights that sum to one) and the lasso synthetic control (`fit_lasso`, non-negative weights plus an intercept). `Synth` is the object the examples use: `suggest_alpha`, `fit`, `weights_table`, `effects`, `placebos`, `rolling`, `graph`, and `cumgraph`. `prep_longdata` turns a long panel into the wide table those functions expect.

A 95% conformal interval needs at least 19 pre-periods. The jackknife cumulative band draws each post period independently, and it is too narrow after the first post period. The placebo band is the one to read when the donor pool is large enough to run placebos.

This is the same code as [SynthPower](https://github.com/apwheele/SynthPower) and [SynthRTCI](https://github.com/apwheele/SynthRTCI). The original lasso walk-through is the [2023 blog post](https://andrewpwheeler.com/2023/10/04/synthetic-control-in-python-opioid-death-increases-in-oregon-and-washington/). The notebook fits Los Angeles theft rates around George Gascón taking office in December 2020. The city panel is `notebooks/la_theft.csv.zip`.

## Funnel charts

`crimepy.funnel.binomial_funnel` compares area rates when the denominators differ. The target defaults to the pooled proportion. The curves are a Clopper-Pearson interval for that proportion, from the inverse beta, which is the binomial form in Spiegelhalter (2005). `per=100000` reports the rate per 100,000. Small populations sit in a wide funnel. The notebook is the 2012 New York and Pennsylvania homicide chart from [Using funnel charts for monitoring rates](https://andrewpwheeler.com/2014/10/12/using-funnel-charts-for-monitoring-rates/). The agency file is `notebooks/NY_PA_homicide_2012.csv.zip`.

## Nearby chains

`crimepy.chain.NearChains` links events that fall inside a distance and a time window, then returns each connected chain. A lone event is left out. Pass the coordinate fields and the time field by name. The notebook runs it on Dallas robberies.

## HDBSCAN hotspots

`crimepy.geo.hdb_hotspots` clusters points with HDBSCAN and buffers them into polygons, the same shape of result as `db_hotspots`. HDBSCAN can keep a tight cluster and a loose one in the same pass. `distance` is the buffer drawn around the points. `min_cluster` is the smallest cluster that is returned. `selection="eom"` (the default) keeps the most stable groups, which on a whole city are often several miles wide. `max_cluster` splits a group that grows past a point count, and `selection="leaf"` keeps the smaller groups. Needs scikit-learn 1.3 or newer. The DBScan notebook compares the two on the same Dallas motor-vehicle thefts, with `max_cluster=400` so the areas stay local.

## Folium lines and graduated circles

`crimepy.geo.add_lines` draws a line layer. `add_circle_points` draws circles. Pass a column name as `radius` and each point gets its own size (pixels for `CircleMarker`, meters for `Circle`). The notebook builds a short made-up example in memory.

## Patrol districts and OR-Tools

`pmed.solve` uses HiGHS. `pmed.solve_ortools` solves the same model with OR-Tools CP-SAT (`pip install "crimepy-cdc[search]"`). On the four-cell test both return a weighted travel of 2.0, the districts are contiguous, and the workloads match. HiGHS finishes that model immediately. CP-SAT takes about a fifth of a second. HiGHS stays the solver to use. CP-SAT is there when you want to time it on a larger grid.

## Network graphs

`crimepy.network.network_graph` draws an interactive network (Cytoscape.js) from a networkx graph
or tables of links and nodes: drag nodes, zoom, click for details, find a node, change the layout.
It is the same code as the Vulcan Veil desktop app's network graphs.

```python
from crimepy.network import network_graph
network_graph(edges=edges, nodes=nodes, source="Source", target="Target", node_id="Id", color="Gang")
```

## Basemaps

Maps use Esri's basemaps by default (`crimepy.geo.ESRI_TILES`: street, light gray, dark gray,
imagery). They need no API key and work in a map saved as a file. `geo.esri_tiles` adds one to a
folium map, and `geo.esri_basemap` puts one under a static matplotlib map (contextily).

## Contributors

 - [Andrew Wheeler (@apwheele)](https://github.com/apwheele) — creator and maintainer
 - [agari (@routineactivity)](https://github.com/routineactivity) — scalable SPPT and GBTM functions and examples

## ToDo

Other additional methods *I may* add (if you want these, let me know):

 - network spillovers optimal assignment ([blog post](https://andrewpwheeler.com/2019/09/27/optimal-treatment-assignment-with-network-spillovers/))
 - network experiment design ([Notebook](https://github.com/apwheele/Blog_Code/blob/master/Python/NetworkExperiment/NetworkExperimentDesign.ipynb))
 - ?survey duplicates? ([Notebook](https://github.com/apwheele/Blog_Code/blob/master/Python/SurveyMatch/DupsSurvey.ipynb))
 - a nicer folium lines and circles example, with actual road routes and a CSLI series (the current notebook is a made-up pair of lines)

Suggestions are always welcome -- direct contributions are a better way to get the items you want in the codebase.

## Getting Started with Python

Don't know where to get started? Check out my introductory book on python for crime analysts, [Data Science for Crime Analysis with Python](https://crimede-coder.com/blogposts/2024/PythonDataScience)

![](https://crimede-coder.com/images/CoverPage.png)

## References

 - Wheeler, A. P. (2016). Tables and graphs for monitoring temporal crime trends: Translating theory into practical crime analysis advice. [*International Journal of Police Science & Management*, 18(3), 159-172](https://journals.sagepub.com/doi/abs/10.1177/1461355716642781). [Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2551472)

 - Wheeler, A. P. (2019). Creating optimal patrol areas using the p-median model. [*Policing: An International Journal*, 42(3), 318-333](https://www.emerald.com/insight/content/doi/10.1108/pijpsm-02-2018-0027/full/html). [Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3109791)

 - Wheeler, A. P., & Kovandzic, T. V. (2018). Monitoring volatile homicide trends across US cities. [*Homicide Studies*, 22(2), 119-144](https://journals.sagepub.com/doi/abs/10.1177/1088767917740171). [Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2977556)

 - Wheeler, A. P., McLean, S. J., Becker, K. J., & Worden, R. E. (2019). Choosing representatives to deliver the message in a group violence intervention. [*Justice Evaluation Journal*, 2(2), 93-117](https://www.tandfonline.com/doi/abs/10.1080/24751979.2019.1630661). [Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2934325)

 - Wheeler, A. P., & Ratcliffe, J. H. (2018). A simple weighted displacement difference test to evaluate place based crime interventions. [*Crime Science*, 7(1), 11](https://link.springer.com/article/10.1186/s40163-018-0085-5). (Crime Science is an open journal)

 - Wheeler, A. P., & Reuter, S. (2021). Redrawing hot spots of crime in Dallas, Texas. [*Police Quarterly*, 24(2), 159-184](https://journals.sagepub.com/doi/abs/10.1177/1098611120957948). [Preprint](https://www.crimrxiv.com/pub/wmelrli9)

 - Wheeler, A. P., Riddell, J. R., & Haberman, C. P. (2021). Breaking the chain: How arrests reduce the probability of near repeat crimes. [*Criminal Justice Review*, 46(2), 236-258](https://journals.sagepub.com/doi/abs/10.1177/0734016821999707). [Preprint](https://osf.io/7tazd/download)

 - Wheeler, A. P., Steenbeek, W., & Andresen, M. A. (2018). Testing for similarity in area‐based spatial patterns: Alternative methods to Andresen's spatial point pattern test. [*Transactions in GIS*, 22(3), 760-774](https://onlinelibrary.wiley.com/doi/abs/10.1111/tgis.12341). [Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111822)
