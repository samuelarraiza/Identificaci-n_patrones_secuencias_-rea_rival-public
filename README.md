# Box Entry Sequence Analysis

**Final degree project (TFG)** — detecting every moment the ball enters the
opposition box, reconstructing the attacking sequence that led there,
classifying how it ended, and grouping those sequences into recurring tactical
patterns. The result is a web interface that a coach can navigate: pick a
pattern, see which matches it appears in, which players generate it, and what it
usually produces.

Built in the analytics department of a professional football club, against
tracking and event data from the Bepro API.

![Atlas of offensive patterns](docs/shots/atlas.png)

## What is and is not in this repository

This is a **public, anonymised copy**. The analysis code, the pipeline and the
full interface are here. The club's data is not, and neither is anything that
would identify it:

| Not included | Why |
|---|---|
| Tracking and event data (8 CSV) | Belongs to the club and to Bepro, not public |
| 198 pitch-control clips | Derived from real match footage |
| 22 player portraits | Personal data of identifiable people |
| Bepro HLS video URLs | Point at real match recordings |
| Real player names, teams, match IDs | Replaced throughout with `Mi Equipo`, `Equipo A`–`Equipo D`, `1001`–`1004` |
| Notebook outputs | Cleared — they contained squad names and match-level tables |

Everything you see in the screenshots was produced by
`scripts/generar_datos_demo.py`, which writes a `frontendStats.json` with the
**same schema as the real one** but invented players, rivals and randomly
generated values. It is enough to run the interface end to end; it is not real
analysis, and the numbers in it mean nothing.

The figures further down come from the clustering notebook and are methodology
plots only — variable names and model diagnostics, no player or team appears in
any of them.

## The problem

"We're getting into the box but not scoring" is a common thing to hear and a
hard thing to act on, because *getting into the box* is not one event. It is the
end of a sequence that may have started with a recovery in midfield or a goal
kick, that took two passes or eleven, down the left or through the middle,
against a settled block or in transition. Those are different problems with
different fixes.

So the work is: define the entry precisely enough to detect it automatically,
walk back from it to reconstruct what produced it, describe that with enough
variables to tell the cases apart, and then let clustering say which recurring
types actually exist rather than imposing categories in advance.

## Pipeline

**Ingestion** (`scripts/api_utils.py`, `scripts/pipeline_datos_partidos.py`)
Tracking and events downloaded from Bepro in chunks and reassembled — halves,
stoppage time and per-period offsets reconciled into one continuous timeline.

**Possession and pressure** (`scripts/calcular_presion_poseedor.py`)
Who has the ball at every frame, and how much pressure they are under. Pressure
is computed from the positions and closing speeds of nearby opponents, not just
raw distance.

**Support detection** (`scripts/detectar_apoyos_jugadas.py`)
Which teammates are a genuine passing option at each instant, classified by
function: *seguridad*, *continuidad*, *progresión*, *superación*.

**Sequence construction and outcome labelling**
Each box entry anchors a window backwards through the possession that produced
it. The sequence gets ~57 descriptors — number of passes, lane of entry, start
zone, verticality, pressure profile, supports generated versus used, opponents
inside the box — and an outcome label (goal, shot, cross with no contact, loss,
offside, foul won).

**Clustering** (`notebooks/clustering_secuencias_area.ipynb`)
The part the whole project hinges on. Standardise, reduce, cluster, and check the
result is real rather than an artefact of the method.

<p align="center">
  <img src="docs/pca-explained-variance.png" alt="PCA explained and cumulative variance" width="48%">
  <img src="docs/pca-loadings.png" alt="PCA loadings across the engineered features" width="33%">
</p>

The scree plot is the honest part of the story: with ~57 correlated descriptors
there is no clean elbow, and reaching 80% of the variance takes 18 components.
The loadings show why — the features are groups of related measurements (entry
lane, occupied zones, support types) rather than independent signals.

Because of that, the number of clusters is not chosen from a single metric.
K-Means, agglomerative and DBSCAN are all run, each with several diagnostics, and
Gaussian mixtures with four covariance types are compared on BIC and AIC:

<p align="center">
  <img src="docs/kmeans-k-diagnostics.png" alt="K-Means: elbow, silhouette, Calinski-Harabasz, Davies-Bouldin" width="48%">
  <img src="docs/agglomerative-k-diagnostics.png" alt="Agglomerative clustering diagnostics" width="48%">
</p>
<p align="center">
  <img src="docs/gmm-model-selection.png" alt="Gaussian mixture model selection by BIC and AIC" width="48%">
  <img src="docs/dbscan-eps-sweep.png" alt="DBSCAN: clusters and noise share as eps varies" width="48%">
</p>

DBSCAN is included precisely because it fails: across almost the whole `eps`
range it labels ~100% of the sequences as noise, and only produces clusters once
`eps` is large enough that the partition is meaningless. That is informative —
the sequences form one continuous cloud with density gradients, not separated
blobs. K-Means with k=7 is what the final taxonomy uses, agreeing with the
agglomerative silhouette peak.

**Seven patterns** come out of it, and they are what the interface is organised
around: crosses and set pieces from the left into a crowded box, combination play
down the right, combination play down the left against a dense block, vertical
and direct transitions, central entries with duels, elaborated progressions
finishing on the left, and crosses or set pieces from the right and centre.

## The interface

`web/` is a React + Vite application. It reads the exported statistics and lets
an analyst move between levels: the atlas of patterns, a pattern in detail, a
single match, a single player.

<p align="center">
  <img src="docs/shots/informe-general.png" alt="General report" width="48%">
  <img src="docs/shots/tipo-de-jugada.png" alt="Pattern detail" width="48%">
</p>
<p align="center">
  <img src="docs/shots/partido.png" alt="Match view" width="48%">
  <img src="docs/shots/jugador.png" alt="Player view" width="48%">
</p>

Note the interface anonymises as it renders — `Jugador N`, `Equipo rival N`. In
this public copy the underlying file is already anonymous too, which is the right
order: anonymising only at render time leaves the real names sitting in the
JavaScript bundle.

The deployed version also served pitch-control clips alongside each sequence, so
a coach could jump from a pattern straight to the footage. Those clips are not
in this repository, and the interface degrades gracefully without them.

## Running it

```bash
python -m pip install -r requirements.txt
python scripts/generar_datos_demo.py     # synthetic frontendStats.json

cd web
npm install
npx vite build && npx vite preview       # http://127.0.0.1:4173
```

Use `npx vite build` rather than `npm run build`: the packaged `prebuild` step
calls the Bepro export scripts, which need credentials this repository does not
carry.

To run against real data instead, set `BEPRO_API_KEY`, `BEPRO_EMAIL` and
`BEPRO_PASSWORD` in the environment and run `scripts/pipeline_datos_partidos.py`
followed by `scripts/generar_estadisticas_frontend.py`. Note that
`KNOWN_PLAYER_FIRST_NAMES` in that script is intentionally empty here — it held
the real squad list and is only used to split names in photo filenames.

## Stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · seaborn ·
mplsoccer · React · Vite · React Router · D3 · Framer Motion · Vercel

## Layout

```
scripts/api_utils.py                    Bepro connection and download
scripts/pipeline_datos_partidos.py      full pipeline: raw data → clusters → outcomes
scripts/calcular_presion_poseedor.py    pressure on the ball carrier
scripts/detectar_apoyos_jugadas.py      support detection and classification
scripts/generar_estadisticas_frontend.py  export consumed by the web app
scripts/generar_videos_apoyos_partido*.py pitch-control clip rendering
scripts/generar_datos_demo.py           synthetic data generator (this copy only)
notebooks/                              exploration, modelling, validation
web/                                    React + Vite interface
docs/                                   figures and screenshots used here
```

## Note

Report, code comments and interface are in Spanish, which is how the project was
written and delivered. This README is the English summary.
