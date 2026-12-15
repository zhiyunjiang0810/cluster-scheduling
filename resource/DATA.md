# Trace preparation and build instructions

## 1. Environment used

| item | version |
|---|---|
| machine | 2 cores of an Intel Xeon at 2.3 GHz, 8 GB memory, no GPU |
| OS | Ubuntu 24.04.5 LTS |
| compiler | g++ 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1), `-O2 -std=c++17` |
| Python | 3.13.18 |
| Python packages | NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, LightGBM 4.7.0, matplotlib 3.11.2 (figures only) |

The experiments use fixed seeds. The main LightGBM run uses seed 1. The prediction checks use seeds 1 through 5. Install pyarrow for Philly preprocessing.

## 2. Data: sources and how to download them

Extract the Philly files into data/raw/philly/ex/trace-data/, Helios into data/raw/helios/unz/data/, Acme into data/raw/acme/repo/ and PAI into data/raw/pai/. Run commands from resource/.

The public traces require about 11 GB of raw downloads. Extract the four PAI tables as headerless CSV files named after the tables below, each with a `.csv` extension.

| trace(s) | source | version used |
|---|---|---|
| Philly | https://github.com/msr-fiddle/philly-traces (`trace-data.tar.gz`, Git LFS) | commit 29a1b87f (30 Aug 2019); tarball SHA-256 2037ccf63a725a02be718b0e1aeee6142c90b7f62d0d849295120e9f6ba13d2c |
| Helios Venus, Earth, Saturn, Uranus | https://github.com/S-Lab-System-Group/HeliosData (`data.zip`) | commit 159f0cae (27 Sep 2022) |
| Acme Seren, Kalos | https://github.com/InternLM/AcmeTrace | commit 6d6ac9cd (12 Mar 2024) |
| PAI | https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020; tables from https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/ (`pai_job_table`, `pai_task_table`, `pai_group_tag_table`, `pai_machine_spec`) | v2020 |

```
python3 src/data/normalize_trace.py       # requires pyarrow
python3 src/data/philly_build.py          # -> data/unified/philly/{jobs,nodes}.csv, meta.json
python3 src/data/helios_acme_build.py     # -> data/unified/helios_*/, acme_*/
python3 src/data/pai_build.py             # -> data/unified/pai/
for t in philly helios_venus helios_earth helios_saturn helios_uranus acme_seren acme_kalos pai; do
  python3 src/pred/predict.py data/unified/$t          # LightGBM (seed 1) and last-two -> columns p_lgbm, p_hist
  python3 src/pred/predict_seeds.py $t                 # LightGBM seeds 1-5 -> data/derived/predseed/
done
```
Each `meta.json` records the filters applied and the counts of kept and dropped jobs.

## 3. Build and test the simulators

```
sh src/sim2/build.sh && python3 src/sim2/tests/run_tests.py     # cluster simulator (L1-L4), 45 tests + independent checker
g++ -O2 -std=c++17 src/sim2/clustersim_flat.cpp -o src/sim2/clustersim_flat
sh src/sim3/build.sh                                            # same simulator plus fair share and other options
sh src/fluid2/build.sh && python3 src/fluid2/tests/run_tests.py # single machine with preemption (L0)
sh src/psim/build.sh                                            # pool with preemption
```
`clustersim_flat` gives the same output as `clustersim` and is much faster when there is no scan bound
(`--window 1000000000`).

## 4. Compare the three cluster policies

Run `python3 replay.py` from this directory after following the steps above. For a single trace, use `python3 replay.py acme_kalos`. The final rows report ratios for direct SPJF, work only, and the full adaptation, in that order. Only the eight-trace run gives the geometric means across the full trace set.

The FIFO replay with skipping supplies test completion histories for all three rankings at each load. The work-only variant uses infinite weight, a strict queue and first feasible placement. The full adaptation uses weight 16, EASY reservations, packing and doubled time estimates.

Use a fresh working copy when changing the raw inputs or model parameters. The common-history preparation steps reuse previously generated reference histories and predictions.

