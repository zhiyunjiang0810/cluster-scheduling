# GPU cluster scheduling experiments

How long does a job wait between submission and its first allocation of GPUs? These experiments compare scheduling policies on the same arrivals. They vary the resource model, the jobs already in the system when a policy changes, and the weight given to predicted work.

## Check the results offline

Run the following command from the repository root with Python 3.10 or later.

```sh
python -B verify.py
```

This check uses the Python standard library and the recorded outputs below. It requires no downloads or compilers. The weekly analysis runs in a temporary directory so that the original files stay intact. Keep Python assertions enabled.

| Experiment | Recorded outputs | What the check does |
|---|---|---|
| Resource models | [Runs](resource/runs.csv) and [factorial comparisons](resource/factorial.csv) | Divide each policy's mean wait by the mean wait under first-in, first-out (FIFO) with skipping on the same trace. Take the geometric mean over eight traces. |
| Initial state | [Policy switches](state/switches.csv) | Compare retaining and removing unfinished jobs at nominal load with a constant incumbent. The winning ranking changes in 13 of 42 comparisons. |
| Weekly decisions | [Weekly simulations](state/weekly/sim) | Select a policy using forecast waits, then evaluate it using actual waits. Rebuild 46 decisions, their scores and the service-time comparisons. |
| Priority weights | [Grid](weights/figure/signs.csv) and [sampled pairs](weights/data/pairs.csv) | Regenerate the random weights and check 2,003 paired comparisons. Of 18 rankings that win at every grid point, 9 lose at a sampled weight. |
| Screening | [Decision inputs](weights/screen) | Recompute the decisions for the original inputs and four perturbations. |

The two lines labeled `Resource ratios` summarize mean waiting time relative to FIFO with skipping. A ratio below one means that jobs wait less on average.

| Offered load | Shortest predicted job first | Ranked by predicted GPU work | Full adaptation |
|---|---:|---:|---:|
| 0.85 | 3.16 | 0.95 | 0.86 |
| 0.95 | 4.60 | 0.85 | 0.82 |

The middle column of policy results changes only the ranking. It uses the eight stored ratios for a strict queue, first feasible placement and infinite weight. The full adaptation also changes the queue, placement and weight. See [the replay settings](resource/DATA.md) for details.

## Replay from trace data

The repository contains aggregate results and simulation code. Obtain the raw logs from the [trace providers](resource/DATA.md). Work in a fresh copy to keep generated files separate from the recorded outputs.

### Resource models on Linux

In `resource`, follow DATA.md for trace preparation and training. Use a C++17 compiler. Build the simulation engines with the supplied scripts and also compile the flat engine. The example below uses Linux.

```sh
sh src/sim2/build.sh
g++ -O2 -std=c++17 src/sim2/clustersim_flat.cpp -o src/sim2/clustersim_flat
python3 replay.py acme_kalos
python3 replay.py
```

The first replay selects a single trace. The second uses all eight. The driver builds histories from the FIFO reference clock, recomputes test predictions and runs the three node-level variants. The recorded commands in runs.csv also cover other resource models. Policy switches use a separate predictor and completion histories.

### Policy switches on Windows

From the repository root, run `python state/prepare.py` on the seven unified traces other than Philly. This adapter builds the replay inputs in state/inputs/cutoff_inputs. It trains a histogram gradient boosting model on jobs completed by the first test arrival. Use scikit-learn 1.7.2, NumPy and pandas.

In Windows PowerShell with the .NET Framework 4 compiler, run the following from the repository root.

```powershell
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $csc /nologo /o+ /out:state\switch\Switch.exe state\switch\Switch.cs state\switch\History.cs state\switch\Trees.cs
& $csc /nologo /o+ /out:weights\Query.exe weights\engine\Query.cs weights\engine\History.cs weights\engine\Trees.cs
python state\switch\run.py 0 -1 1 -10 10
```

The switch driver writes one CSV per setting under state/switch/state. Its arguments are relative load offsets in parts per million. In switches.csv, b = 2, 3 and 4 denotes cuts at one quarter, one half and three quarters. F denotes the constant ranking and T the tree. Reset = 1 removes unfinished jobs.

### Weekly decisions on Windows

After preparing the seven core traces, replay the 24 eligible weeks in two stages.

```powershell
python state/weekly/sim/run.py forecast --core
python state/weekly/sim/run.py actual --core
```

Each command compares the new rows with the recorded rows and writes separate outputs prefixed with `core_`. The first checks 384 forecasts and the second checks 96 outcomes. The other 22 weeks come from two external logs. The offline check includes all 46 weeks. It recomputes checksums before scoring, which checks internal consistency only.

### Priority weights

After preparing the same inputs and compiling Query.exe above, run `python weights/replay.py acme_kalos`. Omit the trace argument to weights/replay.py to check all stored pairs against the simulator. The driver splits each trace into four blocks without separating simultaneous arrivals. In weights/figure, build.py enumerates subsets of the nine weights and calls pdfLaTeX to render the figure. The reusable sampling bound and stopping rule are in weights/pair_audit.py.

## Scope and integrity

The offline checks recompute selected results from recorded outputs. Simulator checks start from processed traces. The full pipeline from provider downloads has not been rerun end to end. The repository includes recorded results for the Polaris and MIT stress tests. Replaying those weeks requires additional external inputs. The external conversion scripts and some historical sensitivity runs are outside this release. Floating-point differences near ties can change the order of events.

On systems with GNU coreutils, run `sha256sum -c SHA256SUMS.txt` from the repository root to check the files before running the simulators.
