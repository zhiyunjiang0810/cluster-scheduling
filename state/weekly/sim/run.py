"""Build and run a single phase. Requires Python >=3.9, .NET Framework csc."""
from pathlib import Path
import argparse, csv, concurrent.futures as ft, subprocess, sys, os
from collections import defaultdict

SIM = Path(__file__).resolve().parent
ROOT = SIM.parents[1]
BASE = ROOT / "switch"
INPUT = ROOT / "inputs" / "cutoff_inputs"
TRACES = sorted(INPUT.glob("*.bin")) + [BASE / "ext1" / "polaris.bin",
                                        BASE / "ext2" / "normal" / "whole" / "gaia.bin"]
EXPECTED = dict(acme_kalos=2, acme_seren=2, helios_earth=5, helios_saturn=5,
                helios_uranus=6, helios_venus=4, pai=0, polaris=14, gaia=8)

def build():
    switch = (BASE / "Switch.cs").read_text()
    original = switch[switch.index(" void Set("):switch.index(" void Enqueue(")]
    assert original in (SIM / "Roll.cs").read_text(), "The queue/placement/expiry kernel changed."
    csc = os.environ.get("CSC", r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
    subprocess.run([csc, "/nologo", "/o+", "/target:exe", "/out:Roll.exe", "Roll.cs",
                    BASE / "History.cs", BASE / "Trees.cs"], check=True, cwd=SIM)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["forecast", "actual"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--core", action="store_true", help="Replay the seven core logs and compare them with the recorded rows. Writes separate output files.")
    options = parser.parse_args()
    mode = options.phase
    core = set(EXPECTED) - {"gaia", "polaris"}
    traces = [p for p in TRACES if p.stem in core] if options.core else TRACES
    required = core if options.core else set(EXPECTED)
    missing = required - {p.stem for p in traces if p.is_file()}
    if missing:
        parser.error("Missing inputs: " + ", ".join(sorted(missing)) +
                     ". Run state/prepare.py and use --core to omit external stress tests.")
    build()
    name = "core_" + mode if options.core else mode
    out = SIM / name
    out.mkdir(exist_ok=True)
    assert {t.stem for t in traces} == required
    lags = [1, 2, 3, 4] if mode == "forecast" else [0]
    def run(trace):
        path = out / (trace.stem + ".csv")
        with (out / (trace.stem + ".log")).open("w") as log:
            subprocess.run([SIM / "Roll.exe", mode, trace, path], cwd=SIM, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            assert len(rows) == EXPECTED[trace.stem] * len(lags) * 4
            groups = defaultdict(list)
            for r in rows:
                assert r["trace"] == trace.stem and int(r["lag"]) in lags
                assert int(r["single_n"]) + int(r["multi_n"]) == int(r["n"])
                assert int(r["n"]) == 0 or abs(float(r["mean"]) * int(r["n"]) -
                    float(r["sumwait"])) < 1e-5
                groups[r["week"],r["lag"]].append(r)
            for key, group in groups.items():
                assert {(r["reset"],r["policy"]) for r in group} == {
                     ("0","F"),("0","T"),("1","F"),("1","T")}
                for field in "cut running queued occupied missing n sumwork single_n multi_n".split():
                    assert len({r[field] for r in group}) == 1
            print(mode, trace.stem, len(rows), flush=True)
            return reader.fieldnames, rows
    with ft.ThreadPoolExecutor(max_workers=options.workers) as pool:
        tables = list(pool.map(run, traces))
    with (SIM / (name + ".csv")).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=tables[0][0])
        writer.writeheader()
        for fields, rows in tables:
            assert fields == tables[0][0]
            writer.writerows(rows)

    if options.core:
        with (SIM / (mode + ".csv")).open(newline="") as fh:
            expected = [r for r in csv.DictReader(fh) if r["trace"] in core]
        actual = [r for _, rs in tables for r in rs]
        if actual != expected:
            raise ValueError("Replayed rows differ from the archive. Inspect " + name + ".csv")
        print("Matched", len(actual), "archived core rows for", mode)

if __name__ == "__main__":
    main()
