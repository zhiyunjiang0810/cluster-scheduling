"""Add exact histograms to a copy of Roll.cs and compare against actual.csv.

Run only after run.py actual. Roll.cs and its output are never modified.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, math, os, subprocess
from collections import defaultdict
from run import ROOT, BASE, SIM, TRACES

def build_hist():
    source = (SIM / "Roll.cs").read_text()
    def insert(needle, code):
        nonlocal source
        assert source.count(needle) == 1
        source = source.replace(needle, code)
    insert(" string Drain(int old,double cut,bool due){", """
 static StreamWriter histfile;
 static void Record(string prefix, string group, List<double> values) {
  values.Sort();
  for(int i=0;i<values.Count;){
   int k=i+1;
   while(k<values.Count&&values[k]==values[i])k++;
   histfile.WriteLine(Csv(prefix,group,Num(values[i]),k-i));
   i=k;
  }
 }
 string Drain(int old,double cut,bool due,string prefix){""")
    insert("  return Csv(all.Count,", """
  Record(prefix,"single",single); Record(prefix,"multi",multi);
  return Csv(all.Count,""")
    insert("b.Drain(reset?0:old.Length,cut,due);",
           "b.Drain(reset?0:old.Length,cut,due,Csv(data.name,week,reset?1:0,rank));")
    insert("  using(var file=new StreamWriter(args[2])) {", """
  if(args[0]!="actual")throw new Exception("histogram mode requires actual");
  using(histfile=new StreamWriter(args[2]+".hist"))
  using(var file=new StreamWriter(args[2])) {
   histfile.WriteLine("trace,week,reset,policy,group,wait,count");""")
    (SIM / "RollHist.cs").write_text(source)
    csc = os.environ.get("CSC", r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
    subprocess.run([csc, "/nologo", "/o+", "/target:exe", "/out:RollHist.exe",
                    "RollHist.cs", BASE / "History.cs", BASE / "Trees.cs"], check=True, cwd=SIM)

def main():
    assert (SIM / "actual.csv").is_file(), "Run the unmodified actual phase first."
    build_hist()
    folder = SIM / "histograms"
    folder.mkdir(exist_ok=True)
    def replay(trace):
        path = folder / (trace.stem + ".csv")
        with (folder / (trace.stem + ".log")).open("w") as log:
            subprocess.run([SIM / "RollHist.exe", "actual", trace, path],
                           cwd=SIM, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert path.read_bytes() == (SIM / "actual" / path.name).read_bytes(), path.name
        return Path(str(path) + ".hist")
    with ThreadPoolExecutor(max_workers=6) as pool:
        tables = list(pool.map(replay, TRACES))
    keys = "trace week reset policy".split()
    def rowkey(r): return tuple(r[k] for k in keys)
    distributions = defaultdict(list)
    with (SIM / "hist.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys + ["group", "wait", "count"])
        writer.writeheader()
        for table in tables:
            with table.open(newline="") as f:
                for row in csv.DictReader(f):
                    writer.writerow(row)
                    distributions[rowkey(row), row["group"]].extend([float(row["wait"])] * int(row["count"]))
    def quantile(xs):
        xs = sorted(xs)
        pos = (len(xs)-1)*.99
        i = int(pos)
        return xs[i] + (xs[min(i+1, len(xs)-1)]-xs[i])*(pos-i)
    with (SIM / "actual.csv").open(newline="") as f:
        totals = list(csv.DictReader(f))
    assert len(totals) == 46 * 4
    for row in totals:
        groups = [distributions[rowkey(row), group] for group in ("single", "multi")]
        for prefix, waits in zip(("single_", "multi_", ""), groups + [groups[0] + groups[1]]):
            assert len(waits) == int(row[prefix+"n"])
            q = row[prefix+"p99"]
            assert q == "" if not waits else math.isclose(float(q), quantile(waits), rel_tol=1e-13, abs_tol=1e-10)
        assert math.isclose(sum(groups[0])+sum(groups[1]), float(row["sumwait"]), rel_tol=1e-12)
    print("Matched all 184 branch summaries byte-for-byte. Histogram counts, sums and tails verified.")

if __name__ == "__main__":
    main()
