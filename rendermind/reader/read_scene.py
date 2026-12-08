"""Run the Scene Reader on one .blend with several Blenders side by side, each on
its own part of the shot, and join the CSVs. Same rows as a single run.
    python read_scene.py scene.blend --out reader.csv --start 1 --end 100 [--workers 3] [reader options]"""
import argparse, csv, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ap = argparse.ArgumentParser()
ap.add_argument("blend"); ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
ap.add_argument("--workers", type=int, default=3); ap.add_argument("--blender", default=BLENDER)
ap.add_argument("--script", default=f"{HERE}/scene_reader.py")         # or ../app/small_reader.py
a, extra = ap.parse_known_args()
t0 = time.time()
lo, hi = a.start + 1, a.end - 1                  # frames that have both neighbours
n = hi - lo + 1; k = max(1, min(a.workers, n // 10))
cut = [lo + n * i // k for i in range(k + 1)]
jobs = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(k):
        out = f"{tmp}/{i}.csv"; log = open(f"{tmp}/{i}.log", "w")
        jobs.append((out, log, subprocess.Popen([a.blender, "-b", a.blend, "-P", a.script, "--", "--out", out,
                     "--start", str(cut[i] - 1), "--end", str(cut[i + 1]), *extra], stdout=log, stderr=log)))
    rows = []
    with open(os.path.splitext(a.out)[0] + ".log", "w") as L:
        for out, log, p in jobs:
            p.wait(); log.close(); L.write(open(log.name).read())
            if not os.path.exists(out):
                sys.exit(f"a worker failed, see {L.name}")
            rows += list(csv.DictReader(open(out)))
        sec = time.time() - t0
        L.write(f"WALL {sec:.2f} s, {k} workers, Blender start included\n")
frames = [int(r["frame"]) for r in rows]
if frames != list(range(lo, hi + 1)):
    sys.exit(f"rows missing or doubled: got {len(frames)}, expected {n}")
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f"{os.path.basename(a.out)} {len(rows)} rows, {sec:.1f} s wall")
