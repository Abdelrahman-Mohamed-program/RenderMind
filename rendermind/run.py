"""RenderMind, start to end, for one saved .blend:
    1 read the scene   2 plan   3 render anchors + check frames   4 RIFE on the check frames, compare
    5 decide           6 render the risky frames   7 RIFE makes the safe ones   8 report
    python run.py scene.blend --out FOLDER [--python PYTHON_WITH_PYTORCH] [--blender B] [--start A --end B] [--read-only]
FOLDER/frames holds the finished film, FOLDER/report.json the numbers, FOLDER/status.json the live progress."""
import argparse, csv, glob, json, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scheduler
READER = next(p for p in (HERE + "/reader", HERE + "/../core") if os.path.exists(p + "/scene_reader.py"))
ap = argparse.ArgumentParser()
ap.add_argument("blend"); ap.add_argument("--out", required=True); ap.add_argument("--python", default=sys.executable)
ap.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
ap.add_argument("--start", type=int); ap.add_argument("--end", type=int); ap.add_argument("--read-only", action="store_true")
ap.add_argument("--reader", choices=("small", "full"), default="small")      # full is faster with hundreds of objects or particles
a = ap.parse_args()
OUT = os.path.abspath(a.out); FR, TRY, W = OUT + "/frames", OUT + "/rife_checks", OUT + "/work"
for d in (FR, TRY, W):
    os.makedirs(d, exist_ok=True)
for p in ([] if a.read_only else glob.glob(FR + "/[0-9]*.png") + glob.glob(TRY + "/[0-9]*.png")) + [OUT + "/report.json"]:      # a re-run never mixes with old frames
    if os.path.exists(p):
        os.remove(p)


def status(step, text, **more):
    tmp = OUT + "/status.tmp"; json.dump(dict(step=step, text=text, **more), open(tmp, "w")); os.replace(tmp, OUT + "/status.json")
    print(f"[{step}/8] {text}", flush=True)


def stop(text):
    status(0, "STOPPED: " + text, failed=True); sys.exit(1)


def run(name, cmd, **kw):
    t = time.time(); log = f"{W}/{name}.log"
    with open(log, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=f, **kw).returncode
    if code:
        stop(f"{name} failed, see {log}")
    return time.time() - t


def blender(name, job):
    json.dump(job, open(f"{W}/{name}.json", "w"))
    t = run(name, [a.blender, "-b", a.blend, "-P", HERE + "/render_frames.py", "--", f"{W}/{name}.json"])
    missing = [f for f in job.get("frames", []) if not os.path.exists(f"{FR}/{f:04d}.png")]
    if missing or ("info" in job and not os.path.exists(job["info"])):
        stop(f"Blender did not finish {missing[:3]}, see {W}/{name}.log")
    return t


def rife(name, frames, out, compare):
    res = f"{W}/{name}_result.json"; json.dump(dict(frames=frames, folder=FR, out=out, compare=compare, result=res), open(f"{W}/{name}.json", "w"))
    t = run(name, [a.python, HERE + "/rife_step.py", f"{W}/{name}.json"])
    return {int(k): v for k, v in json.load(open(res))["db"].items()}, t


status(1, "Reading the scene")
began = time.time(); info_s = blender("info", dict(info=W + "/info.json")); i = json.load(open(W + "/info.json"))
first, last = a.start if a.start is not None else i["start"], a.end if a.end is not None else i["end"]
if not i["camera"]: stop("the scene has no camera")
if i["step"] != 1: stop("frame step must be 1")
if last - first < 4: stop("needs at least 5 frames")
read_s = info_s + run("reader", [a.python, READER + "/read_scene.py", a.blend, "--out", OUT + "/reader.csv", "--start", str(first), "--end", str(last), "--blender", a.blender, *(["--script", HERE + "/small_reader.py"] if a.reader == "small" else []),
                        "--res", f'{i["x"]}x{i["y"]}', "--res-pct", str(i["pct"])] + (["--keep-motion-blur"] if i["blur"] else []))
readings = {int(r["frame"]): r for r in csv.DictReader(open(OUT + "/reader.csv"))}

roles = scheduler.plan(first, last); now = [f for f in roles if roles[f] != "MAYBE"]; checks = [f for f in roles if roles[f] == "CHECK"]
status(2, f"Plan: {len(now) - len(checks)} anchors, {len(checks)} check frames, {len(roles) - len(now)} to decide")
if a.read_only:
    status(8, "Scene read. Nothing rendered", done=True); sys.exit()
status(3, f"Rendering {len(now)} frames"); t1 = blender("render_1", dict(frames=now, out=FR, times=W + "/times_1.json"))
status(4, f"RIFE tries the {len(checks)} check frames"); db, r1 = rife("rife_checks", checks, TRY, True)
choice = scheduler.decide(roles, readings, db); bad = [f for f in choice if choice[f][0] == "RENDER"]; safe = [f for f in choice if choice[f][0] == "RIFE"]
status(5, f"Decided: {len(safe)} frames to RIFE, {len(bad)} more to render")
t2 = r2 = 0
if bad:
    status(6, f"Rendering {len(bad)} risky frames"); t2 = blender("render_2", dict(frames=bad, out=FR, times=W + "/times_2.json"))
if safe:
    status(7, f"RIFE makes {len(safe)} frames"); _, r2 = rife("rife_make", safe, FR, False)
per = statistics.median(json.load(open(W + "/times_1.json")).values()); total = time.time() - began; full = per * len(roles)
with open(OUT + "/schedule.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["frame", "role", "made_by", "check_db", "why"])
    for k in sorted(roles):
        w.writerow([k, roles[k], "RIFE" if k in safe else "Blender", round(db[k], 2) if k in db else "", choice[k][1] if k in choice else ""])
rep = dict(frames=len(roles), rendered=len(roles) - len(safe), by_rife=len(safe), checks=len(checks), checks_passed=sum(v >= scheduler.PASS_DB for v in db.values()),
           seconds_total=round(total, 1), seconds_reader=round(read_s, 1), seconds_render=round(t1 + t2, 1), seconds_rife=round(r1 + r2, 1),
           render_per_frame=round(per, 2), full_render_estimate=round(full, 1), saved_pct=round(100 * (1 - total / full), 1))
json.dump(rep, open(OUT + "/report.json", "w"), indent=1)
status(8, f"Done: {len(safe)} of {len(roles)} frames by RIFE, {total:.0f} s, full render about {full:.0f} s, saved {rep['saved_pct']}%", done=True)
