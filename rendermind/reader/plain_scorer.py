"""
RenderMind - Complexity Scorer, plain code (no AI, no model library).

Input : one frame's row from the Scene Reader CSV. Never opens Blender or pixels.
Output: risk 0-100 and GENERATE / RENDER, plus the cause that decided it.

  1. measure each cause with a simple formula              (measures)
  2. look up how often frames like that broke RIFE         (table: none/low/mid/high)
     more of a cause is never allowed to count as safer
  3. frame risk = the worst cause ("worst") or the average ("average")
  4. more of a cause than was ever tested -> RENDER
  5. risk >= cut-off -> RENDER, else GENERATE

The table is plain counting, done by calibrate_plain.py, stored as readable JSON.

    python plain_scorer.py reader.csv --table plain_table.json --out decisions.csv
"""
import csv, json, math, argparse

CAUSES = {
    "reveal_speed": "areas being uncovered x speed",
    "hidden_both":  "areas hidden in both neighbour frames",
    "edge_speed":   "things moving differently side by side x speed",
    "cross_speed":  "moving objects crossing x speed",
    "small_fast":   "small objects moving more than their own size",
    "deform_speed": "shape changing x speed",
    "light_jump":   "light / sky / glow change",
    "particles":    "live particles",
    "id_change":    "share of the picture that switches object",
}


def measures(row):
    def g(c):
        try:
            v = float(row.get(c, 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if math.isnan(v) else v
    speed = g("travel_p95_px")
    return {
        "reveal_speed": g("occ_one_frac") * speed,
        "hidden_both":  g("occ_both_frac"),
        "edge_speed":   g("motion_edge_frac") * speed,
        "cross_speed":  math.log1p(g("moving_box_pairs")) * g("obj_travel_max_px"),
        "small_fast":   g("n_fast_small"),
        "deform_speed": g("nonrigid_frac") * speed,
        "light_jump":   g("light_energy_delta") + g("world_change") + g("emit_change"),
        "particles":    g("particles_alive"),
        "id_change":    g("id_change_frac"),
    }


def band(v, t):
    """0 none, 1 low, 2 mid, 3 high"""
    if v <= 0:
        return 0
    return 1 if v <= t["low"] else 2 if v <= t["mid"] else 3


def score(row, table):
    m = measures(row)
    for c, v in m.items():
        if v > table["causes"][c]["max_tested"]:
            return 100.0, c + " (more than ever tested)"
    pts = {c: table["causes"][c]["broke_pct"][band(v, table["causes"][c])] for c, v in m.items()}
    worst = max(pts, key=pts.get)
    risk = pts[worst] if table["combine"] == "worst" else sum(pts.values()) / len(pts)
    return risk, worst


def decide(row, table):
    risk, why = score(row, table)
    return risk, ("GENERATE" if risk < table["cutoff"] else "RENDER"), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--table", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    table = json.load(open(a.table))
    with open(a.csv) as f, open(a.out, "w", newline="") as o:
        w = csv.writer(o); w.writerow(["frame", "risk", "decision", "main_cause"])
        for r in csv.DictReader(f):
            risk, d, why = decide(r, table)
            w.writerow([r["frame"], round(risk, 1), d, why])


if __name__ == "__main__":
    main()
