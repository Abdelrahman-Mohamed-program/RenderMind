"""RenderMind - Render Scheduler. Plain Python, no AI, no Blender.

Step 1, plan():    before rendering
    ANCHOR   every 2nd frame. Always rendered. RIFE needs a real frame on each side.
    CHECK    every 5th frame in between. Rendered too, and RIFE also makes it, so we can compare.
    MAYBE    all the others. Decided in step 2.

Step 2, decide():  after the check frames are compared
    A MAYBE frame goes to RIFE only if
      1. RIFE passed (35 dB or more) on the check frame before it AND the one after it
      2. the Scene Reader finds nothing stronger than on the check frames RIFE passed
      3. no repeating pattern (checkerboard, stripes) moves half a repeat or more
    If not, it is rendered.

Rules 2 and 3 are the first version of the Complexity Scorer.
"""
import os, sys
for _p in ("reader", "../core"):
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), _p))
from plain_scorer import measures, CAUSES

CHECK_EVERY = 5
PASS_DB = 35.0
PATTERN_MAX = 0.01        # share of the picture


def plan(first, last):
    """{frame: "ANCHOR" / "CHECK" / "MAYBE"}"""
    between = list(range(first + 1, last, 2))
    roles = {f: "ANCHOR" for f in range(first, last + 1)}
    for i, f in enumerate(between):
        is_check = i % CHECK_EVERY == 0 or f == between[-1]
        roles[f] = "CHECK" if is_check else "MAYBE"
    return roles


def decide(roles, readings, check_db):
    """readings: {frame: Scene Reader row}, check_db: {check frame: dB of RIFE against the real render}
    Returns {MAYBE frame: ("RIFE" or "RENDER", why)}"""
    checks = sorted(f for f in roles if roles[f] == "CHECK")
    passed = [f for f in checks if check_db[f] >= PASS_DB]
    limit = {}
    for cause in CAUSES:
        limit[cause] = max([measures(readings[f])[cause] for f in passed], default=0.0)

    out = {}
    for f in sorted(f for f in roles if roles[f] == "MAYBE"):
        before = max(c for c in checks if c < f)
        after = min(c for c in checks if c > f)
        now = measures(readings[f])
        too_much = [CAUSES[c] for c in CAUSES if now[c] > limit[c]]
        if before not in passed or after not in passed:
            out[f] = ("RENDER", "RIFE failed on a check frame next to it")
        elif too_much:
            out[f] = ("RENDER", "more than on the passed check frames: " + too_much[0])
        elif float(readings[f].get("pattern_slip_frac", 0)) > PATTERN_MAX:
            out[f] = ("RENDER", "a repeating pattern moves too far")
        else:
            out[f] = ("RIFE", "looks safe")
    return out
