"""
RenderMind - Scene Reader  (module 1 of 2)

Reads a .blend BEFORE anything is rendered and writes one CSV row per frame N,
describing what frame interpolation would face if N were generated from N-1
and N+1. It knows nothing about risk or thresholds. That is the job of the
Complexity Scorer (complexity_scorer.py), which only reads this CSV.

    .blend --> [Scene Reader] --> scene_reader.csv --> [Complexity Scorer] --> risk per frame

HOW IT MEASURES
    Each frame, a grid of camera rays (default 160x90, about one per 8x8 px at
    1280x720) is cast into the evaluated scene. Each ray gives: which object,
    which face, how far. That grid is a coarse "ID + depth buffer".

    Every hit point at frame N is then followed to N-1 and N+1:
      rigid objects     through the object's matrix
      deforming meshes  through the same face's centre (if the face count is stable)
      changing topology marked untracked (fluid surfaces, remeshers)
      background        a direction at infinity, moved by camera rotation only
    and projected to screen pixels with the real camera at that frame.

    From that, per cell:
      travel            screen px moved between N-1 and N+1
      mid deviation     how far N sits from the straight line between N-1 and N+1
      occluded          the point is hidden (or off screen) at N-1 and/or N+1,
                        checked against that frame's depth buffer. A point seen
                        at N but hidden in an anchor is a disocclusion: the
                        interpolator has to invent it or take it from one side.

OUTPUT COLUMNS (fractions are of the whole frame unless said otherwise)
    frame
    travel_mean_px, travel_p95_px, travel_max_px      screen motion N-1 -> N+1
    moving_frac, fast_frac                            travel > 1 px, > 20 px
    middev_mean_px, middev_p95_px, middev_max_px      straight-line error at N
    occ_prev_frac, occ_next_frac                      visible at N, hidden at N-1 / N+1
    occ_one_frac, occ_both_frac                       hidden in exactly one / both anchors
    out_of_view_frac                                  leaves the frame in an anchor
    id_change_frac                                    ID buffer differs N-1 vs N+1
    motion_edge_frac                                  object boundary with > 2 px flow jump
    overlap_frac                                      area under >=2 object boxes, one moving
    hit_frac, n_objects, n_moving_objects
    depth_min, depth_max, depth_log_range             scene units, of visible geometry
    dof, fstop, focus_dist, coc_mean_px, coc_p95_px, coc_moving_px
    glass_frac, emit_frac, volume_frac                screen area of those materials
    unhit_frac, unhit_travel_px, unhit_middev_px      grease pencil / hair / volumes: rays
                                                      cannot hit them. Hair: strand sample
                                                      points; others: bounding box only
    untracked_frac                                    hit, but motion unknown
    obj_travel_max_px, obj_middev_max_px              per-object box corners (sees thin
                                                      objects the grid misses)
    n_fast_small, fast_small_frac                     objects moving further than their own
                                                      screen size between the anchors
    occ_self_frac                                     an object hiding part of itself (cloth
                                                      folds), 3D test on the hit position
    nonrigid_p95_px, nonrigid_frac                    deformation beyond the object's rigid move
    moving_box_pairs, moving_box_overlap_frac         moving objects' screen boxes crossing
    n_small_moving                                    moving objects under 32 px on screen
    n_contacts                                        moving objects whose 3D boxes touch another
    world_change, emit_change                         background / emission strength changing
    particles_alive                                   live emitter particles
    cam_move, cam_rot_deg
    light_energy_delta, light_color_delta, light_nonlinear
    motion_blur, fps
    selftest_reproj_px                                re-projection error of frame N hits
                                                      onto their own cells; should be ~0

RUN
    blender -b scene.blend -P scene_reader.py -- --out reader.csv
    options: --grid 160x90  --start N --end N
             --res 1280x720 --res-pct 100   (default: what render_scene.py forced)
             --keep-motion-blur             (default: off, as render_scene.py forced)
             --no-auto-camera               (default: add the same orbit camera
                                             render_scene_v4.py adds when none exists)

LIMITS (known, not hidden)
    * The grid is coarse. Thin things (hair strands, chain links far away) can
      fall between rays.
    * Self-occlusion inside one object is only caught when large (depth 10% off).
    * Deforming faces are followed by face centre, so face rotation is ignored.
    * Grease pencil, hair curves and volumes are not ray-hittable here: only
      their projected bounding box is measured (unhit_*).
"""

import bpy
import sys
import os
import csv
import math
import time
import argparse
from collections import deque

import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reader_sensors import Sensors, sensor_features, match_render, hidden_now, all_fcurves, copy_sources, copies_now, place, trees

FAST_PX = 20.0          # a descriptive bin, not a fitted threshold
MOVE_PX = 1.0
EDGE_JUMP_PX = 2.0

DEFORM_MODS = {"ARMATURE", "CLOTH", "SOFT_BODY", "LATTICE", "MESH_DEFORM",
               "SIMPLE_DEFORM", "HOOK", "SURFACE_DEFORM", "CORRECTIVE_SMOOTH",
               "LAPLACIANDEFORM", "WARP", "WAVE", "CAST", "CURVE", "SHRINKWRAP",
               "NODES", "FLUID", "OCEAN", "DYNAMIC_PAINT", "DISPLACE",
               "SMOOTH", "LAPLACIANSMOOTH", "EXPLODE", "SKIN", "REMESH",
               "MULTIRES", "SUBSURF", "MESH_CACHE", "MESH_SEQUENCE_CACHE",
               "PARTICLE_INSTANCE", "BOOLEAN", "SOLIDIFY", "WELD", "SCREW"}
GEOM_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
UNHIT_TYPES = {"GREASEPENCIL", "GPENCIL", "CURVES", "VOLUME", "POINTCLOUD"}


# ------------------------------------------------------------------ args
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="scene_reader")
    p.add_argument("--out", default=None)
    p.add_argument("--grid", default="160x90")
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--res-pct", type=int, default=100)
    p.add_argument("--keep-motion-blur", action="store_true")
    p.add_argument("--dump", default=None, help="save what was seen at each frame (npz), for overlays")
    p.add_argument("--no-cull", action="store_true", help="slow path, to check the fast one")
    p.add_argument("--no-auto-camera", action="store_true")
    p.add_argument("--auto-camera-frame", type=int, default=None,
                   help="frame the scene was on when render_scene_v4 added its "
                        "camera (the camera is aimed at the bounding box AT THAT "
                        "frame). 10_cushion: 32, recovered from settings.txt's "
                        "distance 9.84 - see README")
    return p.parse_args(argv)


# ------------------------------------------------------- camera (copied)
def add_camera_if_missing(scene):
    """Same logic as render_scene_v4.add_camera_if_missing (that file runs its
    main() on import, so it cannot be imported). Keep the two in sync."""
    if scene.camera is not None and scene.camera.type == "CAMERA":
        return None
    existing = [o for o in scene.objects if o.type == "CAMERA"]
    if existing:
        scene.camera = existing[0]
        return f"no camera set, using existing '{existing[0].name}'"
    pts = [ob.matrix_world @ Vector(c) for ob in scene.objects
           if ob.type == "MESH" and not ob.hide_render for c in ob.bound_box]
    if not pts:
        return "NO CAMERA and nothing to aim at"
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (lo + hi) / 2.0
    dist = max((hi - lo).length / 2.0, 0.001) * 3.0
    target = bpy.data.objects.new("RenderMind_CamTarget", None)
    target.location = centre
    scene.collection.objects.link(target)
    cam = bpy.data.objects.new("RenderMind_Camera", bpy.data.cameras.new("RenderMind_Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    elev = math.radians(25.0)
    orbit = 25.0
    for frame, ang in ((scene.frame_start, -orbit / 2), (scene.frame_end, orbit / 2)):
        a = math.radians(ang)
        cam.location = centre + Vector((dist * math.cos(a) * math.cos(elev),
                                        dist * math.sin(a) * math.cos(elev),
                                        dist * math.sin(elev)))
        cam.keyframe_insert("location", frame=frame)
    ad = cam.animation_data
    if ad and ad.action:
        fcs = getattr(ad.action, "fcurves", None)
        if fcs is None:
            fcs = [fc for l in getattr(ad.action, "layers", [])
                   for s in getattr(l, "strips", [])
                   for cb in getattr(s, "channelbags", [])
                   for fc in getattr(cb, "fcurves", [])]
        for fc in fcs:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return f"ADDED orbit camera at distance {dist:.2f} (as render_scene_v4 did)"


# ------------------------------------------------------- materials
def volume_only(mat):
    """True when the material has a volume shader and no surface shader: the
    renderer sees through its boundary, so rays must pass through it too."""
    if mat is None or mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        if node.bl_idname == "ShaderNodeOutputMaterial" and node.is_active_output:
            return (not node.inputs["Surface"].is_linked) and node.inputs["Volume"].is_linked
    return False


def material_flags(mat):
    glass = glow = volume = False
    if mat is None or mat.node_tree is None:
        return glass, glow, volume
    out = mat.node_tree.nodes
    for node in out:
        t = node.bl_idname
        if t in ("ShaderNodeVolumeScatter", "ShaderNodeVolumeAbsorption",
                 "ShaderNodeVolumePrincipled", "ShaderNodeVolumeCoefficients"):
            volume = True
        elif t == "ShaderNodeEmission":
            glow = True
        elif t in ("ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction",
                   "ShaderNodeBsdfTransparent"):
            glass = True
        elif t == "ShaderNodeBsdfPrincipled":
            for key, flag in (("Transmission Weight", "g"), ("Transmission", "g"),
                              ("Emission Strength", "e")):
                inp = node.inputs.get(key)
                if inp is None:
                    continue
                on = inp.is_linked
                if not on:
                    try:
                        on = float(inp.default_value) > 0.01
                    except (TypeError, ValueError):
                        on = False
                if flag == "g":
                    glass |= on
                else:
                    # emission needs a non-black colour too
                    col = node.inputs.get("Emission Color") or node.inputs.get("Emission")
                    if col is not None and not col.is_linked:
                        try:
                            on = on and max(col.default_value[:3]) > 0.01
                        except TypeError:
                            pass
                    glow |= on
    return glass, glow, volume


# ------------------------------------------------------- scene inventory
class Inventory:
    def __init__(self, scene):
        self.names, self.flags, self.deform, self.unhit = [], [], [], []
        self.passthru = set()
        self.emit_objects = []
        self.extra = 0
        self.sources, self.direct = copy_sources(scene)
        # sources that are hidden, or in no collection of the scene, but still drawn as
        # copies: listed last, so every other object keeps its number and its markers
        late = []

        def off(ob):
            return ob.hide_render and not any(fc.data_path == "hide_render" for fc in all_fcurves(ob.animation_data))
        for ob in scene.objects:
            if off(ob):
                if ob.name in self.direct and ob.type in GEOM_TYPES:
                    late.append(ob)
        inscene = set(scene.objects.keys())
        late += [bpy.data.objects[n] for n in sorted(self.sources - inscene) if bpy.data.objects[n].type in GEOM_TYPES]
        lateset = {o.name for o in late}
        # sources switched off for the render themselves, or only in switched-off collections
        self.dead_src = {n for n in self.sources if bpy.data.objects[n].hide_render or
                         all(c.hide_render for c in bpy.data.objects[n].users_collection)}
        for ob in [o for o in scene.objects if not off(o)] + late:
            if ob.type in GEOM_TYPES:
                g = e = v = False
                for slot in ob.material_slots:
                    a, b, c = material_flags(slot.material)
                    g |= a; e |= b; v |= c
                mods = {m.type for m in getattr(ob, "modifiers", [])}
                for m in getattr(ob, "modifiers", []):
                    if m.type == "FLUID" and getattr(m, "fluid_type", "") == "DOMAIN":
                        ds = m.domain_settings
                        if getattr(ds, "domain_type", "") == "GAS":
                            v = True
                deform = (ob.type != "MESH" or bool(mods & DEFORM_MODS)
                          or bool(getattr(ob.data, "shape_keys", None))
                          or (ob.parent is not None and ob.parent.type == "ARMATURE"))
                mats = [sl.material for sl in ob.material_slots if sl.material]
                if mats and all(volume_only(m) for m in mats):
                    self.passthru.add(ob.name)
                    self.unhit.append(ob.name)      # measured by its box
                    continue
                self.names.append(ob.name)
                self.flags.append((g, e, v))
                if ob.name in lateset:
                    self.extra += 1
                    self.deform.append(deform)
                    continue
                if e:
                    self.emit_objects.append(len(self.names) - 1)
                self.deform.append(deform)
                # hair particle systems are curves the rays cannot hit
                for ps in getattr(ob, "particle_systems", []):
                    if ps.settings.type == "HAIR" and ps.settings.render_type == "PATH":
                        self.unhit.append(ob.name)
            elif ob.type in UNHIT_TYPES:
                self.unhit.append(ob.name)
        self.index = {n: i for i, n in enumerate(self.names)}
        # one flat sky colour: the camera turning does not move anything you can see in it
        w = scene.world
        self.plain_sky = w is None or w.node_tree is None or not any(
            n.bl_idname.startswith("ShaderNodeTex") and n.bl_idname != "ShaderNodeTexCoord" or
            n.bl_idname in ("ShaderNodeVolumePrincipled", "ShaderNodeVolumeScatter") or
            (n.bl_idname == "ShaderNodeBackground" and (n.inputs["Color"].is_linked or n.inputs["Strength"].is_linked))
            for t in trees(w.node_tree) for n in t.nodes)
        self.flags = np.array(self.flags, dtype=bool).reshape(-1, 3)


# ------------------------------------------------------- per-frame state
def mat_np(m):
    return np.array([list(r) for r in m], dtype=np.float64)


class StillWorld:
    """Everything that is not moving, joined into ONE ray tree in world space, so a
    ray tests it once instead of once per object. Checked every frame: an object
    that changes is taken out and the tree rebuilt (given up after 3 rebuilds)."""
    MAX_TRIS = 1500000

    def __init__(self):
        self.sig, self.names, self.tree, self.map = {}, set(), None, None
        self.builds, self.off = 0, False
        self.curves = {}

    @staticmethod
    def coords(me):
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        return v

    def update(self, objs, inv):
        """objs: name -> (mesh, world Matrix). Names joined in the tree afterwards."""
        if self.off:
            return set()
        same = set(); new = {}
        for n, (me, M) in objs.items():
            i = inv.index.get(n)
            v = self.coords(me) if i is None or inv.deform[i] else len(me.vertices)
            old = self.sig.get(n)
            if old is not None and old[0] == M and (np.array_equal(old[1], v)):
                same.add(n); new[n] = old
            else:
                new[n] = (M.copy(), v)
        self.sig = new
        if self.tree is not None and self.names <= same:
            return self.names
        if len(same) < 20:
            self.tree = None; self.names = set()
            return self.names
        if self.builds >= 4:
            self.off = True; self.tree = None; self.names = set()
            return self.names
        keep = self.names & same if self.tree is not None else same
        V, T, own, face, nv, nt = [], [], [], [], 0, 0
        for n in sorted(keep):
            me, M = objs[n]
            me.calc_loop_triangles(); k = len(me.loop_triangles)
            nt += k
            if nt > self.MAX_TRIS:
                self.off = True; self.tree = None; self.names = set()
                return self.names
            t = np.empty(k * 3, np.int32); me.loop_triangles.foreach_get("vertices", t)
            f = np.empty(k, np.int32); me.loop_triangles.foreach_get("polygon_index", f)
            v = self.coords(me).reshape(-1, 3).astype(float)
            V.append((np.c_[v, np.ones(len(v))] @ mat_np(M).T)[:, :3])
            T.append(t.reshape(-1, 3) + nv); nv += len(v)
            own += [(n, M)] * k; face.append(f)
        self.tree = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(T).tolist(), all_triangles=True)
        self.map = (own, np.concatenate(face).tolist()); self.names = set(keep); self.builds += 1
        return self.names

    def curve(self, name, ev):
        """Ray tree for a curve / text object, rebuilt only when its shape changes."""
        me = ev.to_mesh()
        v = self.coords(me); old = self.curves.get(name)
        if old is None or not np.array_equal(old[0], v):
            pol = [p.vertices[:] for p in me.polygons]
            old = (v, BVHTree.FromPolygons(v.reshape(-1, 3).tolist(), pol) if pol else None)
            self.curves[name] = old
        ev.to_mesh_clear()
        return old[1]

    def box(self, name, ev):
        """Real corners of a curve / text object (Blender pads its own box by ~2 units)."""
        self.curve(name, ev)
        v = self.curves[name][0].reshape(-1, 3)
        lo, hi = (v.min(0), v.max(0)) if len(v) else (np.zeros(3), np.zeros(3))
        return [[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[c][2]] for a, b, c in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))]   # same order as Blender


class CurveHit:
    """Gives a curve's ray tree the same call as a mesh object's ray_cast."""
    def __init__(self, tree):
        self.t = tree

    def ray_cast(self, o, d):
        l, n, i, _ = self.t.ray_cast(o, d)
        return l is not None, l, n, i


NO_CULL = False
CULL_FROM = 60           # below this many objects Blender's own scene ray is faster


def own_tree(me, trees):
    """Ray tree of a mesh that geometry nodes copies without it being an object."""
    k = me.as_pointer()
    if k not in trees:
        v = StillWorld.coords(me).reshape(-1, 3).tolist()
        trees[k] = CurveHit(BVHTree.FromPolygons(v, [p.vertices[:] for p in me.polygons]))
    return trees[k]


def apart(A, B):
    """Box pairs (k, 8 corners, xyz) that do NOT touch, by their own (turned) sides."""
    out = np.zeros(len(A), bool)
    pad = 1e-3 * (np.linalg.norm(A[:, 6] - A[:, 0], axis=1) + np.linalg.norm(B[:, 6] - B[:, 0], axis=1))
    for Q in (A, B):
        e = [Q[:, i] - Q[:, 0] for i in (4, 3, 1)]
        for i in range(3):
            ax = np.cross(e[i - 1], e[i - 2])                     # normal of one side
            ln = np.linalg.norm(ax, axis=1); ok = ln > 1e-12
            ax = ax / np.maximum(ln, 1e-12)[:, None]
            a, b = np.einsum("kij,kj->ki", A, ax), np.einsum("kij,kj->ki", B, ax)
            out |= ok & ((a.min(1) > b.max(1) + pad) | (b.min(1) > a.max(1) + pad))
    return out


def candidates(F, scene, dg, skip, still, inv):
    """Per grid cell, the mesh objects and instances whose screen box covers it.
    None when the scene is small or has things only scene.ray_cast can hit."""
    items = []; total = 0; objs = {}; curves = []; evs = {}; own = {}
    extra = []                       # casts a shadow but is not shown to the camera
    for I in dg.object_instances:
        ob = I.object; total += 1
        if ob.type in ("SURFACE", "META"):
            return None
        if ob.type in ("CURVE", "FONT"):
            if not I.is_instance and ob.original.name not in skip:
                curves.append(ob.original.name)
            elif I.is_instance:
                return None
            continue
        if I.is_instance and I.parent and I.parent.type in ("CURVE", "FONT") and \
                I.parent.original.name == ob.original.name and I.matrix_world == I.parent.matrix_world:
            continue                                  # the curve's own mesh, handled above
        if ob.type != "MESH" or not len(ob.data.polygons) or not (I.is_instance or I.show_self):
            continue
        name = ob.original.name
        if name in skip and not I.is_instance:
            if name not in F.dead and name not in inv.passthru:
                extra.append((name, I.matrix_world.copy(), [c[:] for c in ob.bound_box], bpy.data.objects[name].evaluated_get(dg)))
            continue
        if I.is_instance and I.parent and I.parent.original.name in skip:
            continue
        if I.is_instance and (name in inv.passthru or F.copies and F.copies.get((name, place(I.matrix_world)), 2) < 2):
            continue
        if name not in evs:
            evs[name] = bpy.data.objects[name].evaluated_get(dg)
        ray = evs[name]
        if I.is_instance and (ray.type != "MESH" or ray.data.as_pointer() != ob.data.as_pointer()):
            ray = own_tree(ob.data, own)
        items.append((name, I.matrix_world.copy(), [c[:] for c in ob.bound_box], I.is_instance, ray))
    if total < CULL_FROM:
        return None
    for name, M, _, isi, _ in items:
        if not isi and M.determinant() != 0:
            objs[name] = (evs[name].data, M)
    joined = still.update(objs, inv)
    items = [(n, M, bb, ray) for n, M, bb, isi, ray in items if isi or n not in joined]
    for name in curves:
        ev = scene.objects[name].evaluated_get(dg)
        t = still.curve(name, ev)
        if t is not None:
            items.append((name, ev.matrix_world.copy(), still.box(name, ev), CurveHit(t)))
    gw, gh = F.grid
    cells = [[[] for _ in range(gw)] for _ in range(gh)]
    boxed = []
    items = [t for t in items if abs(t[1].determinant()) >= 1e-18]
    F.casters = [t for t in items + extra if bpy.data.objects[t[0]].visible_shadow and abs(t[1].determinant()) >= 1e-18]
    if not items:
        return cells
    BB = np.concatenate([np.array([t[2] for t in items], float), np.ones((len(items), 8, 1))], 2)
    P = (BB @ np.array([t[1] for t in items], float).transpose(0, 2, 1))[:, :, :3].reshape(-1, 3)
    px, ok = F.project(P)
    px, ok, Z = px.reshape(-1, 8, 2), ok.reshape(-1, 8), F.cam_depth(P).reshape(-1, 8).min(1)
    with np.errstate(invalid="ignore"):
        LO = np.clip(np.nan_to_num(np.floor(px.min(1) / F.res * [gw, gh])), -9, 9999).astype(int) - 1
        HI = np.clip(np.nan_to_num(np.floor(px.max(1) / F.res * [gw, gh])), -9, 9999).astype(int) + 2
    every, some = ok.all(1), ok.any(1)
    for k, (name, M, _, ray) in enumerate(items):
        if not some[k]:
            continue
        lo, hi = (LO[k].tolist(), HI[k].tolist()) if every[k] else ((0, 0), (gw, gh))   # crosses the camera plane
        Mi = M.inverted()
        zmin = float(Z[k]) if every[k] else -math.inf
        boxed.append((zmin, (ray, name, M, Mi, Mi.to_3x3(), zmin), lo, hi))
    for _, it, lo, hi in sorted(boxed, key=lambda b: b[0]):      # nearest first
        for j in range(max(lo[1], 0), min(hi[1], gh)):
            row = cells[j]
            for i in range(max(lo[0], 0), min(hi[0], gw)):
                row[i].append(it)
    return cells


class Frame:
    """Everything sampled at one frame."""

    def __init__(self, scene, depsgraph, inv, grid, res, sensors):
        gw, gh = grid
        rx, ry = res
        cam = scene.camera
        self.frame = scene.frame_current
        self.cam_mw = mat_np(cam.matrix_world)
        self.view = np.linalg.inv(self.cam_mw)
        self.proj = mat_np(cam.calc_matrix_camera(depsgraph, x=int(rx), y=int(ry)))
        self.ortho = cam.data.type == "ORTHO"
        self.res = (rx, ry)
        self.grid = grid

        # ---- ray grid
        tr, br, bl, tl = [Vector(v) for v in cam.data.view_frame(scene=scene)]
        # world size of one grid cell: per unit depth (perspective) or absolute (ortho)
        self.cell_world = (br - bl).length / gw / (1.0 if self.ortho else max(abs(bl.z), 1e-9))
        mw = cam.matrix_world
        rot = mw.to_3x3()
        origin_cam = mw.translation
        n = gw * gh
        self.obj = np.full(n, -1, dtype=np.int32)
        self.face = np.full(n, -1, dtype=np.int32)
        self.depth = np.full(n, np.inf)
        self.P = np.full((n, 3), np.nan)
        self.D = np.zeros((n, 3))         # world ray direction
        self.N = np.zeros((n, 3))
        self.inst = np.zeros(n, dtype=bool)
        hidden = hidden_now(scene)
        skip = inv.passthru | hidden
        self.dead = hidden_now.dead
        self.casters = None
        dead = inv.passthru | hidden_now.dead             # a thing hidden from the camera still casts a shadow
        inscene = set(scene.objects.keys())               # a set: asking scene.objects per ray is slow
        copies = self.copies = copies_now(depsgraph, hidden, inv)
        home = {}
        index = inv.index
        ray = scene.ray_cast

        def shoot(o, d, kind=None, own=None):              # kind: None camera, or "shadow" / "glossy" / "transmission"
            # first thing the RENDER would show along this ray
            for _ in range(17):
                hit, loc, nrm, fidx, ob, hm = ray(depsgraph, o, d)
                if not hit or ob is None:
                    return None
                name = ob.original.name
                ok = name not in (dead if kind else skip) and name != own
                if copies and name in inv.sources and name not in inv.passthru:
                    v = copies.get((name, place(hm)))     # a copy can show while its source is hidden
                    if v is not None:
                        ok = v >= (1 if kind else 2)
                if ok and (not kind or getattr(ob, "visible_" + kind)):
                    return loc, nrm, fidx, name, hm
                o = loc + d * max(1e-4, (loc - origin_cam).length * 1e-6)
            return None

        near = None if NO_CULL else candidates(self, scene, depsgraph, skip, sensors.still, inv)
        tree = sensors.still.tree if near is not None else None
        self.culled = near is not None

        def blocked(O, V, far, own):
            """Shadow rays: is anything between each point and the light?"""
            out = np.zeros(len(O), bool)
            if self.casters is None:
                for k in range(len(O)):
                    o = Vector(O[k]); h = shoot(o, Vector(V[k]), "shadow", own)
                    out[k] = h is not None and (h[0] - o).length < far[k]
                return out
            todo = np.arange(len(O))
            if tree is not None:
                who = sensors.still.map[0]
                for k in todo:
                    o, d = Vector(O[k]), Vector(V[k])
                    w, _, ti, _ = tree.ray_cast(o, d, far[k])
                    if w is not None:
                        out[k] = True
                        if who[ti][0] == own or not bpy.data.objects[who[ti][0]].visible_shadow:
                            h = shoot(o, d, "shadow", own); out[k] = h is not None and (h[0] - o).length < far[k]
                todo = todo[~out]
            cs = [t for t in self.casters if t[0] != own]
            if not cs or not len(todo):
                return out
            BB = np.concatenate([np.array([t[2] for t in cs], float), np.ones((len(cs), 8, 1))], 2)
            W = (BB @ np.array([t[1] for t in cs], float).transpose(0, 2, 1))[:, :, :3]
            C = W.mean(1); R2 = (((W - C[:, None]) ** 2).sum(2).max(1) * 1.0001).astype(np.float32)
            R1 = np.sqrt(R2); mid = C.mean(0); C = (C - mid).astype(np.float32); CC = (C * C).sum(1)
            obs = [(t[3], t[1], t[1].inverted()) for t in cs]; obs = [(e, M, Mi, Mi.to_3x3()) for e, M, Mi in obs]
            for q in range(0, len(todo), 2048):
                kk = todo[q:q + 2048]; o_ = (O[kk] - mid).astype(np.float32); d_ = V[kk].astype(np.float32)
                t = d_ @ C.T - (o_ * d_).sum(1)[:, None]                  # along the ray to each ball
                d2 = CC[None] + (o_ * o_).sum(1)[:, None] - 2 * (o_ @ C.T) - t * t
                r, j = np.nonzero((d2 < R2 * 1.01 + 1e-6) & (t > -R1) & (t < far[kk].astype(np.float32)[:, None] + R1))
                for r_, j_ in zip(r.tolist(), j.tolist()):
                    k = kk[r_]
                    if out[k]:
                        continue
                    e, M, Mi, R = obs[j_]; o = Vector(O[k])
                    hit, l, _, _ = e.ray_cast(Mi @ o, R @ Vector(V[k]))
                    if hit and (M @ l - o).length < far[k]:
                        out[k] = True
            return out
        self.blocked = blocked

        fwd_cam = (rot @ Vector((0, 0, -1))).normalized()
        VP = Matrix((self.proj @ self.view).tolist())

        def look(o, d, cell=None):
            # same answer as shoot() for rays from the camera, but only tests the
            # objects whose screen box covers that cell (hundreds of objects: much faster)
            if near is None:
                return shoot(o, d)
            if cell is None:
                v = VP @ (Vector((d.x, d.y, d.z, 0.0)) if not self.ortho else Vector((*(o + d), 1.0)))
                if v.w <= 1e-9:
                    return shoot(o, d)
                x, y = (v.x / v.w + 1) * gw / 2, (v.y / v.w + 1) * gh / 2
                if not (0 <= x < gw and 0 <= y < gh):
                    return shoot(o, d)
                cell = (int(y), int(x))
            best, res_, zbest = math.inf, None, math.inf
            if tree is not None:
                w, nrm, ti, dist = tree.ray_cast(o, d)
                if w is not None:
                    own, fc = sensors.still.map
                    best = (w - o).length_squared; zbest = (w - origin_cam).dot(fwd_cam)
                    res_ = (w, nrm, fc[ti], own[ti][0], own[ti][1], None)
            for ev, name, M, Mi, R, zmin in near[cell[0]][cell[1]]:
                if zmin > zbest:
                    break                        # everything left is further away
                hit, l, nl, fi = ev.ray_cast(Mi @ o, R @ d)
                if hit:
                    w = M @ l; t = (w - o).length_squared
                    if t < best:
                        best = t; res_ = (w, nl, fi, name, M, Mi); zbest = (w - origin_cam).dot(fwd_cam)
            if res_ is None:
                return None
            w, nl, fi, name, M, Mi = res_
            if Mi is None:
                return w, nl, fi, name, M
            return w, (Mi.to_3x3().transposed() @ nl).normalized(), fi, name, M

        def cast(o, d, kind=None, cam=False):
            h = look(o, d) if cam else shoot(o, d, kind)
            return (False, None, -1) if h is None else (True, h[0], index.get(h[3], -1))
        k = 0
        for j in range(gh):
            v = (j + 0.5) / gh
            for i in range(gw):
                u = (i + 0.5) / gw
                pc = bl + (br - bl) * u + (tl - bl) * v
                if self.ortho:
                    o = mw @ Vector((pc.x, pc.y, 0.0))
                    d = (rot @ Vector((0, 0, -1))).normalized()
                else:
                    o = origin_cam
                    d = (rot @ pc).normalized()
                self.D[k] = d
                h = look(o, d, (j, i))
                if h is not None:
                    loc, nrm, fidx, name, hm = h
                    idx = index.get(name, -1)
                    if idx >= 0:
                        self.obj[k] = idx
                        self.face[k] = fidx
                        self.P[k] = loc
                        self.N[k] = nrm
                        if name in hidden or name not in inscene:
                            self.inst[k] = True; k += 1
                            continue                      # a copy of something that is itself not shown
                        if name not in home:
                            home[name] = scene.objects[name].matrix_world.copy()
                        w = home[name]
                        if hm != w:
                            self.inst[k] = max(abs(x - y) for p, q in zip(hm, w) for x, y in zip(p, q)) > 1e-4
                k += 1
        hitm = self.obj >= 0
        self.depth[hitm] = self.cam_depth(self.P[hitm])

        # ---- object matrices for everything renderable
        self.mats = {}
        self.boxes = {}          # evaluated bounding-box corners, world space
        for i, nme in enumerate(inv.names):
            ob = scene.objects.get(nme)
            if ob is not None:
                self.mats[i] = mat_np(ob.matrix_world)
                ev = ob.evaluated_get(depsgraph)
                bb = np.array(sensors.still.box(nme, ev) if ob.type in ("CURVE", "FONT")
                              else [c[:] for c in ev.bound_box], dtype=np.float64)
                self.boxes[i] = (np.c_[bb, np.ones(8)] @ mat_np(ev.matrix_world).T)[:, :3]

        self.batch = {}                  # box corners in px, all objects in one go
        if self.boxes:
            q, ok = self.project(np.vstack(list(self.boxes.values())))
            q, ok = q.reshape(-1, 8, 2), ok.reshape(-1, 8).all(1)
            self.batch = {i: (q[k], bool(ok[k]), q[k].min(0), q[k].max(0)) for k, i in enumerate(self.boxes)}

        # ---- local face centres for deforming objects that are on screen
        self.centres = {}
        hit_ids = set(np.unique(self.obj[hitm]).tolist())
        for i in hit_ids:
            if not inv.deform[i]:
                continue
            ob = bpy.data.objects.get(inv.names[i])
            ev = ob.evaluated_get(depsgraph)
            try:
                me = ev.to_mesh()
            except RuntimeError:
                continue
            nf = len(me.polygons)
            c = np.empty(nf * 3)
            me.polygons.foreach_get("center", c)
            self.centres[i] = c.reshape(-1, 3)
            ev.to_mesh_clear()

        # ---- objects rays cannot hit: sample points (hair strands) or box corners.
        # Same point order every frame, so motion can be followed point by point.
        self.unhit_pts = {}
        for nme in inv.unhit:
            ob = scene.objects.get(nme)
            if ob is None or nme in hidden:
                continue
            ev = ob.evaluated_get(depsgraph)
            pts = []
            for ps in getattr(ev, "particle_systems", []):
                st = ps.settings
                if st.type != "HAIR":
                    continue
                npart = len(ps.particles)
                # in background mode the cached path uses display_step
                top = 2 ** st.display_step
                steps = [int(round(top * q / 8)) for q in range(9)]
                for pi in range(0, npart, max(1, npart // 400)):
                    for k in steps:
                        pts.append(list(ps.co_hair(ev, particle_no=pi, step=k)))
            if not pts:
                pts = [list(ev.matrix_world @ Vector(c)) for c in ev.bound_box]
                kind = "box"
            else:
                kind = "points"
            self.unhit_pts[nme] = (kind, np.array(pts, dtype=np.float64))

        # ---- lights
        self.lights = {}
        for ob in scene.objects:
            if ob.type == "LIGHT" and not ob.hide_render:
                self.lights[ob.name] = (float(ob.data.energy), tuple(ob.data.color))

        # ---- world background, emission strengths, particles (read every frame,
        # so animated values show up)
        self.world = (0.0, (0.0, 0.0, 0.0))
        w = scene.world
        if w is not None and w.node_tree is not None:
            for nd in w.node_tree.nodes:
                if nd.bl_idname == "ShaderNodeBackground":
                    try:
                        self.world = (float(nd.inputs["Strength"].default_value),
                                      tuple(nd.inputs["Color"].default_value[:3]))
                    except (KeyError, TypeError):
                        pass
                    break
        self.emit = {}
        for i in inv.emit_objects:
            ob = scene.objects.get(inv.names[i])
            tot = 0.0
            for sl in ob.material_slots:
                m = sl.material
                if m is None or m.node_tree is None:
                    continue
                for nd in m.node_tree.nodes:
                    for key in ("Strength", "Emission Strength"):
                        inp = nd.inputs.get(key) if nd.bl_idname in ("ShaderNodeEmission", "ShaderNodeBsdfPrincipled") else None
                        if inp is not None and not inp.is_linked:
                            try:
                                tot += float(inp.default_value)
                            except TypeError:
                                pass
            self.emit[i] = tot
        self.particles = 0
        for i, nme in enumerate(inv.names):
            ob = scene.objects.get(nme)
            if ob is None or nme in hidden:
                continue
            for ps in getattr(ob.evaluated_get(depsgraph), "particle_systems", []):
                if ps.settings.type == "EMITTER" and ps.settings.render_type in ("OBJECT", "COLLECTION"):
                    st = np.zeros(len(ps.particles), dtype=np.int32)
                    if len(st):
                        ps.particles.foreach_get("alive_state", st)
                        self.particles += int(np.sum(st == 3))      # 3 = ALIVE

        # ---- camera optics
        cd = cam.data
        self.dof = bool(cd.dof.use_dof)
        self.fstop = float(cd.dof.aperture_fstop)
        if cd.dof.focus_object is not None:
            fp = np.array(list(cd.dof.focus_object.matrix_world.translation))
            self.focus = float(self.cam_depth(fp[None])[0])
        else:
            self.focus = float(cd.dof.focus_distance)
        self.lens_mm = float(cd.lens)
        fit = cd.sensor_fit
        self.sensor_px_per_mm = (ry / cd.sensor_height if fit == "VERTICAL" else
                                 (max(rx, ry) if fit == "AUTO" else rx) / cd.sensor_width)
        sensors.snap(self, scene, depsgraph, cast, hidden)
        del self.blocked, self.casters
        self.seen = hit_ids | {k[1] for k, v in self.mk.items() if k[0] == "mk" and v[1].any()}

    # world points -> camera depth (positive in front)
    def cam_depth(self, P):
        h = np.c_[P, np.ones(len(P))] @ self.view.T
        return -h[:, 2]

    # world points -> pixels (Blender convention: origin bottom-left)
    def project(self, P):
        h = np.c_[P, np.ones(len(P))] @ (self.proj @ self.view).T
        w = h[:, 3]
        ok = w > 1e-9 if not self.ortho else np.ones(len(P), bool)
        ws = np.where(np.abs(w) < 1e-12, 1e-12, w)
        ndc = h[:, :2] / ws[:, None]
        px = (ndc + 1.0) * 0.5 * np.array(self.res)
        return px, ok & np.isfinite(px).all(1)

    # directions at infinity -> pixels (camera rotation only)
    def project_dir(self, D):
        h = np.c_[D, np.zeros(len(D))] @ (self.proj @ self.view).T
        w = h[:, 3]
        ok = w > 1e-9
        ws = np.where(np.abs(w) < 1e-12, 1e-12, w)
        px = (h[:, :2] / ws[:, None] + 1.0) * 0.5 * np.array(self.res)
        return px, ok

    def cell_of(self, px):
        gw, gh = self.grid
        rx, ry = self.res
        ci = np.floor(px[:, 0] / rx * gw).astype(int)
        cj = np.floor(px[:, 1] / ry * gh).astype(int)
        inside = (ci >= 0) & (ci < gw) & (cj >= 0) & (cj < gh)
        return np.where(inside, cj * gw + ci, -1), inside


# ------------------------------------------------------- point tracking
def track(c, t, inv):
    """Hit points of centre frame c, moved to frame t. Returns world points,
    a 'tracked' mask. Background cells are handled separately."""
    n = len(c.obj)
    out = np.full((n, 3), np.nan)
    rigid = np.full((n, 3), np.nan)
    ok = np.zeros(n, dtype=bool)
    hit = (c.obj >= 0) & ~c.inst
    for i in np.unique(c.obj[hit]):
        sel = hit & (c.obj == i)
        if i not in c.mats or i not in t.mats:
            continue
        Mc_inv = np.linalg.inv(c.mats[i])
        Mt = t.mats[i]
        local = np.c_[c.P[sel], np.ones(sel.sum())] @ Mc_inv.T
        rigid[sel] = (local @ Mt.T)[:, :3]
        if inv.deform[i]:
            cc, ct = c.centres.get(i), t.centres.get(i)
            if cc is None or ct is None or len(cc) != len(ct):
                continue                       # topology changed: untracked
            f = c.face[sel]
            good = (f >= 0) & (f < len(cc))
            idx = np.where(sel)[0][good]
            f = f[good]
            moved = local[good, :3] - cc[f] + ct[f]
            out[idx] = (np.c_[moved, np.ones(len(moved))] @ Mt.T)[:, :3]
            ok[idx] = True
        else:
            out[sel] = (local @ Mt.T)[:, :3]
            ok[sel] = True
    return out, ok, rigid


def hidden_in(t, Pt, own_obj, valid):
    """Is a point (visible at the centre frame) hidden or off screen at frame t?"""
    n = len(Pt)
    hid = np.zeros(n, bool)
    oov = np.zeros(n, bool)
    if not valid.any():
        return hid, oov, np.zeros(n, bool)
    px, okp = t.project(Pt[valid])
    cell, inside = t.cell_of(px)
    d = t.cam_depth(Pt[valid])
    vi = np.where(valid)[0]
    off = ~(okp & inside)
    oov[vi[off]] = True
    on = ~off
    bd = t.depth[cell[on]]
    bo = t.obj[cell[on]]
    bp = t.P[cell[on]]
    me = own_obj[vi[on]]
    dd = d[on]
    other = (bo != me) & (bd < dd * 0.99)
    # same object: hidden if the surface seen in that cell at frame t is a
    # DIFFERENT part of it, in front: further from the tracked point than a few
    # cells' width, and closer to the camera
    cellw = t.cell_world * (1.0 if t.ortho else dd)
    gap = np.linalg.norm(np.nan_to_num(bp - Pt[valid][on], nan=0.0), axis=1)
    selfocc = (bo == me) & (bd < dd - 2 * cellw) & (gap > 3 * cellw)
    hid[vi[on][other | selfocc]] = True
    selfm = np.zeros(n, bool)
    selfm[vi[on][selfocc & ~other]] = True
    return hid, oov, selfm


# ------------------------------------------------------- features
def features(a, c, b, inv):
    gw, gh = c.grid
    n = gw * gh
    rx, ry = c.res
    hit = c.obj >= 0
    bg = ~hit

    # cell centres in px at the centre frame
    ii, jj = np.meshgrid(np.arange(gw), np.arange(gh))
    pc = np.c_[(ii.ravel() + 0.5) / gw * rx, (jj.ravel() + 0.5) / gh * ry]

    Pa, oka, Ra_ = track(c, a, inv)
    Pb, okb, Rb_ = track(c, b, inv)
    tracked = hit & oka & okb

    pxa = np.full((n, 2), np.nan); pxb = np.full((n, 2), np.nan)
    pxm = np.full((n, 2), np.nan)
    if tracked.any():
        pxa[tracked], _ = a.project(Pa[tracked])
        pxb[tracked], _ = b.project(Pb[tracked])
        pxm[tracked], _ = c.project(c.P[tracked])
    # background: directions at infinity
    if bg.any():
        pxa[bg], _ = a.project_dir(c.D[bg])
        pxb[bg], _ = b.project_dir(c.D[bg])
        pxm[bg], _ = c.project_dir(c.D[bg])
        if inv.plain_sky:
            pxa[bg] = pxb[bg] = pxm[bg] = pc[bg]
    known = tracked | bg

    selftest = float(np.nanmax(np.abs(pxm[tracked] - pc[tracked]))) if tracked.any() else 0.0

    travel = np.linalg.norm(pxb - pxa, axis=1)
    middev = np.linalg.norm(pxm - (pxa + pxb) / 2.0, axis=1)
    tk = travel[known]; mk = middev[known]

    f = {"frame": c.frame}
    def stats(prefix, x):
        if len(x) == 0:
            f[prefix + "_mean_px"] = f[prefix + "_p95_px"] = f[prefix + "_max_px"] = 0.0
        else:
            f[prefix + "_mean_px"] = float(np.mean(x))
            f[prefix + "_p95_px"] = float(np.percentile(x, 95))
            f[prefix + "_max_px"] = float(np.max(x))
    stats("travel", tk)
    f["moving_frac"] = float(np.sum(tk > MOVE_PX)) / n
    f["fast_frac"] = float(np.sum(tk > FAST_PX)) / n
    stats("middev", mk)

    # ---- occlusion
    ha, oa, sa = hidden_in(a, Pa, c.obj, tracked)
    hb, ob_, sb = hidden_in(b, Pb, c.obj, tracked)
    f["occ_self_frac"] = float(np.sum((sa | sb) & tracked)) / n
    # background: hidden at t if geometry now covers that direction
    for t, H, O in ((a, ha, oa), (b, hb, ob_)):
        if bg.any():
            px, okd = t.project_dir(c.D[bg]) if not inv.plain_sky else (pc[bg], np.ones(int(bg.sum()), bool))
            cell, inside = t.cell_of(px)
            bi = np.where(bg)[0]
            O[bi[~(okd & inside)]] = True
            on = okd & inside
            H[bi[on][t.obj[cell[on]] >= 0]] = True
    pa_ = ha | oa; pb_ = hb | ob_
    f["occ_prev_frac"] = float(np.sum(pa_ & known)) / n
    f["occ_next_frac"] = float(np.sum(pb_ & known)) / n
    f["occ_one_frac"] = float(np.sum((pa_ ^ pb_) & known)) / n
    f["occ_both_frac"] = float(np.sum(pa_ & pb_ & known)) / n
    f["out_of_view_frac"] = float(np.sum((oa | ob_) & known)) / n
    f["id_change_frac"] = float(np.mean(a.obj != b.obj))

    # ---- motion edges: neighbouring cells, different object, flow jump
    flow = (pxb - pxa).reshape(gh, gw, 2)
    ids = c.obj.reshape(gh, gw)
    edge = np.zeros((gh, gw), bool)
    for sl1, sl2 in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                     ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        jump = np.linalg.norm(flow[sl1] - flow[sl2], axis=2)
        e = (ids[sl1] != ids[sl2]) & (np.nan_to_num(jump, nan=0.0) > EDGE_JUMP_PX)
        edge[sl1] |= e; edge[sl2] |= e
    f["motion_edge_frac"] = float(edge.mean())

    # ---- objects, boxes and overlap
    f["hit_frac"] = float(hit.mean())
    uids = np.unique(c.obj[hit])
    f["n_objects"] = int(len(uids))
    cnt = np.zeros((gh, gw), np.int32); mov = np.zeros((gh, gw), np.int32)
    nmov = 0
    for i in uids:
        m = (ids == i)
        js, is_ = np.where(m)
        sel = c.obj == i
        moving = np.nanmean(travel[sel]) > MOVE_PX if np.isfinite(travel[sel]).any() else False
        cnt[js.min():js.max() + 1, is_.min():is_.max() + 1] += 1
        if moving:
            nmov += 1
            mov[js.min():js.max() + 1, is_.min():is_.max() + 1] += 1
    f["n_moving_objects"] = nmov
    f["overlap_frac"] = float(np.mean((cnt >= 2) & (mov >= 1)))

    # ---- depth
    if hit.any():
        d = c.depth[hit]
        f["depth_min"] = float(d.min()); f["depth_max"] = float(d.max())
        f["depth_log_range"] = float(math.log(max(d.max(), 1e-6) / max(d.min(), 1e-6)))
    else:
        f["depth_min"] = f["depth_max"] = f["depth_log_range"] = 0.0

    # ---- depth of field: circle of confusion in px
    f["dof"] = int(c.dof); f["fstop"] = c.fstop if c.dof else 0.0
    f["focus_dist"] = c.focus if c.dof else 0.0
    if c.dof and hit.any() and c.focus > 0:
        fl = c.lens_mm / 1000.0           # metres; scene assumed in metres
        s = c.focus
        d = c.depth[hit]
        coc_m = (fl * fl / (c.fstop * max(s - fl, 1e-6))) * np.abs(d - s) / np.maximum(d, 1e-6)
        coc = coc_m * 1000.0 * c.sensor_px_per_mm
        f["coc_mean_px"] = float(np.mean(coc)); f["coc_p95_px"] = float(np.percentile(coc, 95))
        mv = (travel[hit] > MOVE_PX)
        f["coc_moving_px"] = float(np.mean(coc[mv])) if mv.any() else 0.0
    else:
        f["coc_mean_px"] = f["coc_p95_px"] = f["coc_moving_px"] = 0.0

    # ---- materials on screen
    for k, col in (("glass_frac", 0), ("emit_frac", 1), ("volume_frac", 2)):
        f[k] = float(np.mean(hit & inv.flags[np.clip(c.obj, 0, None), col])) if len(inv.flags) else 0.0

    # ---- things the rays cannot hit (hair, grease pencil, volumes)
    cover = np.zeros((gh, gw), bool); ut = um = 0.0
    for nme, (kind, P) in c.unhit_pts.items():
        px, ok = c.project(P)
        if kind == "box":
            if ok.any():
                lo = np.clip(px[ok].min(0), 0, [rx, ry]); hi = np.clip(px[ok].max(0), 0, [rx, ry])
                i0, j0 = int(lo[0] / rx * gw), int(lo[1] / ry * gh)
                i1, j1 = int(math.ceil(hi[0] / rx * gw)), int(math.ceil(hi[1] / ry * gh))
                cover[j0:j1, i0:i1] = True
        else:
            cell, inside = c.cell_of(px[ok])
            cell = cell[inside]
            cover.ravel()[cell] = True
        if nme in a.unhit_pts and nme in b.unhit_pts:
            Pa_, Pb_ = a.unhit_pts[nme][1], b.unhit_pts[nme][1]
            if len(Pa_) == len(P) == len(Pb_):
                qa, oka_ = a.project(Pa_); qb, okb_ = b.project(Pb_)
                inframe = ok & oka_ & okb_ & (px[:, 0] >= 0) & (px[:, 0] < rx) & (px[:, 1] >= 0) & (px[:, 1] < ry)
                if inframe.any():
                    ut = max(ut, float(np.max(np.linalg.norm(qb[inframe] - qa[inframe], axis=1))))
                    um = max(um, float(np.max(np.linalg.norm(px[inframe] - (qa[inframe] + qb[inframe]) / 2, axis=1))))
    f["unhit_frac"] = float(cover.mean()); f["unhit_travel_px"] = ut; f["unhit_middev_px"] = um
    f["untracked_frac"] = float(np.sum(hit & ~tracked)) / n

    # ---- per-object box motion. Catches small/thin things the ray grid misses
    # (chain links). "fast_small": the object moves further than its own screen size
    # between the anchors, so the two anchor images do not overlap it at all.
    seen = a.seen | c.seen | b.seen                    # an object nobody can see does not count
    otr = omd = 0.0; nfs = 0; fs_area = 0.0
    for i, Bc in c.boxes.items():
        if i not in a.boxes or i not in b.boxes or inv.names[i] in c.hiddenset or i not in seen:
            continue
        pm, okm, lo, hi = c.batch[i]
        if not okm:
            continue
        if hi[0] < 0 or hi[1] < 0 or lo[0] > rx or lo[1] > ry:
            continue                                   # off screen at N
        pa_, oka2 = a.batch[i][:2]; pb_, okb2 = b.batch[i][:2]
        if not (oka2 and okb2):
            continue
        tr_ = float(np.max(np.linalg.norm(pb_ - pa_, axis=1)))
        md_ = float(np.max(np.linalg.norm(pm - (pa_ + pb_) / 2, axis=1)))
        size = float(np.linalg.norm(hi - lo))
        if hi[0] - lo[0] > rx or hi[1] - lo[1] > ry:
            # bigger than the picture: its box corners are far outside, so use the part you can see
            k = known & tracked & (c.obj == i)
            tr_, md_ = (float(travel[k].max()), float(middev[k].max())) if k.any() else (0.0, 0.0)
        otr = max(otr, tr_); omd = max(omd, md_)
        if tr_ > max(size, 1.0) and tr_ > MOVE_PX:
            nfs += 1
            w_ = np.clip(hi, 0, [rx, ry]) - np.clip(lo, 0, [rx, ry])
            fs_area += max(w_[0], 0) * max(w_[1], 0)
    f["obj_travel_max_px"] = otr
    f["obj_middev_max_px"] = omd
    f["n_fast_small"] = nfs
    f["fast_small_frac"] = min(1.0, fs_area / (rx * ry))

    # ---- non-rigid deformation: how far the real (deformed) point lands from
    # where a rigid move of its object would put it, in screen px
    dm = tracked & np.isfinite(Ra_).all(1) & np.isfinite(Rb_).all(1)
    nr = np.zeros(n)
    if dm.any():
        q1, _ = a.project(Pa[dm]); q2, _ = a.project(Ra_[dm])
        q3, _ = b.project(Pb[dm]); q4, _ = b.project(Rb_[dm])
        nr[dm] = np.maximum(np.linalg.norm(q1 - q2, axis=1), np.linalg.norm(q3 - q4, axis=1))
    f["nonrigid_p95_px"] = float(np.percentile(nr[dm], 95)) if dm.any() else 0.0
    f["nonrigid_frac"] = float(np.sum(nr > MOVE_PX)) / n

    # ---- many parts crossing: moving objects whose screen boxes overlap, and
    # objects whose 3D boxes touch (contact / collision proxy)
    ids_, lo_, hi_, mv_, wlo, whi = [], [], [], [], [], []
    # "moving" here means the object itself, so both ends are looked at with N's camera
    still_cam = np.array_equal(a.cam_mw, b.cam_mw) and np.array_equal(a.proj, b.proj)
    for i, Bc in c.boxes.items():
        if i not in a.boxes or i not in b.boxes or inv.names[i] in c.hiddenset or i not in seen:
            continue
        pm, okm, l, h = c.batch[i]
        if not okm:
            continue
        if h[0] < 0 or h[1] < 0 or l[0] > rx or l[1] > ry:
            continue
        pa2, pb2 = (a.batch[i][0], b.batch[i][0]) if still_cam else (c.project(a.boxes[i])[0], c.project(b.boxes[i])[0])
        ids_.append(i); lo_.append(l); hi_.append(h)
        mv_.append(float(np.max(np.linalg.norm(pb2 - pa2, axis=1))) > MOVE_PX)
        wlo.append(Bc.min(0)); whi.append(Bc.max(0))
    npair = ncont = 0
    small = 0
    cover2 = np.zeros((gh, gw), np.int32)
    if ids_:
        lo_, hi_, mv_ = np.array(lo_), np.array(hi_), np.array(mv_)
        wlo, whi = np.array(wlo), np.array(whi)
        diag = np.linalg.norm(hi_ - lo_, axis=1)
        small = int(np.sum(mv_ & (diag < 32)))
        M = np.where(mv_)[0]
        if len(M) > 1:
            L, Hh = lo_[M], hi_[M]
            ox = (np.minimum(Hh[:, None, 0], Hh[None, :, 0]) > np.maximum(L[:, None, 0], L[None, :, 0]))
            oy = (np.minimum(Hh[:, None, 1], Hh[None, :, 1]) > np.maximum(L[:, None, 1], L[None, :, 1]))
            npair = int((np.triu(ox & oy, 1)).sum())
            for k in M:
                i0, j0 = max(0, int(lo_[k, 0] / rx * gw)), max(0, int(lo_[k, 1] / ry * gh))
                i1, j1 = min(gw, int(math.ceil(hi_[k, 0] / rx * gw))), min(gh, int(math.ceil(hi_[k, 1] / ry * gh)))
                cover2[j0:j1, i0:i1] += 1
        if len(M):
            # 3D contact: moving object's world box touches any other object's box
            pad = 1e-3 * np.maximum(np.linalg.norm(whi - wlo, axis=1), 1e-6)
            A_lo, A_hi = wlo[M] - pad[M, None], whi[M] + pad[M, None]
            touch = np.all((A_lo[:, None, :] <= whi[None, :, :]) & (A_hi[:, None, :] >= wlo[None, :, :]), axis=2)
            touch[np.arange(len(M)), M] = False
            r, q = np.nonzero(touch)
            if len(r):
                Bx = np.array([c.boxes[i] for i in ids_]); touch[r, q] = ~apart(Bx[M[r]], Bx[q])
            ncont = int(touch.any(1).sum())
    f["moving_box_pairs"] = npair
    f["moving_box_overlap_frac"] = float(np.mean(cover2 >= 2))
    f["n_small_moving"] = small
    f["n_contacts"] = ncont

    # ---- lighting that is not a lamp: world background and emission strength
    ws_a, wc_a = a.world; ws_b, wc_b = b.world; ws_c = c.world[0]
    den = max(abs(ws_a), abs(ws_b), 1e-6)
    f["world_change"] = abs(ws_b - ws_a) / den + max(abs(x - y) for x, y in zip(wc_a, wc_b))
    ec = 0.0
    for i, ea in a.emit.items():
        if i in b.emit:
            ec = max(ec, abs(b.emit[i] - ea) / max(abs(ea), abs(b.emit[i]), 1e-6))
    f["emit_change"] = ec
    f["particles_alive"] = c.particles

    # ---- camera
    f["cam_move"] = float(np.linalg.norm(b.cam_mw[:3, 3] - a.cam_mw[:3, 3]))
    Ra = a.cam_mw[:3, :3] / np.linalg.norm(a.cam_mw[:3, :3], axis=0)
    Rb = b.cam_mw[:3, :3] / np.linalg.norm(b.cam_mw[:3, :3], axis=0)
    cosang = (np.trace(Ra.T @ Rb) - 1) / 2
    f["cam_rot_deg"] = float(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))))

    # ---- lights
    ed = cd_ = en = 0.0
    for nme, (ea, ca) in a.lights.items():
        if nme not in b.lights or nme not in c.lights:
            continue
        eb, cb = b.lights[nme]; em = c.lights[nme][0]
        den = max(abs(ea), abs(eb), 1e-6)
        ed = max(ed, abs(eb - ea) / den)
        cd_ = max(cd_, max(abs(x - y) for x, y in zip(ca, cb)))
        span = abs(eb - ea)
        if span > 1e-9:
            en = max(en, abs(em - (ea + eb) / 2) / (span / 2))
        elif abs(em - ea) > 1e-6 * den:
            en = max(en, 10.0)
    f["light_energy_delta"] = ed; f["light_color_delta"] = cd_
    f["light_nonlinear"] = min(10.0, en)
    f["selftest_reproj_px"] = selftest
    sensor_features(a, c, b, f, travel, hit, tracked, inv, pxa, pxb)
    return f


# ------------------------------------------------------- simulation caches
def find_caches(scene):
    """A moved project folder leaves fluid domains pointing at a cache that is not
    there: Blender then shows an empty box and says nothing. Look next to the
    .blend for the same folder name; if it is not there either, say so loudly."""
    out = []
    here = os.path.dirname(bpy.data.filepath)
    for ob in scene.objects:
        for m in ob.modifiers:
            pc = getattr(m, "point_cache", None)
            if pc is not None and not pc.is_baked and m.type in ("CLOTH", "SOFT_BODY"):
                out.append(f"WARNING: {ob.name} {m.type} is not baked; reading it by playing from the start")
            if m.type != "FLUID" or m.fluid_type != "DOMAIN":
                continue
            d = m.domain_settings
            path = bpy.path.abspath(d.cache_directory)
            if os.path.isdir(path) and any(f for _, _, f in os.walk(path)):
                continue
            alt = os.path.join(here, os.path.basename(os.path.normpath(path.replace("\\", "/"))))
            if os.path.isdir(alt) and any(f for _, _, f in os.walk(alt)):
                d.cache_directory = alt
                out.append(f"fluid cache of {ob.name} was moved; using {alt}")
            else:
                out.append(f"WARNING: NO FLUID CACHE for {ob.name} ({path}). The fluid is INVISIBLE to the reader. Bake it first.")
    return out


# ------------------------------------------------------- main
def main():
    global NO_CULL
    began = time.perf_counter()
    args = parse_args()
    NO_CULL = args.no_cull
    scene = bpy.context.scene
    gw, gh = (int(x) for x in args.grid.lower().split("x"))
    rx, ry = (int(x) for x in args.res.lower().split("x"))

    # match what render_scene.py forced at render time
    scene.render.resolution_x, scene.render.resolution_y = rx, ry
    scene.render.resolution_percentage = args.res_pct
    if not args.keep_motion_blur:
        scene.render.use_motion_blur = False
    res = (rx * args.res_pct / 100.0, ry * args.res_pct / 100.0)
    if not args.no_auto_camera:
        if args.auto_camera_frame is not None:
            scene.frame_set(args.auto_camera_frame)
        msg = add_camera_if_missing(scene)
        if msg:
            print("[reader] CAMERA:", msg)
    if scene.camera is None:
        print("[reader] no camera - cannot measure anything in screen space. Stop.")
        sys.exit(2)

    start = args.start if args.start is not None else scene.frame_start
    end = args.end if args.end is not None else scene.frame_end
    out = args.out or os.path.join(os.path.dirname(bpy.data.filepath) or ".", "reader.csv")

    for w in find_caches(scene):
        print("[reader]", w)
    changed = match_render(scene)
    print(f"[reader] viewport matched to render: {len(changed)} changes {changed[:6]}")
    inv = Inventory(scene)
    sensors = Sensors(scene, inv)
    sensors.still = StillWorld()
    print(f"[reader] {len(inv.names)} geometry objects ({sum(inv.deform)} deforming), "
          f"{len(inv.unhit)} not ray-hittable, grid {gw}x{gh}, "
          f"{int(res[0])}x{int(res[1])}, frames {start}-{end}")

    # step forward from the scene's first frame so unbaked sims stay valid
    first = min(scene.frame_start, start)
    rbw = scene.rigidbody_world
    if rbw is not None and rbw.point_cache is not None:
        first = min(first, rbw.point_cache.frame_start)
    scene.frame_set(first)
    sensors.prepare(scene, bpy.context.evaluated_depsgraph_get())
    for fr in range(first, max(first, start - 1)):
        scene.frame_set(fr)

    win = deque(maxlen=3)
    rows = []; spent = []
    fps = scene.render.fps / scene.render.fps_base
    for fr in range(max(first, start - 1), end + 1):
        scene.frame_set(fr)
        dg = bpy.context.evaluated_depsgraph_get()
        t0 = time.perf_counter()
        win.append(Frame(scene, dg, inv, (gw, gh), res, sensors))
        spent.append(time.perf_counter() - t0)
        if len(win) == 3 and start <= win[1].frame <= end and win[0].frame >= start:
            row = features(win[0], win[1], win[2], inv)
            row["motion_blur"] = int(scene.render.use_motion_blur)
            row["fps"] = round(fps, 3)
            rows.append(row)
            if args.dump:
                c = win[1]; d = {}
                for kind in ("mk", "hair", "inst", "part"):
                    v = [(c.project(P)[0][s_], w[s_]) for k, (P, s_, w) in c.mk.items() if k[0] == kind and s_.any()]
                    d[kind] = np.vstack([np.c_[x, w] for x, w in v]) if v else np.zeros((0, 3))
                np.savez(f"{args.dump}_{c.frame:04d}.npz", obj=c.obj, detail=c.detail, shadow=c.shadow, refl=c.refl,
                         gp=c.gp if c.gp is not None else 0, vol=c.vol if c.vol is not None else 0, **d)
            if len(rows) % 25 == 0:
                print(f"[reader] {len(rows)} frames", flush=True)

    if not rows:
        print("[reader] no rows"); return
    cols = list(rows[0].keys())
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    worst = max(r["selftest_reproj_px"] for r in rows)
    print(f"[reader] median {np.median(spent):.3f} s per frame (scene reading, without Blender's own frame step)")
    total = time.perf_counter() - began
    print(f"[reader] TOTAL {total:.1f} s for {len(spent)} frames = {total / len(spent):.3f} s per frame, everything included")
    print(f"[reader] wrote {len(rows)} rows to {out}")
    print(f"[reader] self-test: worst re-projection error {worst:.3f} px "
          f"({'OK' if worst < 1.0 else 'CHECK CAMERA MATHS'})")


if __name__ == "__main__":
    main()
