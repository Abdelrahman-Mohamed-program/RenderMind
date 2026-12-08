"""
RenderMind - Scene Reader v4 sensors. Imported by scene_reader.py.

What the 160x90 ray grid cannot see on its own is read here straight from Blender.

MARKERS  Fixed points stuck on things, the same points every frame, each with its
         own exact visibility ray, so a thin thing cannot fall between rays:
           mk_     every mesh / curve object (points on its faces)
           thin_   the markers where the object is under ~8 px wide ON SCREEN at
                   that spot (rays 4 px to either side both miss it). This is the
                   real width seen by the camera: size, scale, distance, lens, angle
           hair_   particle hair and Curves objects (points along the strands)
           inst_   instanced objects (collections, geometry nodes)
           part_   particles that really get rendered
         per kind: _n visible, _frac screen cells touched, _travel_p95_px,
         _middev_p95_px, _hidden_frac (seen at N, hidden or gone at N-1 or N+1),
         _jump_frac (moves more than its own width per frame)
         hair_cross_frac     strands crossing at different speeds
GREASE PENCIL  strokes and fills drawn into a 320x180 label picture
         gp_frac, gp_diff_frac (N-1 vs N+1), gp_new_frac (N matches neither),
         gp_redrawn_frac (layers with a new drawing), gp_shift_p95_px
SMOKE / FIRE  vol_frac, vol_diff_frac, vol_new_frac   from the simulated voxels
FLUID    fluid_shift_p95_px  surface movement of meshes whose faces change every
                             frame (movement along the surface is not visible to it)
TEXTURE  tex_detail (predicted brightness step per pixel, 0-255), tex_detail_moving,
         tex_alias_frac (moving pattern finer than 2 px), pattern_frac / pattern_slip_frac /
         pattern_risk (moving repeating pattern: area, area moving half a repeat or more, repeats moved x area)
CHANGES  mat_change_frac, world_node_change, pop_n, pop_frac (objects switched
         on/off), shadow_change_frac, light_move, mirror_frac,
         mirror_change_frac (what is seen IN or THROUGH shiny / glass things)
CAMERA   fov_change, cam_roll_deg, cam_switch, focus_change, blur_px, animated_seed
"""
import math
import numpy as np
import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

BUDGET = 2000            # object markers per frame
THIN_PX = 8.0
LW, LH = 320, 180        # label picture
KINDS = ("mk", "thin", "hair", "inst", "part")


def all_fcurves(ad):
    act = ad.action if ad else None
    if act is None:
        return []
    fcs = getattr(act, "fcurves", None)
    if fcs is not None:
        return list(fcs)
    return [fc for l in act.layers for st in l.strips for cb in st.channelbags for fc in cb.fcurves]


def match_render(scene):
    """Make the viewport evaluation equal to the render (in memory only)."""
    log = []

    def put(o, k, v, what):
        if getattr(o, k) != v:
            try:
                setattr(o, k, v); log.append(what)
            except (AttributeError, TypeError, RuntimeError):
                log.append("FAILED " + what)
    put(scene.render, "use_simplify", False, "simplify off")

    def walk(lc):
        if not lc.exclude:
            put(lc, "hide_viewport", False, f"collection {lc.name} unhidden")
            if not lc.collection.hide_render and lc.collection.library is None:
                put(lc.collection, "hide_viewport", False, f"collection {lc.name} on")
        for k in lc.children:
            walk(k)
    walk(bpy.context.view_layer.layer_collection)
    for ob in scene.objects:
        fcs = all_fcurves(ob.animation_data)
        animated = any(fc.data_path == "hide_render" for fc in fcs)
        for fc in fcs:
            if fc.data_path == "hide_viewport":
                fc.mute = True
        if ob.hide_render and not animated:
            continue
        put(ob, "hide_viewport", False, f"{ob.name} shown")
        try:
            if ob.hide_get():
                ob.hide_set(False); log.append(f"{ob.name} unhidden")
        except RuntimeError:
            pass
        if ob.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
            put(ob, "display_type", "TEXTURED", f"{ob.name} display solid")
        for m in ob.modifiers:
            if m.type != "PARTICLE_SYSTEM":
                put(m, "show_viewport", m.show_render, f"{ob.name}/{m.name} as in render")
            if m.type in ("SUBSURF", "MULTIRES"):
                put(m, "levels", m.render_levels, f"{ob.name}/{m.name} render level")
        for ps in ob.particle_systems:
            put(ps.settings, "display_percentage", 100, f"{ob.name} all particles")
    return log


def copy_sources(scene):
    """Names of objects that are the SOURCE of copies (particles, collection
    instances, geometry nodes, vertex / face instancing), as (all, direct).
    direct = picked as one single object. Checked with small Cycles renders: a
    direct source is drawn as copies even when it is itself hidden from the
    render; one picked through a collection is not."""
    every, direct, done = set(), set(), set()

    def coll(c):
        if c is None or c.name_full in done:
            return
        done.add(c.name_full)
        for o in c.all_objects:
            every.add(o.name); host(o)

    def one(o):
        if o is not None and o.name not in direct:
            direct.add(o.name); every.add(o.name); host(o)

    def value(v):
        if isinstance(v, bpy.types.Object):
            one(v)
        elif isinstance(v, bpy.types.Collection):
            coll(v)

    def nodes(nt):
        if nt is None or nt.name_full in done:
            return
        done.add(nt.name_full)
        for n in nt.nodes:
            for s in n.inputs:
                if s.type in ("OBJECT", "COLLECTION") and not s.is_linked:
                    value(s.default_value)
            for k in ("object", "collection"):              # the Object / Collection input nodes
                value(getattr(n, k, None))
            if n.bl_idname == "GeometryNodeGroup":
                nodes(n.node_tree)

    def host(o):
        if o.instance_type == "COLLECTION":
            coll(o.instance_collection)
        elif o.instance_type in ("VERTS", "FACES"):
            every.update(k.name for k in o.children)
        for ps in o.particle_systems:
            if ps.settings.render_type == "OBJECT":
                one(ps.settings.instance_object)
            elif ps.settings.render_type == "COLLECTION":
                coll(ps.settings.instance_collection)
        for m in o.modifiers:
            if m.type == "NODES" and m.node_group:
                nodes(m.node_group)
                for k in m.keys():
                    value(m[k])
    for o in scene.objects:
        host(o)
    return every, direct


def copies_now(dg, hidden, inv):
    """For copies whose source or owner is hidden: (source, place) -> 0 not in the
    render, 1 in the render but not shown to the camera, 2 shown. Empty when no
    source and no owner is hidden, which is most scenes."""
    out = {}
    if not inv.sources:
        return out
    dead = hidden_now.dead; odd = False
    for I in dg.object_instances:
        ob = I.object; nme = ob.original.name
        if nme not in inv.sources:
            continue
        if not I.is_instance:
            v = 2 if nme not in hidden else 0 if nme in dead else 1
        else:
            par = I.parent.original if I.parent else None
            odd |= nme in hidden or nme in inv.dead_src or (par is not None and par.name in hidden)
            if (par is not None and par.name in dead) or (nme in inv.dead_src and nme not in inv.direct):
                v = 0
            else:
                v = 2 if ob.visible_camera and (par is None or par.visible_camera) else 1
        k = (nme, place(I.matrix_world))
        out[k] = max(v, out.get(k, 0))
    return out if odd else {}


def place(M):
    return tuple(x for r in M for x in r)


def hidden_now(scene):
    """Names the final render does not show to the camera on this frame.
    hidden_now.dead: the ones not in the render at all (no shadow either)."""
    off = set()

    def walk(c, hid):
        hid = hid or c.hide_render
        if hid:
            off.update(o.name for o in c.objects)
        else:
            on.update(o.name for o in c.objects)
        for k in c.children:
            walk(k, hid)
    on = set()
    walk(scene.collection, False)
    off -= on
    layer = set(bpy.context.view_layer.objects.keys())
    cam = set()
    for o in scene.objects:
        if o.hide_render or o.name not in layer or max(map(abs, o.matrix_world.to_scale())) < 1e-6:
            off.add(o.name)
        elif not o.visible_camera:
            cam.add(o.name)
    hidden_now.dead = off
    return off | cam


# ------------------------------------------------------------- materials
def trees(nt, seen=None):
    seen = seen if seen is not None else set()
    if nt is None or nt.name_full in seen:
        return
    seen.add(nt.name_full)
    yield nt
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeGroup":
            yield from trees(n.node_tree, seen)


def tree_is_animated(nt):
    for t in trees(nt):
        if t.animation_data and (t.animation_data.action or t.animation_data.drivers):
            return True
        for n in t.nodes:
            im = getattr(n, "image", None)
            if im is not None and im.source in ("SEQUENCE", "MOVIE"):
                return True
    return False


def fingerprint(nt, frame):
    v = []
    for t in trees(nt):
        for n in t.nodes:
            for s in n.inputs:
                if s.is_linked or not hasattr(s, "default_value"):
                    continue
                d = s.default_value
                if isinstance(d, (int, float)):
                    v.append(float(d))
                elif not isinstance(d, str) and hasattr(d, "__len__"):
                    v += [float(x) for x in d]
            if n.bl_idname in ("ShaderNodeValue", "ShaderNodeRGB"):
                d = n.outputs[0].default_value
                v += [float(d)] if isinstance(d, (int, float)) else [float(x) for x in d]
            if n.bl_idname == "ShaderNodeValToRGB":
                for e in n.color_ramp.elements:
                    v += [e.position, *e.color]
            if n.bl_idname == "ShaderNodeTexSky":
                v += [float(getattr(n, k, 0) or 0) for k in ("sun_elevation", "sun_rotation", "sun_intensity", "altitude")]
            im = getattr(n, "image", None)
            if im is not None and im.source in ("SEQUENCE", "MOVIE"):
                v.append(float(frame))
    return np.array(v)


def fdiff(x, y):
    if x is None or y is None:
        return 0.0
    if len(x) != len(y):
        return 1.0
    return float(np.max(np.abs(x - y) / np.maximum(np.maximum(abs(x), abs(y)), 1e-3))) if len(x) else 0.0


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def srgb(x):
    x = min(max(float(x), 0), 1)
    return 12.92 * x if x < 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def image_steps(im):
    """Mean brightness step between neighbouring texels, per mip level (0-255)."""
    w, h = im.size
    if w * h == 0:
        return None
    buf = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(buf)
    g = buf.reshape(h, w, im.channels)[..., :3].mean(2)
    out = []
    while min(g.shape) >= 4:
        out.append(255 * 0.5 * float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()))
        g = g[:g.shape[0] // 2 * 2, :g.shape[1] // 2 * 2]
        g = (g[::2, ::2] + g[1::2, ::2] + g[::2, 1::2] + g[1::2, 1::2]) / 4
    return out


def image_repeat(im):
    """Shortest step (share of the picture's width) after which the picture looks like itself again, or None.
    Plain autocorrelation: it must first stop matching (< 0.2) and then match again (> 0.5)."""
    w, h = im.size; k = max(1, min(w, h) // 256)
    buf = np.empty(w * h * im.channels, np.float32); im.pixels.foreach_get(buf)
    g = buf.reshape(h, w, im.channels)[:h // k * k, :w // k * k, :3].mean(2)
    g = g.reshape(h // k, k, w // k, k).mean((1, 3)); g = g - g.mean(); H, W = g.shape
    if g.std() < 0.02:
        return None
    r = np.fft.ifft2(np.abs(np.fft.fft2(g)) ** 2).real; r = r / r[0, 0]; best = None
    for line, dx, dy in ((r[0, :W // 2 + 1], 1, 0), (r[:H // 2 + 1, 0], 0, 1), (np.array([r[i, i] for i in range(min(W, H) // 2 + 1)]), 1, 1)):
        low = np.flatnonzero(line < 0.2)
        if not len(low):
            continue
        hi = np.flatnonzero(line[low[0]:] > 0.5)
        if len(hi):
            s = low[0] + hi[0]
            while s + 1 < len(line) and line[s + 1] > line[s]:
                s += 1
            L = s * math.hypot(dx, dy) / W; best = L if best is None else min(best, L)
    return best


# repeat length in squares / bricks / waves. Checker: one square sideways AND one up looks the same again
REPEAT = {"ShaderNodeTexChecker": math.sqrt(2), "ShaderNodeTexBrick": 1.0, "ShaderNodeTexWave": 1.0}
PROC = {"ShaderNodeTexChecker": 1.0, "ShaderNodeTexNoise": 1.0, "ShaderNodeTexVoronoi": 1.0,
        "ShaderNodeTexWave": 0.314, "ShaderNodeTexMagic": 1.0, "ShaderNodeTexBrick": 0.5,
        "ShaderNodeTexMusgrave": 1.0, "ShaderNodeTexGabor": 1.0, "ShaderNodeTexWhiteNoise": 0.0}


def coord_of(n):
    """(coordinate space, scale) feeding a texture node."""
    k, s = 1.0, n.inputs.get("Vector")
    for _ in range(8):
        if s is None or not s.is_linked:
            return None, k
        src = s.links[0].from_node
        if src.bl_idname == "ShaderNodeMapping":
            if not src.inputs["Scale"].is_linked:
                k *= max(float(np.mean(np.abs(src.inputs["Scale"].default_value[:]))), 1e-6)
            s = src.inputs["Vector"]
        elif src.bl_idname == "ShaderNodeTexCoord":
            return s.links[0].from_socket.name, k
        elif src.bl_idname == "ShaderNodeUVMap":
            return "UV", k
        else:
            s = next((i for i in src.inputs if i.is_linked), None)
    return None, k


def textures(mat, cache):
    out = []
    for t in trees(mat.node_tree):
        for n in t.nodes:
            if not any(o.is_linked for o in n.outputs):
                continue
            if n.bl_idname == "ShaderNodeTexImage" and n.image:
                # bump / normal / roughness maps also draw detail, through the shading.
                # How strongly depends on the light; 0.3 is an assumption, not measured.
                wt = 0.3 if n.image.colorspace_settings.name in ("Non-Color", "Raw") else 1.0
                if n.image.name not in cache:
                    try:
                        cache[n.image.name] = image_steps(n.image)
                        cache[n.image.name, "rep"] = image_repeat(n.image) if cache[n.image.name] else None
                    except RuntimeError:
                        cache[n.image.name] = None
                if cache[n.image.name]:
                    c, k = coord_of(n)
                    out.append(("img", c or "UV", k, n.image.size[0], [wt * x for x in cache[n.image.name]],
                                cache.get((n.image.name, "rep")) if wt == 1 else None, wt == 1 and n.extension == "REPEAT"))
            elif n.bl_idname in PROC:
                c, k = coord_of(n)
                s = n.inputs.get("Scale")
                sc = float(s.default_value) if s and not s.is_linked else 5.0
                con = 0.3
                if "Color1" in n.inputs and not n.inputs["Color1"].is_linked:
                    con = abs(srgb(lum(n.inputs["Color1"].default_value)) - srgb(lum(n.inputs["Color2"].default_value)))
                for lk in (l for o in n.outputs for l in o.links):
                    if lk.to_node.bl_idname == "ShaderNodeValToRGB":
                        e = [srgb(lum(x.color)) for x in lk.to_node.color_ramp.elements]
                        con = max(e) - min(e)
                    elif lk.to_node.bl_idname in ("ShaderNodeBump", "ShaderNodeDisplacement"):
                        con = 0.1
                out.append(("proc", c or "Generated", max(sc * k, 1e-6), PROC[n.bl_idname], con * 255, REPEAT.get(n.bl_idname) if con > 0.05 else None))
    return out


def surface(mat):
    """(top-level node names, shader nodes) that really feed the material's surface.
    A mix with a fixed 0 or 1 only counts its used side. None: no output node."""
    out = mat.node_tree.get_output_node("CYCLES" if bpy.context.scene.render.engine == "CYCLES" else "EEVEE")
    if out is None or not out.inputs["Surface"].is_linked:
        return None
    names, leaves, todo, done = set(), [], [(out.inputs["Surface"].links[0].from_node, True)], set()
    while todo:
        n, top = todo.pop()
        if n.as_pointer() in done:
            continue
        done.add(n.as_pointer())
        if top:
            names.add(n.name)
        ins = [s for s in n.inputs if s.type == "SHADER"]
        if n.bl_idname == "ShaderNodeMixShader" and not n.inputs[0].is_linked and n.inputs[0].default_value in (0.0, 1.0):
            ins = [ins[int(n.inputs[0].default_value)]]
        elif n.bl_idname == "ShaderNodeGroup" and n.node_tree:
            todo += [(k, False) for k in n.node_tree.nodes if k.bl_idname == "NodeGroupOutput"]
        elif not ins and n.bl_idname not in ("NodeReroute", "NodeGroupInput"):
            leaves.append(n)
        if n.bl_idname == "NodeReroute":
            ins = list(n.inputs)
        todo += [(s.links[0].from_node, top) for s in ins if s.is_linked]
    return names, leaves


def is_lit(mat):
    """False for flat colour (emission only): no shadow can show on it."""
    sf = surface(mat)
    if sf is None or not sf[1]:
        return True
    if bpy.context.scene.render.engine != "CYCLES" and any(n.bl_idname == "ShaderNodeShaderToRGB" for t in trees(mat.node_tree) for n in t.nodes):
        return True
    return any(n.bl_idname not in ("ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeHoldout", "ShaderNodeBackground") for n in sf[1])


def glow_of(mat):
    """Light sent out per square metre, from fixed values only."""
    best = 0.0
    sf = surface(mat) if mat and mat.node_tree else None
    for n in sf[1] if sf else []:
        c, s = {"ShaderNodeEmission": ("Color", "Strength"), "ShaderNodeBsdfPrincipled": ("Emission Color", "Emission Strength")}.get(n.bl_idname, (None, None))
        if c and not n.inputs[c].is_linked and not n.inputs[s].is_linked:
            best = max(best, lum(n.inputs[c].default_value) * n.inputs[s].default_value)
    return math.pi * best


def sky_sun(world):
    """Direction to the brightest spot of a sky picture, or None when the sky is even
    (the brightest 1% of it must give over 20% of its light)."""
    ns = [n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeTexEnvironment"] if world and world.node_tree else []
    if len(ns) != 1 or ns[0].image is None or ns[0].projection != "EQUIRECTANGULAR" or ns[0].inputs[0].is_linked:
        return None
    im = ns[0].image; w, h = im.size
    if w * h == 0:
        return None
    b = np.empty(w * h * im.channels, np.float32); im.pixels.foreach_get(b)
    k = max(w // 128, 1); g = b.reshape(h, w, im.channels)[:h // k * k, :w // k * k, :3].mean(2)
    g = g.reshape(h // k, k, w // k, k).mean((1, 3)); h, w = g.shape
    el = (np.arange(h) + .5) / h * math.pi - math.pi / 2
    e = np.sort((g * np.cos(el)[:, None]).ravel())[::-1]
    if e[:max(len(e) // 100, 1)].sum() < 0.2 * e.sum():
        return None
    j, i = np.unravel_index(g.argmax(), g.shape)
    az = (0.5 - (i + .5) / w) * 2 * math.pi                    # Cycles: u = 0.5 - atan2(y, x) / 2pi
    return Vector((math.cos(el[j]) * math.cos(az), math.cos(el[j]) * math.sin(az), math.sin(el[j])))


def is_mirror(mat):
    if mat is None or mat.node_tree is None:
        return 0
    sf = surface(mat)
    for n in mat.node_tree.nodes:
        if sf is not None and n.name not in sf[0]:
            continue
        t = n.bl_idname
        if t in ("ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction"):
            return 2
        if t == "ShaderNodeBsdfTransparent":
            return 3                             # the ray goes on as a camera ray
        if t == "ShaderNodeBsdfPrincipled":
            g = lambda k: 0.5 if n.inputs[k].is_linked else float(n.inputs[k].default_value)
            if "Transmission Weight" in n.inputs and g("Transmission Weight") > 0.3:
                return 2
            if g("Roughness") < 0.35 and g("Metallic") > 0.5:
                return 1
        if t in ("ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic") and not n.inputs["Roughness"].is_linked \
                and n.inputs["Roughness"].default_value < 0.35:
            return 1
    return 0


# ------------------------------------------------------------- the sensors
class Sensors:
    def __init__(self, scene, inv):
        self.inv = inv
        self.pick, self.local, self.meshinfo = {}, {}, {}
        self.img, self.tex = {}, {}
        n = max(len(inv.names) - inv.extra, 1)
        self.per = int(np.clip(BUDGET // n, 4, 64))
        self.mats = []
        self.matid = {}
        self.anim = []
        self.world_anim = scene.world is not None and tree_is_animated(scene.world.node_tree)
        self.mirror = []
        self.lit = []
        self.glow = []                           # (object name, power in W) of meshes that light the scene
        self.skysun = None

    def mid(self, m):
        if m is None or m.node_tree is None:
            return -1
        if m.name_full not in self.matid:
            self.matid[m.name_full] = len(self.mats)
            self.mats.append(m); self.anim.append(tree_is_animated(m.node_tree))
            self.mirror.append(is_mirror(m)); self.lit.append(is_lit(m)); self.tex[len(self.mats) - 1] = textures(m, self.img)
        return self.matid[m.name_full]

    # faces of one evaluated object: centres, areas, material index, world size of 1 UV unit
    def info(self, i, ob, ev, need_uv=False):
        own = ev.type != "MESH"
        me = ev.to_mesh() if own else ev.data
        if me is None:
            return None
        nf = len(me.polygons)
        key = (i, nf)
        if key not in self.meshinfo:
            if self.inv.deform[i]:
                for k in [k for k in self.meshinfo if k[0] == i]:
                    del self.meshinfo[k]
            ar = np.empty(nf, np.float32); mi = np.zeros(nf, np.int32)
            if nf:
                me.polygons.foreach_get("area", ar); me.polygons.foreach_get("material_index", mi)
            uvw = 0.0
            uv = me.uv_layers.active
            if uv is not None and nf:
                xy = np.empty(len(me.loops) * 2, np.float32); uv.uv.foreach_get("vector", xy)
                xy = xy.reshape(-1, 2)
                st = np.empty(nf, np.int32); tot = np.empty(nf, np.int32)
                me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tot)
                nx = np.arange(len(xy)) + 1; nx[st + tot - 1] = st
                cr = xy[:, 0] * xy[nx, 1] - xy[nx, 0] * xy[:, 1]
                au = np.abs(np.add.reduceat(cr, st)) / 2
                if au.sum() > 1e-9:
                    uvw = math.sqrt(float(ar.sum()) / float(au.sum()))
            slots = [self.mid(s.material) for s in ob.material_slots] or [-1]
            self.meshinfo[key] = (np.array(slots)[np.clip(mi, 0, len(slots) - 1)], uvw, ar)
        return me, self.meshinfo[key], own

    def choose(self, i, ar):
        nf = len(ar); c = np.cumsum(ar, dtype=float)
        k = self.per                 # big faces get several points, so long thin parts are covered end to end
        f = np.searchsorted(c, (np.arange(k) + .5) / k * c[-1]) if c[-1] > 0 else np.arange(k) % nf
        self.pick[i] = (nf, np.clip(f, 0, nf - 1))

    def prepare(self, scene, dg):
        """Choose every object's points on the scene's first frame, so the same points
        are used no matter which part of the shot this run reads."""
        for i, nme in enumerate(self.inv.names):
            ob = bpy.data.objects.get(nme)
            ev = ob.evaluated_get(dg)
            try:
                q = self.info(i, ob, ev)
            except RuntimeError:
                continue
            if q is None:
                continue
            if len(q[1][2]):
                self.choose(i, q[1][2])
                g = max([glow_of(s.material) for s in ob.material_slots] or [0.0])
                if g > 0 and nme in scene.objects:
                    sc = float(np.mean(np.abs(ob.matrix_world.to_scale())))
                    self.glow.append((nme, g * float(q[1][2].sum()) * sc * sc))
            if q[2]:
                ev.to_mesh_clear()

        lamps = [o.data for o in scene.objects if o.type == "LIGHT" and not o.hide_render]
        # worth a shadow test: at least a tenth of the strongest lamp (a sun counts as 1000 W per unit)
        top = max([d.energy * (1000 if d.type == "SUN" else 1) for d in lamps] or [0.0])
        self.glow = sorted((g for g in self.glow if g[1] >= max(top / 10, 1e-6)), key=lambda g: -g[1])
        self.glow = [g for g in self.glow if g[1] >= self.glow[0][1] / 10][:2]
        if not lamps and not self.glow:
            self.skysun = sky_sun(scene.world)

    def snap(self, F, scene, dg, cast, hidden):
        inv = self.inv
        rx, ry = F.res
        F.hiddenset = hidden
        ppu0 = F.proj[0, 0] * rx / 2            # px per world unit at depth 1 (or ortho)
        F.ppu = (lambda d: np.full(np.shape(d), ppu0)) if F.ortho else (lambda d: ppu0 / np.maximum(d, 1e-6))
        rot = F.cam_mw[:3, :3] / np.linalg.norm(F.cam_mw[:3, :3], axis=0)
        camo = Vector(F.cam_mw[:3, 3]); fwd = Vector(-rot[:, 2])
        right, up = Vector(rot[:, 0]), Vector(rot[:, 1])
        ids = F.obj.reshape(F.grid[1], F.grid[0])

        def ray_to(p):
            """(is p the first thing the camera sees there, object id)"""
            if F.ortho:
                dist = (p - camo).dot(fwd); o = p - fwd * dist; d = fwd
            else:
                d = p - camo; dist = d.length; o = camo
                if dist < 1e-9:
                    return -9, 0.0, 0.0
                d = d / dist
            hit, loc, idx = cast(o, d, cam=True)
            return (idx if hit else -1), ((loc - o).length if hit else math.inf), dist

        def seen(P, slack=2e-3):
            """visible flags for world points (on screen, nothing solid in front)"""
            px, ok = F.project(P)
            ok &= (px[:, 0] >= 0) & (px[:, 0] < rx) & (px[:, 1] >= 0) & (px[:, 1] < ry)
            vis = np.zeros(len(P), bool)
            for k in np.flatnonzero(ok):
                _, hd, dist = ray_to(Vector(P[k]))
                vis[k] = hd >= dist * (1 - slack)
            return vis

        F.stride = {}                            # particles are sampled: 1 in how many
        F.mk = {}                                # (kind, key) -> P, visible, width px
        # ---- object markers
        for i, nme in enumerate(inv.names):
            ob = scene.objects.get(nme)
            if ob is None or nme in hidden:
                continue
            if i in F.boxes:                     # skip what is completely off screen
                q, okq = F.batch[i][:2]
                if okq and (q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > rx or q[:, 1].min() > ry):
                    continue
            if inv.deform[i] or i not in self.local:
                ev = ob.evaluated_get(dg)
                try:
                    r = self.info(i, ob, ev)
                except RuntimeError:
                    r = None
                if r is None:
                    continue
                me, (_, _, ar), own = r
                nf = len(ar)
                if nf == 0:
                    if own:
                        ev.to_mesh_clear()
                    continue
                if i not in self.pick:
                    self.choose(i, ar)
                nf0, f = self.pick[i]
                if nf != nf0:                    # faces change every frame (fluid): no fixed points
                    if own:
                        ev.to_mesh_clear()
                    continue
                L = []; last = -1; rep = 0
                for k in f:
                    po = me.polygons[int(k)]
                    rep = rep + 1 if k == last else 0
                    last = k; q = po.center
                    if rep:                      # towards the corners, in turn
                        vs = po.vertices; nv = len(vs)
                        m = (me.vertices[vs[rep % nv]].co + me.vertices[vs[(rep + 1) % nv]].co) / 2 if rep % 2 else me.vertices[vs[rep // 2 % nv]].co
                        q = q + (m - q) * (0.9, 0.6, 0.3)[rep // 2 % 3]
                    L.append(q[:])
                self.local[i] = np.array(L)
                if own:
                    ev.to_mesh_clear()
            L = self.local[i]
            P = (np.c_[L, np.ones(len(L))] @ F.mats[i].T)[:, :3]
            px, ok = F.project(P)
            cell, inside = F.cell_of(np.nan_to_num(px))
            vis = np.zeros(len(P), bool); wid = np.full(len(P), 99.0)
            dep = F.cam_depth(P)
            for k in np.flatnonzero(ok & inside):
                p = Vector(P[k])
                cj, ci = divmod(int(cell[k]), F.grid[0])
                pt = 1.0 / float(F.ppu(dep[k]))
                idx, hd, dist = ray_to(p)
                vis[k] = idx == i and hd >= dist - max(3 * pt, dist * 2e-3)
                if not vis[k]:
                    continue
                nb = ids[max(cj - 1, 0):cj + 2, max(ci - 1, 0):ci + 2]
                if (nb == i).all():
                    continue                     # wide here, no need to test
                for ax in (right, up, (right + up).normalized(), (right - up).normalized()):
                    out = 0
                    for sg in (THIN_PX / 2, -THIN_PX / 2):
                        j, h2, d2 = ray_to(p + ax * (sg * pt))
                        if j == i and abs(h2 - d2) < 24 * pt:
                            break
                        out += 1
                    if out == 2:
                        wid[k] = THIN_PX; break
            F.mk[("mk", i)] = (P, vis, wid)

        # ---- instances, particle hair, curves, particles, grease pencil, volumes
        F.gp = None; gpl = []; F.gpdraw = {}; vols = []
        seen_ps = set()
        ninst = 0
        for I in dg.object_instances:
            ob = I.object
            nme = ob.original.name
            if I.is_instance:
                par = I.parent.original.name if I.parent else ""
                if I.particle_system is not None or par in hidden or ob.type not in ("MESH", "CURVE"):
                    continue
                if par == nme and I.parent.type != "MESH" and I.matrix_world == I.parent.matrix_world:
                    continue                     # a curve / text object's own mesh, not a copy
                if F.copies and F.copies.get((nme, place(I.matrix_world)), 2) < 2:
                    continue
                ninst += 1
                if ninst > 3000:
                    continue
                bb = np.array([c[:] for c in ob.bound_box])
                M = np.array(I.matrix_world)
                B = (np.c_[np.vstack([bb.mean(0), bb]), np.ones(9)] @ M.T)[:, :3]
                w = float(np.median(np.ptp(B[1:], axis=0)) * F.ppu(F.cam_depth(B[:1]))[0])
                q, okq = F.project(B[:1])
                on = okq[0] and 0 <= q[0, 0] < rx and 0 <= q[0, 1] < ry
                if on:
                    _, hd, dist = ray_to(Vector(B[0]))
                    on = hd >= dist - np.linalg.norm(np.ptp(B[1:], axis=0))
                F.mk[("inst", (par, nme) + tuple(I.persistent_id))] = (B[:1], np.array([on]), np.array([w]))
                continue
            if nme in hidden:
                continue
            for ps in ob.particle_systems:
                st = ps.settings
                key = (nme, ps.name)
                if key in seen_ps:
                    continue
                seen_ps.add(key)
                if st.type == "HAIR" and st.render_type == "PATH":
                    top = 2 ** st.display_step       # Blender keeps no points past this one: they read (0,0,0)
                    steps = [int(round(top * q / 8)) for q in range(9)]
                    n = len(ps.particles)
                    P = np.array([ps.co_hair(ob, particle_no=a, step=k)[:] for a in range(0, n, max(1, n // 150))
                                  for k in steps]).reshape(-1, 3)
                    if len(P):
                        w = np.maximum(2 * st.root_radius * st.radius_scale * F.ppu(F.cam_depth(P)), 0.5)
                        F.mk[("hair", key)] = (P, seen(P, 1e-2), w)
                elif st.type == "EMITTER" and st.render_type in ("OBJECT", "COLLECTION"):
                    n = len(ps.particles)
                    if not n:
                        continue
                    P = np.empty(n * 3, np.float32); ps.particles.foreach_get("location", P)
                    al = np.empty(n, np.int32); ps.particles.foreach_get("alive_state", al)
                    sz = np.empty(n, np.float32); ps.particles.foreach_get("size", sz)
                    P = P.reshape(-1, 3).astype(float)
                    s_ = F.stride[("part", key)] = max(1, n // 1000); P, al, sz = P[::s_], al[::s_], sz[::s_]
                    io = st.instance_object
                    dim = float(max(io.dimensions)) if (st.render_type == "OBJECT" and io) else 1.0
                    alive = al == 3
                    vis = np.zeros(len(P), bool)
                    r_ = sz * dim / 2
                    q, okq = F.project(P)
                    for k in np.flatnonzero(alive & okq & (q >= 0).all(1) & (q < [rx, ry]).all(1)):
                        _, hd, dist = ray_to(Vector(P[k]))
                        vis[k] = hd >= dist - 1.5 * r_[k] - 1e-3 * dist
                    F.mk[("part", key)] = (P, vis, 2 * r_ * F.ppu(F.cam_depth(P)))
            if ob.type == "CURVES":
                cu = ob.data; n = len(cu.points)
                if n:
                    P = np.empty(n * 3, np.float32); cu.attributes["position"].data.foreach_get("vector", P)
                    P = (np.c_[P.reshape(-1, 3), np.ones(n)] @ np.array(ob.matrix_world).T)[:, :3][::max(1, n // 1500)]
                    ra = cu.attributes.get("radius")
                    r0 = float(ra.data[0].value) if ra else 0.005
                    F.mk[("hair", (nme, n))] = (P, seen(P, 1e-2), np.maximum(2 * r0 * F.ppu(F.cam_depth(P)), 0.5))
            elif ob.type == "POINTCLOUD":
                n = len(ob.data.points)
                if n:
                    P = np.empty(n * 3, np.float32); ob.data.attributes["position"].data.foreach_get("vector", P)
                    P = (np.c_[P.reshape(-1, 3), np.ones(n)] @ np.array(ob.matrix_world).T)[:, :3][::max(1, n // 1000)]
                    F.mk[("part", (nme, n))] = (P, seen(P, 1e-2), np.full(len(P), 2.0))
            elif ob.type == "GREASEPENCIL":
                gpl.append(nme)
            for m in ob.modifiers:
                if m.type == "FLUID" and m.fluid_type == "DOMAIN" and m.domain_settings.domain_type == "GAS":
                    vols.append((nme, m.name))
        F.vol = self.volume(F, scene, dg, vols)
        F.gp, F.gppts = self.pencil(F, scene, dg, gpl)

        # ---- per cell: material, texture detail, shadow, mirror
        n = len(F.obj)
        F.cmat = np.full(n, -1, np.int32); F.detail = np.zeros(n); F.alias = np.zeros(n, bool)
        F.repeat = np.full(n, np.inf)              # screen px after which the surface pattern looks the same again
        for i in np.unique(F.obj[F.obj >= 0]):
            ob = bpy.data.objects.get(inv.names[i]); ev = ob.evaluated_get(dg)
            try:
                r = self.info(i, ob, ev)
            except RuntimeError:
                continue
            if r is None:
                continue
            _, (fm, uvw, _), own = r
            if own:
                ev.to_mesh_clear()
            sel = np.flatnonzero(F.obj == i); fc = F.face[sel]
            good = (fc >= 0) & (fc < len(fm)); F.cmat[sel[good]] = fm[fc[good]]
            scale = float(np.mean(np.abs(ob.matrix_world.to_scale())))
            dims = float(np.median(ob.dimensions)) or 1.0
            for m in np.unique(F.cmat[sel]):
                if m < 0 or not self.tex[m]:
                    continue
                s2 = sel[F.cmat[sel] == m]; pu = F.ppu(F.depth[s2])
                tilt = np.abs((F.N[s2] * F.D[s2]).sum(1)) / np.maximum(np.linalg.norm(F.D[s2], axis=1), 1e-9)   # seen at an angle it looks squeezed
                for t in self.tex[m]:                              # no UVs (fluid): use the object size
                    unit = {"UV": uvw * scale, "Generated": dims, "Object": scale}.get(t[1], dims) or dims
                    if t[0] == "img":
                        ppt = unit * pu / (t[2] * t[3])            # screen px per texel
                        lv = np.clip(np.log2(1 / np.maximum(ppt, 1e-9)), 0, len(t[4]) - 1).astype(int)
                        d = np.array(t[4])[lv] / np.maximum(ppt, 1)
                        rep = t[5] or (1.0 if t[6] and max(ob.dimensions) > 1.5 * unit / t[2] else None)     # the pattern inside, or the whole picture tiled
                        rp = unit * pu / t[2] * rep if rep else None
                    else:
                        fpx = unit * pu * t[3] / t[2]              # px per square / stripe / blob
                        d = t[4] * np.where(fpx >= 2, 1 / np.maximum(fpx, 1e-9), fpx / 4)
                        F.alias[s2] |= fpx < 2
                        rp = fpx * t[5] if t[5] else None
                    if rp is not None:
                        F.repeat[s2] = np.minimum(F.repeat[s2], np.maximum(rp * tilt, 1.0))
                    F.detail[s2] = np.maximum(F.detail[s2], d)
        F.matfp = {m: fingerprint(self.mats[m].node_tree, F.frame) for m in range(len(self.mats)) if self.anim[m]}
        F.worldfp = fingerprint(scene.world.node_tree, F.frame) if self.world_anim else None

        L = sorted((o for o in scene.objects if o.type == "LIGHT" and not o.hide_render),
                   key=lambda o: -o.data.energy * (1000 if o.data.type == "SUN" else 1))[:2]
        F.lightpos = {o.name: np.array(o.matrix_world) for o in scene.objects if o.type == "LIGHT" and not o.hide_render}
        for nme, _ in self.glow:
            if nme not in F.dead:
                F.lightpos[nme] = np.array(scene.objects[nme].matrix_world)
        gw = F.grid[0]
        # ---- shadows
        F.sstep = 1 if F.culled and len(inv.names) <= 280 else 2
        kk = np.flatnonzero(F.obj >= 0); kk = kk[((kk % gw) % F.sstep == 0) & ((kk // gw) % F.sstep == 0)]
        kk = kk[np.array(self.lit + [True])[F.cmat[kk]]]
        F.shadow = np.full((n, 4), -1, np.int8)
        src = [(li, None if o.data.type == "SUN" else np.array(o.matrix_world.translation),
                np.array((o.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()), None) for li, o in enumerate(L)]
        for li, (nme, _) in enumerate(self.glow):
            i = inv.index[nme]
            if nme not in F.dead and i in F.boxes:
                src.append((2 + li, F.boxes[i].mean(0), None, nme))
        if self.skysun is not None:
            src.append((2, None, np.array(self.skysun), None))
        for li, lp, sd, own in src:
            if not len(kk):
                break
            P, N = F.P[kk], F.N[kk]
            N = np.where((N * F.D[kk]).sum(1, keepdims=True) > 0, -N, N)
            V = np.tile(sd, (len(kk), 1)) if lp is None else lp - P
            far = np.full(len(kk), 1e9) if lp is None else np.linalg.norm(V, axis=1)
            V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
            on = (N * V).sum(1) > 0
            if own is not None:
                on |= F.obj[kk] == inv.index[own]
            F.shadow[kk, li] = ~on
            if own is not None:                                  # the light itself is never in its own shadow
                F.shadow[kk[F.obj[kk] == inv.index[own]], li] = 0
                on &= F.obj[kk] != inv.index[own]
            w = np.flatnonzero(on)
            O = P[w] + N[w] * (1e-3 * np.maximum(F.depth[kk[w]], 1e-3))[:, None]
            F.shadow[kk[w], li] = F.blocked(O, V[w], far[w] * 0.999, own)
        F.step = 4 if F.culled else 2           # mirror rays cannot use the fast path
        sub = np.array([k for k in np.flatnonzero(F.obj >= 0) if (k % gw) % F.step == 0 and (k // gw) % F.step == 0], int)
        F.refl = np.full(n, -9, np.int32)
        mir = np.array(self.mirror + [0])
        for k in sub:
            t = mir[F.cmat[k]]
            if t == 0:
                continue
            d, nr = Vector(F.D[k]), Vector(F.N[k])
            if t == 1:
                d = d - 2 * d.dot(nr) * nr
            o = Vector(F.P[k]) + d * (1e-3 * max(F.depth[k], 1e-3))
            kind = {1: "glossy", 2: "transmission"}.get(int(t))      # what Cycles lets this ray see
            hit, loc, idx = cast(o, d, kind)
            if t >= 2 and hit and idx == F.obj[k]:                # out through the back side
                hit, loc, idx = cast(loc + d * (1e-3 * F.depth[k]), d, kind)
            F.refl[k] = idx if hit else -1

        cd = scene.camera.data
        F.camname = scene.camera.name
        F.fov = (float(F.proj[0, 0]), cd.shift_x, cd.shift_y)
        F.blur = scene.render.motion_blur_shutter if scene.render.use_motion_blur else 0.0
        F.seed = int(getattr(getattr(scene, "cycles", None), "use_animated_seed", False))

    # ---- simulated smoke / fire voxels, summed onto the label picture
    def volume(self, F, scene, dg, vols):
        if not vols:
            return None
        img = np.zeros(LW * LH)
        for nme, mod in vols:
            ev = scene.objects[nme].evaluated_get(dg); ds = ev.modifiers[mod].domain_settings
            g = np.array(ds.density_grid, np.float32)
            if not len(g):
                continue
            fl = np.array(ds.flame_grid, np.float32)
            if len(fl) == len(g):
                g = g + fl
            rs = np.array(ds.domain_resolution)
            up = round((len(g) / max(np.prod(rs), 1)) ** (1 / 3)); rs = rs * max(up, 1)
            if np.prod(rs) != len(g):
                continue
            k = np.flatnonzero(g > 0.01)
            ijk = np.c_[k % rs[0], (k // rs[0]) % rs[1], k // (rs[0] * rs[1])]
            bb = np.array([c[:] for c in ev.bound_box]); lo, hi = bb.min(0), bb.max(0)
            # 8 sub-points per voxel so big voxels leave no holes
            for off in np.array(np.meshgrid([.25, .75], [.25, .75], [.25, .75])).T.reshape(-1, 3):
                P = lo + (ijk + off) / rs * (hi - lo)
                P = (np.c_[P, np.ones(len(P))] @ np.array(ev.matrix_world).T)[:, :3]
                px, ok = F.project(P)
                c = np.floor(px / F.res * [LW, LH]).astype(int)
                ok &= (c >= 0).all(1) & (c < [LW, LH]).all(1)
                np.add.at(img, c[ok, 1] * LW + c[ok, 0], g[k][ok] / 8)
        return img.reshape(LH, LW)

    # ---- grease pencil strokes and fills, painted back to front
    def pencil(self, F, scene, dg, names):
        if not names:
            return None, None
        img = np.zeros((LH, LW), np.int32); pts = []
        order = sorted(names, key=lambda n: -F.cam_depth(np.array(scene.objects[n].matrix_world.translation[:])[None])[0])
        gd = F.depth.reshape(F.grid[1], F.grid[0])
        gd = gd[(np.arange(LH) * F.grid[1] // LH)][:, (np.arange(LW) * F.grid[0] // LW)]
        fronts = {}
        for nme in order:
            ob = scene.objects[nme]; ev = ob.evaluated_get(dg)
            gs = ev.evaluated_geometry(); g = gs.grease_pencil
            if g is None:
                continue
            mats = [s.material.grease_pencil if s.material else None for s in ob.material_slots]
            MW = np.array(ev.matrix_world)
            for li, l in enumerate(g.layers):
                k = None if l.hide or l.opacity <= 0 else l.current_frame()
                if k is None:
                    continue
                D = k.drawing; A = D.attributes; pos = A.get("position")
                n = len(pos.data) if pos else 0
                F.gpdraw[(nme, l.name)] = (k.frame_number, n)
                if not n:
                    continue
                P = np.empty(n * 3, np.float32); pos.data.foreach_get("vector", P)
                P = (np.c_[P.reshape(-1, 3), np.ones(n)] @ (MW @ np.array(l.matrix_local)).T)[:, :3]
                px, ok = F.project(P); dep = F.cam_depth(P)
                q = px / F.res * [LW, LH]
                rad = np.full(n, 0.01, np.float32)
                if A.get("radius"):
                    A["radius"].data.foreach_get("value", rad)
                wpx = np.maximum(rad * F.ppu(dep) * LW / F.res[0], 0.5)
                of = np.empty(len(D.curve_offsets), np.int32); D.curve_offsets.foreach_get("value", of)
                mi = np.zeros(len(of) - 1, np.int32)
                if A.get("material_index"):
                    A["material_index"].data.foreach_get("value", mi)
                # Blender 5.1+: fills are groups of curves sharing a fill_id, strokes have hide_stroke.
                # Older data: the material says whether it has a fill / a stroke.
                fid = hs = None
                if A.get("fill_id"):
                    fid = np.zeros(len(mi), np.int32); A["fill_id"].data.foreach_get("value", fid)
                if A.get("hide_stroke"):
                    hs = np.zeros(len(mi), bool); A["hide_stroke"].data.foreach_get("value", hs)
                on = ok & (px >= 0).all(1) & (px < F.res).all(1)
                done = set()
                pts.append(px[on])
                for s in range(len(of) - 1):
                    a, b = of[s], of[s + 1]
                    m = mats[mi[s]] if 0 <= mi[s] < len(mats) else None
                    if b - a < 1 or not ok[a:b].all() or (m and m.hide):
                        continue
                    zk = -1.0 if ob.show_in_front else round(float(dep[a:b].mean()), 4)
                    if zk not in fronts:
                        fronts[zk] = np.ones((LH, LW), bool) if zk == -1.0 else gd > zk * 0.999
                    front = fronts[zk]
                    has_fill = fid[s] > 0 and fid[s] not in done if fid is not None else bool(m and m.show_fill)
                    if m and has_fill and m.fill_color[3] > 0.05 and b - a > 2:
                        grp = [(a, b)]
                        if fid is not None:
                            done.add(fid[s])
                            for s2 in np.flatnonzero(fid == fid[s]):     # holes and islands
                                if s2 != s and of[s2 + 1] - of[s2] > 2 and ok[of[s2]:of[s2 + 1]].all():
                                    grp.append((of[s2], of[s2 + 1]))
                        if len(grp) == 1:
                            x0, y0, M = fill(q[a:b])
                        else:
                            x0 = y0 = 0; M = np.zeros((LH, LW), bool)
                            for g0, g1 in grp:
                                u, v, m2 = fill(q[g0:g1]); M[v:v + m2.shape[0], u:u + m2.shape[1]] ^= m2
                        h_, w_ = M.shape
                        img[y0:y0 + h_, x0:x0 + w_][M & front[y0:y0 + h_, x0:x0 + w_]] = colour(m.fill_color)
                    if (not hs[s] if hs is not None else m is None or m.show_stroke) and (m is None or m.color[3] > 0.05):
                        line(img, q[a:b], wpx[a:b], colour(m.color) if m else 1, front)
        P = np.vstack(pts) if pts else np.zeros((0, 2))
        return img, P[::max(1, len(P) // 3000)]


def colour(c):
    r, g, b = (int(srgb(x) * 31) for x in c[:3])
    return 1 + r * 1024 + g * 32 + b


def fill(q):
    """Inside of a closed outline, as (x0, y0, mask of just its box)."""
    x0 = int(min(max(math.floor(q[:, 0].min()), 0), LW)); y0 = int(min(max(math.floor(q[:, 1].min()), 0), LH))
    x1 = int(min(max(math.ceil(q[:, 0].max()) + 1, 0), LW)); y1 = int(min(max(math.ceil(q[:, 1].max()) + 1, 0), LH))
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return 0, 0, np.zeros((0, 0), bool)
    a, b = q, np.roll(q, -1, 0)
    sw = a[:, 1] > b[:, 1]
    lo, hi = np.where(sw[:, None], b, a), np.where(sw[:, None], a, b)
    j0 = np.clip(np.ceil(lo[:, 1] - .5), y0, y1).astype(int); j1 = np.clip(np.ceil(hi[:, 1] - .5), y0, y1).astype(int)
    n = np.maximum(j1 - j0, 0)
    k = np.repeat(np.arange(len(q)), n)
    j = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + j0[k]
    x = lo[k, 0] + (j + .5 - lo[k, 1]) / (hi[k, 1] - lo[k, 1]) * (hi[k, 0] - lo[k, 0])
    c = np.clip(np.ceil(x - .5), x0, x1).astype(int) - x0
    M = np.bincount((j - y0) * (w + 1) + c, minlength=h * (w + 1)).reshape(h, w + 1)
    return x0, y0, (np.cumsum(M, 1)[:, :w] % 2).astype(bool)


def line(img, q, w, col, front):
    if len(q) > 1:
        st = np.maximum(np.ceil(np.abs(np.diff(q, axis=0)).max(1)).astype(int), 1)
        st = np.minimum(st, 400)
        k = np.repeat(np.arange(len(st)), st)
        t = (np.arange(len(k)) - np.repeat(np.cumsum(st) - st, st)) / st[k]
        w = w[k]; q = q[k] + t[:, None] * (q[k + 1] - q[k])
    r = int(min(math.ceil(float(np.median(w)) - .5), 8))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            c = np.floor(q + [dx, dy]).astype(int)
            c = c[(c >= 0).all(1) & (c < [LW, LH]).all(1)]
            c = c[front[c[:, 1], c[:, 0]]]
            img[c[:, 1], c[:, 0]] = col


# ------------------------------------------------------------- features
def p95(x):
    return float(np.percentile(x, 95)) if len(x) else 0.0


def grown(m):
    """3x3 dilation of a grid mask"""
    q = np.pad(m, 1)
    return q[:-2, :-2] | q[:-2, 1:-1] | q[:-2, 2:] | q[1:-1, :-2] | q[1:-1, 1:-1] | q[1:-1, 2:] | q[2:, :-2] | q[2:, 1:-1] | q[2:, 2:]


def shadow_change(a, c, b, tracked, pxa, pxb):
    """Cells whose light / shadow state differs between N-1 and N+1. Still camera: same
    cell. Moving camera: the same SURFACE POINT, with one sample of slack, so a still
    shadow sliding through the picture is not a change."""
    if np.allclose(a.cam_mw, b.cam_mw, atol=1e-7) and np.allclose(a.proj, b.proj, atol=1e-7):
        same = (a.obj == b.obj) & (a.obj >= 0)
        return ((a.shadow >= 0) & (b.shadow >= 0) & same[:, None] & (a.shadow != b.shadow)).any(1)
    gw, gh = c.grid; st = c.sstep; out = np.zeros(len(c.obj), bool)
    k = np.flatnonzero(tracked); k = k[((k % gw) % st == 0) & ((k // gw) % st == 0)]
    sam = []
    for t, px in ((a, pxa), (b, pxb)):
        cell, inside = t.cell_of(np.nan_to_num(px[k], nan=-1e6)); cell = (cell // gw // st * st) * gw + (cell % gw) // st * st
        sam.append((t, cell, inside & (t.obj[cell] == c.obj[k])))
    ok = sam[0][2] & sam[1][2]; k = k[ok]
    calm = (sam[0][1][ok] == sam[1][1][ok]) & (np.linalg.norm(pxb[k] - pxa[k], axis=1) < 1)      # shifts under 1 px: no slack needed
    for li in range(a.shadow.shape[1]):
        (A, ca, _), (B, cb, _) = sam; ca, cb = ca[ok], cb[ok]
        sa, sb = A.shadow[ca, li], B.shadow[cb, li]; diff = (sa >= 0) & (sb >= 0) & (sa != sb)
        if not diff.any():
            continue
        near = [[grown((t.shadow[:, li].reshape(gh, gw)[::st, ::st]) == v) for v in (0, 1)] for t in (A, B)]
        get = lambda g, cell: g[cell // gw // st, (cell % gw) // st]
        ina = np.where(sb == 0, get(near[0][0], ca), get(near[0][1], ca))      # N+1's state also found close by at N-1
        inb = np.where(sa == 0, get(near[1][0], cb), get(near[1][1], cb))
        out[k[diff & (calm | ~(ina & inb))]] = True
    return out


def sensor_features(a, c, b, f, travel, hit, tracked, inv, pxa, pxb):
    rx, ry = c.res; gw, gh = c.grid
    acc = {k: [[], [], [], [], []] for k in KINDS}           # px, travel, middev, hidden, width
    hair = []
    for key, (P, vis, w) in c.mk.items():
        if not vis.any():
            continue
        px, _ = c.project(P)
        A, B = a.mk.get(key), b.mk.get(key)
        tr = np.full(len(P), np.nan); md = tr.copy(); hid = np.ones(len(P), bool)
        if A is not None and B is not None and len(A[0]) == len(P) == len(B[0]):
            qa, oa = a.project(A[0]); qb, ob = b.project(B[0])
            ok = oa & ob
            if key[0] == "part":                              # born or dead: no motion to follow
                ok &= (A[1] | B[1])
            tr[ok] = np.linalg.norm(qb - qa, axis=1)[ok]
            md[ok] = np.linalg.norm(px - (qa + qb) / 2, axis=1)[ok]
            hid = ~(A[1] & B[1])
            if key[0] == "hair":
                hair.append((px[vis], (qb - qa)[vis], np.flatnonzero(vis) // 9))
        for k, s in ((key[0], vis), ("thin", vis & (w <= 8.0) if key[0] == "mk" else None)):
            if s is None:
                continue
            for lst, v in zip(acc[k], (px, tr, md, hid, w)):
                lst.append(v[s])
    for k in KINDS:
        if not acc[k][0]:
            for s in ("n", "frac", "travel_p95_px", "middev_p95_px", "hidden_frac", "jump_frac"):
                f[f"{k}_{s}"] = 0.0
            continue
        px, tr, md, hid, w = (np.concatenate(v) for v in acc[k])
        g = np.isfinite(tr)
        f[f"{k}_n"] = len(px) if k != "part" else sum(int(v.sum()) * c.stride.get(q, 1) for q, (_, v, _) in c.mk.items() if q[0] == "part")
        cell = np.floor(px / [rx, ry] * [gw, gh]).astype(int)
        f[f"{k}_frac"] = len({tuple(x) for x in cell.tolist()}) / (gw * gh)
        f[f"{k}_travel_p95_px"] = p95(tr[g]); f[f"{k}_middev_p95_px"] = p95(md[g])
        f[f"{k}_hidden_frac"] = float(hid.mean()) if len(hid) else 0.0
        f[f"{k}_jump_frac"] = float((tr[g] / 2 > w[g]).sum() / len(px)) if len(px) else 0.0
    cross = {}
    for px, fl, sid in hair:
        for (x, y), v, s in zip(np.floor(px / [rx, ry] * [gw, gh]).astype(int).tolist(), fl, sid):
            cross.setdefault((x, y), []).append((s, v))
    nx = sum(1 for v in cross.values() if len({s for s, _ in v}) > 1 and
             np.linalg.norm(np.ptp(np.array([q for _, q in v]), axis=0)) > 2)
    f["hair_cross_frac"] = nx / (gw * gh)

    z = np.zeros((LH, LW), np.int32)
    A, C, B = (z if t.gp is None else t.gp for t in (a, c, b))
    f["gp_frac"] = float((C > 0).mean()); f["gp_diff_frac"] = float((A != B).mean())
    f["gp_new_frac"] = float(((C != A) & (C != B)).mean())
    live = [k for k, v in c.gpdraw.items() if v[1]]
    f["gp_redrawn_frac"] = float(np.mean([a.gpdraw.get(k) != c.gpdraw[k] or b.gpdraw.get(k) != c.gpdraw[k] for k in live])) if live else 0.0
    sh = []
    if c.gp is not None and len(c.gppts):
        for t in (a, b):
            if t.gp is None or not len(t.gppts):
                continue
            kd = KDTree(len(t.gppts))
            for i, p in enumerate(t.gppts):
                kd.insert((p[0], p[1], 0), i)
            kd.balance()
            sh += [kd.find((p[0], p[1], 0))[2] for p in c.gppts[::4]]
    f["gp_shift_p95_px"] = p95(sh)

    z = np.zeros((LH, LW))
    A, C, B = (z if t.vol is None else t.vol for t in (a, c, b))
    top = max(A.max(), B.max(), C.max(), 1e-6); lim = 0.05 * top
    f["vol_frac"] = float((C > 0.02 * top).mean()) if C.max() > 0 else 0.0
    f["vol_diff_frac"] = float((np.abs(A - B) > lim).mean())
    f["vol_new_frac"] = float((np.abs(C - (A + B) / 2) > lim).mean())

    # fluid surfaces: distance from the surface at N to the surface at N-1 / N+1
    sh = []
    for i in np.unique(c.obj[hit & ~tracked & ~c.inst]):
        s = np.flatnonzero((c.obj == i) & ~tracked)[::3]
        for t in (a, b):
            u = np.flatnonzero(t.obj == i)
            if not len(u):
                continue
            kd = KDTree(len(u))
            for k in u:
                kd.insert(t.P[k], int(k))
            kd.balance()
            for k in s:
                _, j, _ = kd.find(c.P[k])
                sh.append(abs(float((c.P[k] - t.P[j]) @ t.N[j])) * float(c.ppu(c.depth[k])))
    f["fluid_shift_p95_px"] = p95(sh)

    mv = np.nan_to_num(travel) > 1.0
    f["tex_detail"] = float(c.detail.mean()); f["tex_detail_moving"] = float((c.detail * mv).mean())
    f["tex_alias_frac"] = float((c.alias & mv).mean())
    # repeating pattern: how far it moves between N-1 and N+1, in repeats. From half a repeat on, the wrong copy is the nearer match
    rr = np.where(mv, np.nan_to_num(travel) / c.repeat, 0.0)
    f["pattern_frac"] = float((np.isfinite(c.repeat) & mv).mean())
    f["pattern_slip_frac"] = float((rr >= 0.5).mean())
    f["pattern_risk"] = float(np.minimum(rr, 1.0).mean())
    ch = [m for m in c.matfp if max(fdiff(a.matfp.get(m), b.matfp.get(m)), fdiff(a.matfp.get(m), c.matfp[m])) > 1e-4]
    f["mat_change_frac"] = float(np.isin(c.cmat, ch).mean()) if ch else 0.0
    f["world_node_change"] = fdiff(a.worldfp, b.worldfp)
    pop = np.zeros((gh, gw), bool); npop = 0
    for nme in (a.hiddenset ^ c.hiddenset) | (b.hiddenset ^ c.hiddenset):
        i = inv.index.get(nme)
        if i is None or i not in c.boxes:
            continue
        q, ok = c.project(c.boxes[i])
        if not ok.all():
            continue
        lo = np.clip(np.floor(q.min(0) / [rx, ry] * [gw, gh]), 0, [gw, gh]).astype(int)
        hi = np.clip(np.ceil(q.max(0) / [rx, ry] * [gw, gh]), 0, [gw, gh]).astype(int)
        if (hi > lo).all():
            npop += 1; pop[lo[1]:hi[1], lo[0]:hi[0]] = True
    f["pop_n"] = npop; f["pop_frac"] = float(pop.mean())
    c.shchg = shadow_change(a, c, b, tracked, pxa, pxb)
    f["shadow_change_frac"] = float(c.shchg.sum() * c.sstep ** 2 / len(c.obj))
    f["light_move"] = max([float(np.abs(a.lightpos[k] - b.lightpos[k]).max()) for k in a.lightpos if k in b.lightpos] or [0.0])
    f["mirror_frac"] = float((c.refl > -9).sum() * c.step ** 2 / len(c.obj))
    r = (a.refl > -9) & (b.refl > -9)
    f["mirror_change_frac"] = float((r & (a.refl != b.refl)).sum() * c.step ** 2 / len(c.obj))
    f["fov_change"] = abs(b.fov[0] / a.fov[0] - 1) + abs(b.fov[1] - a.fov[1]) + abs(b.fov[2] - a.fov[2])
    Ra, Rb = (t.cam_mw[:3, :3] / np.linalg.norm(t.cam_mw[:3, :3], axis=0) for t in (a, b))
    R = Ra.T @ Rb
    f["cam_roll_deg"] = abs(math.degrees(math.atan2(R[1, 0], R[0, 0])))
    f["cam_switch"] = int(a.camname != c.camname or b.camname != c.camname)
    f["focus_change"] = abs(b.focus - a.focus) / max(a.focus, b.focus, 1e-6) + abs(b.fstop - a.fstop) if c.dof else 0.0
    f["blur_px"] = f["travel_p95_px"] / 2 * c.blur
    f["animated_seed"] = c.seed
