"""RenderMind - the small Scene Reader. Runs inside Blender. Does not render and does not decide anything.

For every frame N it looks at three moments: BEFORE (N-1), NOW (N) and AFTER (N+1).
RIFE would get the pictures of BEFORE and AFTER and have to invent NOW. We measure how hard that is.

    1 shoot_rays         which object is at each spot of the picture?
    2 follow_points      where was that spot before, and where does it go after?  -> speed
    3 find_hidden        which spots are covered, or outside the picture, before or after?
    4 find_motion_edges  where do two neighbouring things move differently?
    5 measure_boxes      a box around every object: fastest one, small fast ones, crossing ones
    6 shape_change       which spots bend, instead of moving in one piece?
    7 change             how much did lamps, sky and glowing materials change?
    8 pattern_slip       does a checkerboard / brick / stripe pattern move half a repeat or more?
    9 more causes        moving texture detail, thin parts, hair, all particles, glow, noise, lamp colour, motion blur

Run:  blender -b scene.blend -P small_reader.py -- --out reader.csv --start 1 --end 100
Output: one CSV row per frame: the 14 values the Complexity Scorer uses, plus 8 more causes (algorithm 9).
"""
import argparse, csv, math, sys
import bpy
import numpy as np
from mathutils import Vector

GRID_W, GRID_H = 160, 90      # rays across and down: 14,400 rays per frame
MOVES = 1.0                   # px: less than this counts as standing still
EDGE_JUMP = 2.0               # px: neighbours whose motion differs by more than this make an edge
SOLID = {"MESH", "CURVE", "SURFACE", "META", "FONT"}       # object types a ray can hit
NOTHING = -1                  # the object number of the sky


# ================================================================ small helpers
def to_numpy(matrix):
    return np.array([list(row) for row in matrix])


def move(points, matrix):
    """Multiply 3D points by a 4x4 matrix (move + rotate + scale)."""
    with_one = np.c_[points, np.ones(len(points))]
    return (with_one @ matrix.T)[:, :3]


def distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


# ================================================================ before we start
def show_like_render(scene):
    """The viewport can hide things the render shows. Make both the same (only in memory, the file is not saved)."""
    def put(thing, setting, value):
        try:
            setattr(thing, setting, value)
        except AttributeError:
            pass                                                      # linked from another file: read only

    def open_collections(layer):
        put(layer, "hide_viewport", False)
        if not layer.collection.hide_render:
            put(layer.collection, "hide_viewport", False)
        for child in layer.children:
            open_collections(child)

    put(scene.render, "use_simplify", False)
    open_collections(bpy.context.view_layer.layer_collection)
    for ob in scene.objects:
        put(ob, "hide_viewport", False)
        if ob.name in bpy.context.view_layer.objects:
            ob.hide_set(False)
        if ob.type in SOLID:
            put(ob, "display_type", "TEXTURED")
        for mod in ob.modifiers:
            if mod.type != "PARTICLE_SYSTEM":
                put(mod, "show_viewport", mod.show_render)
            if mod.type in ("SUBSURF", "MULTIRES"):
                put(mod, "levels", mod.render_levels)
        for system in ob.particle_systems:
            put(system.settings, "display_percentage", 100)


def names_in_render(scene):
    """Names of the solid objects the final render shows on this frame."""
    shown = set()

    def walk(collection):
        if not collection.hide_render:
            shown.update(ob.name for ob in collection.objects)
            for child in collection.children:
                walk(child)
    walk(scene.collection)
    in_layer = set(bpy.context.view_layer.objects.keys())
    return {ob.name for ob in scene.objects
            if ob.name in shown and ob.name in in_layer and ob.type in SOLID
            and not ob.hide_render and ob.visible_camera
            and max(abs(s) for s in ob.matrix_world.to_scale()) > 1e-6 and not only_fog(ob)}


def only_fog(ob):
    """A box filled with fog has no surface, so rays must fly through it."""
    def is_fog(mat):
        out = mat.node_tree and mat.node_tree.get_output_node("ALL")
        return bool(out and out.inputs["Volume"].is_linked and not out.inputs["Surface"].is_linked)
    mats = [slot.material for slot in ob.material_slots if slot.material]
    return bool(mats) and all(is_fog(m) for m in mats)


def sky_is_plain(scene):
    """One flat sky colour: when the camera turns, nothing in the sky seems to move."""
    tree = scene.world and scene.world.node_tree
    return not tree or not any(n.type.startswith("TEX_") and n.type != "TEX_COORD" for n in tree.nodes)


# ================================================================ one moment in time
class Moment:
    """Everything we note down at one frame."""

    def __init__(self, scene, numbers):
        self.frame = scene.frame_current
        self.depsgraph = bpy.context.evaluated_depsgraph_get()        # Blender's finished scene: animation, physics, modifiers
        self.width = scene.render.resolution_x * scene.render.resolution_percentage / 100
        self.height = scene.render.resolution_y * scene.render.resolution_percentage / 100
        cam = scene.camera
        self.to_camera = np.linalg.inv(to_numpy(cam.matrix_world))
        lens = to_numpy(cam.calc_matrix_camera(self.depsgraph, x=int(self.width), y=int(self.height)))
        self.to_screen = lens @ self.to_camera
        self.px_per_unit = lens[0, 0] * self.width / 2                # px of a 1 m thing that is 1 m away
        self.flat_camera = cam.data.type == "ORTHO"
        self.seed = scene.cycles.seed if scene.render.engine == "CYCLES" else 0

        self.visible = names_in_render(scene)
        self.numbers = numbers                                        # object name -> number
        for name in sorted(self.visible):
            numbers.setdefault(name, len(numbers))
        self.shoot_rays(scene)
        self.read_objects(scene)
        self.read_lights(scene)

    # ---------------------------------------------------------- 3D -> picture
    def project(self, points, w=1.0):
        """3D points -> pixels. w=0 means a direction (the sky, infinitely far away)."""
        h = np.c_[points, np.full(len(points), w)] @ self.to_screen.T
        in_front = h[:, 3] > 1e-9
        px = h[:, :2] / np.where(in_front, h[:, 3], np.nan)[:, None]  # far things get smaller: divide by the distance
        return (px + 1) / 2 * [self.width, self.height]               # from -1..1 to pixels

    def depth(self, points):
        """How far in front of the camera."""
        return -move(points, self.to_camera)[:, 2]

    def spot_at(self, px):
        """Pixels -> which spot of the ray grid (-1 = outside the picture)."""
        px = np.nan_to_num(px, nan=-1e6, posinf=-1e6, neginf=-1e6)
        col = np.floor(px[:, 0] / self.width * GRID_W).astype(int)
        row = np.floor(px[:, 1] / self.height * GRID_H).astype(int)
        inside = (col >= 0) & (col < GRID_W) & (row >= 0) & (row < GRID_H)
        return np.where(inside, row * GRID_W + col, -1)

    # ---------------------------------------------------------- algorithm 1
    def first_hit(self, scene, start, direction):
        """The first thing along a ray that the render shows: (name, point, normal, face, is it a copy) or None."""
        for _ in range(20):
            hit, point, normal, face, ob, matrix = scene.ray_cast(self.depsgraph, start, direction)
            if not hit:
                return None
            name = ob.original.name
            if name not in self.places:
                home = scene.objects.get(name)
                self.places[name] = home.matrix_world.copy() if home else None
            copy = matrix != self.places[name]                        # particles and instances: the same mesh at another place
            if copy or name in self.visible:
                return name, point, normal, face, copy
            start = point + direction * max(1e-4, (point - start).length * 1e-5)     # not in the render: continue behind it
        return None

    def shoot_rays(self, scene):
        """One ray through the middle of every spot. Remember what it hits, like a very rough picture."""
        n = GRID_W * GRID_H
        self.obj = np.full(n, NOTHING)                                # object number
        self.face = np.full(n, -1)
        self.point = np.full((n, 3), np.nan)                          # 3D place that was hit
        self.normal = np.zeros((n, 3))
        self.ray = np.zeros((n, 3))                                   # direction of the ray
        self.copy = np.zeros(n, bool)
        self.places = {}
        cam = scene.camera.matrix_world
        turn = cam.to_3x3()
        top_right, low_right, low_left, top_left = scene.camera.data.view_frame(scene=scene)
        for k in range(n):
            x, y = (k % GRID_W + 0.5) / GRID_W, (k // GRID_W + 0.5) / GRID_H
            on_frame = low_left + (low_right - low_left) * x + (top_left - low_left) * y
            if self.flat_camera:
                start, direction = cam @ Vector((on_frame.x, on_frame.y, 0)), turn @ Vector((0, 0, -1))
            else:
                start, direction = cam.translation, turn @ on_frame
            direction = direction.normalized()
            self.ray[k] = direction
            hit = self.first_hit(scene, start, direction)
            if hit:
                name, self.point[k], self.normal[k], self.face[k], self.copy[k] = hit
                self.obj[k] = self.numbers.setdefault(name, len(self.numbers))

    # ---------------------------------------------------------- objects and lights
    def read_objects(self, scene):
        self.matrix, self.centres, self.box, self.pattern, self.seen = {}, {}, {}, {}, set()
        self.particles = 0
        self.all_particles, self.hair, self.face_look = 0, 0, {}
        hit_numbers = set(self.obj.tolist())
        for name in self.visible:
            ob = scene.objects[name].evaluated_get(self.depsgraph)
            i = self.numbers[name]
            mesh = ob.data if ob.type == "MESH" else ob.to_mesh()     # curves and text are turned into a mesh first
            if mesh is None or not len(mesh.vertices):
                continue
            self.matrix[i] = to_numpy(ob.matrix_world)
            if ob.type == "MESH":
                corners = np.array([c[:] for c in ob.bound_box])
            else:
                v = np.array([p.co[:] for p in mesh.vertices]); lo, hi = v.min(0), v.max(0)
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            self.box[i] = move(corners, self.matrix[i])
            if i in hit_numbers:
                self.seen.add(i)
                centres = np.empty(len(mesh.polygons) * 3, np.float32)
                mesh.polygons.foreach_get("center", centres)
                self.centres[i] = centres.reshape(-1, 3).astype(float)
                self.pattern[i] = pattern_size(ob)
                self.face_look[i] = face_looks(ob, mesh)
            elif self.small_but_visible(scene, name, mesh):
                self.seen.add(i)
            for system in ob.particle_systems:
                if system.settings.type == "EMITTER" and system.settings.render_type in ("OBJECT", "COLLECTION"):
                    self.particles += sum(p.alive_state == "ALIVE" for p in system.particles)
                if system.settings.type == "EMITTER" and system.settings.render_type != "NONE":
                    self.all_particles += sum(p.alive_state == "ALIVE" for p in system.particles)
                if system.settings.type == "HAIR":
                    children = system.settings.rendered_child_count if system.settings.child_type != "NONE" else 0
                    self.hair += len(system.particles) * max(1, children)
            if ob.type != "MESH":
                ob.to_mesh_clear()

    def small_but_visible(self, scene, name, mesh):
        """A small object can slip between the rays. Shoot at 8 of its own points to see if it shows."""
        step = max(1, len(mesh.vertices) // 8)
        points = move(np.array([mesh.vertices[k].co[:] for k in range(0, len(mesh.vertices), step)][:8]), self.matrix[self.numbers[name]])
        on_screen = self.spot_at(self.project(points)) >= 0
        cam = scene.camera.matrix_world
        for p in points[on_screen]:
            p = Vector(p)
            forward = cam.to_3x3() @ Vector((0, 0, -1))
            start = p - forward * (p - cam.translation).dot(forward) if self.flat_camera else cam.translation
            hit = self.first_hit(scene, start, (p - start).normalized())
            if hit and hit[0] == name:
                return True
        return False

    def read_lights(self, scene):
        """Strength of every lamp, of the sky, and of every glowing material."""
        self.lamps = {ob.name: ob.data.energy for ob in scene.objects if ob.type == "LIGHT" and not ob.hide_render}
        self.lamp_colour = {ob.name: np.array(ob.data.color[:]) for ob in scene.objects if ob.type == "LIGHT" and not ob.hide_render}
        self.hair += sum(len(ob.data.curves) for ob in scene.objects if ob.type == "CURVES" and not ob.hide_render)
        self.sky, self.sky_colour, self.glow = {}, np.zeros(3), {}
        for node in (scene.world.node_tree.nodes if scene.world and scene.world.node_tree else []):
            if node.type == "BACKGROUND":
                self.sky["sky"] = node.inputs["Strength"].default_value
                self.sky_colour = np.array(node.inputs["Color"].default_value[:3])
                break
        for mat in bpy.data.materials:
            for node in (mat.node_tree.nodes if mat.node_tree else []):
                strength = node.inputs.get("Strength" if node.type == "EMISSION" else "Emission Strength")
                if node.type in ("EMISSION", "BSDF_PRINCIPLED") and strength and not strength.is_linked:
                    self.glow[mat.name, node.name] = strength.default_value


# ================================================================ algorithm 2
def follow_points(now, other):
    """Where is each spot of NOW at the OTHER moment?
    bent:  the real place. rigid: the place if the object had moved in one piece."""
    bent = np.full_like(now.point, np.nan)
    rigid = np.full_like(now.point, np.nan)
    for i in now.centres:
        if i not in other.matrix:
            continue
        spots = np.flatnonzero((now.obj == i) & ~now.copy)
        local = move(now.point[spots], np.linalg.inv(now.matrix[i]))  # place on the object itself
        rigid[spots] = move(local, other.matrix[i])
        old, new = now.centres[i], other.centres.get(i)
        if new is not None and len(old) == len(new):                  # same faces: add how far the hit face moved
            face = np.minimum(now.face[spots], len(old) - 1)
            bent[spots] = move(local + new[face] - old[face], other.matrix[i])
    return bent, rigid


# ================================================================ algorithm 3
def find_hidden(now, other, points, px):
    """Which spots of NOW cannot be seen at the OTHER moment?"""
    spot = other.spot_at(px)
    outside = spot < 0
    sky = now.obj == NOTHING
    there = other.obj[spot]                                           # what is at that place then
    my_depth = other.depth(points)
    its_depth = other.depth(other.point)[spot]
    spot_size = other.width / GRID_W / other.px_per_unit * (1 if other.flat_camera else my_depth)     # in metres
    covered = (there != now.obj) & (its_depth < my_depth * 0.99)      # another object stands in front
    itself = ((there == now.obj) & (its_depth < my_depth - 2 * spot_size)         # another part of the same object does
              & (distance(other.point[spot], points) > 3 * spot_size))
    sky_covered = sky & (there != NOTHING)
    return outside | np.where(sky, sky_covered, covered | itself)


# ================================================================ algorithm 4
def find_motion_edges(now, motion):
    """Share of spots next to ANOTHER object that moves differently."""
    ids = now.obj.reshape(GRID_H, GRID_W)
    m = np.nan_to_num(motion).reshape(GRID_H, GRID_W, 2)
    known = np.isfinite(motion[:, 0]).reshape(GRID_H, GRID_W)
    edge = np.zeros((GRID_H, GRID_W), bool)
    side = (ids[:, 1:] != ids[:, :-1]) & known[:, 1:] & known[:, :-1] & (distance(m[:, 1:], m[:, :-1]) > EDGE_JUMP)
    up = (ids[1:] != ids[:-1]) & known[1:] & known[:-1] & (distance(m[1:], m[:-1]) > EDGE_JUMP)
    edge[:, 1:] |= side; edge[:, :-1] |= side
    edge[1:] |= up; edge[:-1] |= up
    return edge.mean()


# ================================================================ algorithm 5
def measure_boxes(before, now, after, speed):
    """Fastest object (px), number of objects that move further than their own size, number of moving pairs that cross."""
    fastest, small_fast, moving = 0.0, 0, []
    for i in now.box:
        if i not in before.box or i not in after.box or i not in (before.seen | now.seen | after.seen):
            continue
        b, n, a = before.project(before.box[i]), now.project(now.box[i]), after.project(after.box[i])
        if not np.isfinite([b, n, a]).all():
            continue                                                  # part of it is behind the camera
        low, high = n.min(0), n.max(0)
        if high[0] < 0 or high[1] < 0 or low[0] > now.width or low[1] > now.height:
            continue                                                  # outside the picture
        travel = distance(a, b).max()
        if high[0] - low[0] > now.width or high[1] - low[1] > now.height:
            mine = speed[(now.obj == i) & np.isfinite(speed)]         # bigger than the picture: use only the part we see
            travel = mine.max() if len(mine) else 0.0
        fastest = max(fastest, travel)
        small_fast += travel > max(np.linalg.norm(high - low), MOVES)
        own_move = distance(now.project(after.box[i]), now.project(before.box[i])).max()     # same camera twice: only the object's own move
        if own_move > MOVES:
            moving.append((low, high))
    crossing = 0
    for k, (low1, high1) in enumerate(moving):
        for low2, high2 in moving[k + 1:]:
            crossing += (low1[0] < high2[0] and low2[0] < high1[0]    # they overlap left-right
                         and low1[1] < high2[1] and low2[1] < high1[1])     # and up-down
    return fastest, small_fast, crossing


# ================================================================ algorithm 6
def shape_change(before, after, bent_b, rigid_b, bent_a, rigid_a):
    """Share of spots that end up somewhere else than a stiff object would."""
    off_b = distance(before.project(bent_b), before.project(rigid_b))
    off_a = distance(after.project(bent_a), after.project(rigid_a))
    return np.mean(np.nan_to_num(np.maximum(off_b, off_a)) > MOVES)


# ================================================================ algorithm 7
def change(before, after):
    """Biggest change of any strength: 0 = same, 1 = fully on or off."""
    biggest = 0.0
    for key in before.keys() & after.keys():
        x, y = before[key], after[key]
        biggest = max(biggest, abs(y - x) / max(abs(x), abs(y), 1e-6))
    return biggest


# ================================================================ algorithm 8
REPEAT = {"TEX_CHECKER": math.sqrt(2), "TEX_BRICK": 0.5, "TEX_WAVE": 0.314}      # size of one repeat at scale 1


def pattern_size(ob):
    """Size in metres after which the object's pattern looks the same again (infinite = no pattern)."""
    smallest = math.inf
    for slot in ob.material_slots:
        for node in (slot.material.node_tree.nodes if slot.material and slot.material.node_tree else []):
            if node.type in REPEAT and any(out.is_linked for out in node.outputs):
                smallest = min(smallest, float(np.median(ob.dimensions)) * REPEAT[node.type] / max(node.inputs["Scale"].default_value, 1e-6))
    return smallest


def pattern_slip(now, speed):
    """Share of spots whose pattern moves half a repeat or more. Then RIFE matches the wrong square."""
    size = np.array([now.pattern.get(i, math.inf) for i in now.obj.tolist()])
    px = size * now.px_per_unit / (1 if now.flat_camera else np.maximum(now.depth(now.point), 1e-6))
    tilt = np.abs((now.normal * now.ray).sum(1))                      # seen from the side it looks squeezed
    repeat = np.maximum(px * tilt, 1.0)
    return np.mean((np.nan_to_num(speed) > MOVES) & (np.nan_to_num(speed) / repeat >= 0.5))


# ================================================================ algorithm 9: more causes the tests found
def material_look(mat):
    """(has a texture, glows) for one material."""
    nodes = mat.node_tree.nodes if mat and mat.node_tree else []
    textured = any(n.type.startswith("TEX_") and n.type != "TEX_COORD" and any(o.is_linked for o in n.outputs) for n in nodes)
    glows = False
    for n in nodes:
        if n.type not in ("EMISSION", "BSDF_PRINCIPLED"):
            continue
        strength = n.inputs.get("Strength" if n.type == "EMISSION" else "Emission Strength")
        colour = n.inputs.get("Color" if n.type == "EMISSION" else "Emission Color")
        if strength and colour and (strength.is_linked or strength.default_value > 0) \
                and (colour.is_linked or max(colour.default_value[:3]) > 0):        # black glow is no glow
            glows = True
    return textured, glows


def face_looks(ob, mesh):
    """For every face of the object: [has a texture, glows]."""
    looks = np.array([material_look(slot.material) for slot in ob.material_slots] or [(False, False)])
    index = np.zeros(len(mesh.polygons), int)
    mesh.polygons.foreach_get("material_index", index)
    return looks[np.minimum(index, len(looks) - 1)]


def more_causes(before, now, after, speed):
    """Causes from the tests that algorithms 1-8 do not cover."""
    textured, glowing = np.zeros(len(now.obj), bool), np.zeros(len(now.obj), bool)
    for i, looks in now.face_look.items():
        spots = np.flatnonzero(now.obj == i)
        face = np.clip(now.face[spots], 0, len(looks) - 1)
        textured[spots], glowing[spots] = looks[face, 0], looks[face, 1]
    moving = np.nan_to_num(speed) > MOVES
    ids = now.obj.reshape(GRID_H, GRID_W)
    thin = np.zeros((GRID_H, GRID_W), bool)                         # one spot wide: both neighbours show something else
    thin[:, 1:-1] |= (ids[:, 1:-1] != ids[:, :-2]) & (ids[:, 1:-1] != ids[:, 2:])
    thin[1:-1] |= (ids[1:-1] != ids[:-2]) & (ids[1:-1] != ids[2:])
    thin = thin.ravel() & (now.obj != NOTHING)
    colour = [np.abs(after.lamp_colour[k] - before.lamp_colour[k]).max() for k in before.lamp_colour.keys() & after.lamp_colour.keys()]
    scene = bpy.context.scene
    return {
        "texture_moving_frac": np.mean(textured & moving),          # fine detail painted on: textures
        "thin_moving_frac": np.mean(thin & moving),                 # fine detail in the shape: wires, leaf edges, strands
        "hair_strands": now.hair,                                   # too thin for the rays: just count them
        "particles_all": now.all_particles,                         # every live particle, drawn in any way
        "glow_frac": np.mean(glowing),                              # glowing area on screen
        "noise_changes": float(scene.render.engine == "CYCLES" and (scene.cycles.use_animated_seed or before.seed != after.seed)),
        "light_colour_delta": max(colour, default=0.0),             # 0 = same colour, 1 = e.g. white to black
        "motion_blur": float(scene.render.use_motion_blur),
    }


# ================================================================ one row of the CSV
def measure(before, now, after, plain_sky):
    bent_b, rigid_b = follow_points(now, before)
    bent_a, rigid_a = follow_points(now, after)
    px_b, px_a = before.project(bent_b), after.project(bent_a)
    sky = now.obj == NOTHING
    here = now.project(now.ray[sky], w=0)
    px_b[sky] = here if plain_sky else before.project(now.ray[sky], w=0)
    px_a[sky] = here if plain_sky else after.project(now.ray[sky], w=0)
    motion = px_a - px_b                                              # px moved from BEFORE to AFTER
    speed = np.linalg.norm(motion, axis=1)
    known = np.isfinite(speed)

    hidden_b = find_hidden(now, before, bent_b, px_b) & known
    hidden_a = find_hidden(now, after, bent_a, px_a) & known
    fastest, small_fast, crossing = measure_boxes(before, now, after, speed)
    return {
        "frame": now.frame,
        "travel_p95_px": np.percentile(speed[known], 95) if known.any() else 0.0,       # 95% of the spots are slower than this
        "occ_one_frac": np.mean(hidden_b ^ hidden_a),                 # RIFE sees it in only one of its two pictures
        "occ_both_frac": np.mean(hidden_b & hidden_a),                # RIFE never sees it
        "motion_edge_frac": find_motion_edges(now, motion),
        "moving_box_pairs": crossing,
        "obj_travel_max_px": fastest,
        "n_fast_small": small_fast,
        "nonrigid_frac": shape_change(before, after, bent_b, rigid_b, bent_a, rigid_a),
        "light_energy_delta": change(before.lamps, after.lamps),
        "world_change": change(before.sky, after.sky) + np.abs(after.sky_colour - before.sky_colour).max(),
        "emit_change": change(before.glow, after.glow),
        "particles_alive": now.particles,
        "id_change_frac": np.mean(before.obj != after.obj),
        "pattern_slip_frac": pattern_slip(now, speed),
        **more_causes(before, now, after, speed),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--res-pct", type=int, default=100)
    args, _ = p.parse_known_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = (int(v) for v in args.res.split("x"))
    scene.render.resolution_percentage = args.res_pct
    show_like_render(scene)
    plain_sky = sky_is_plain(scene)

    numbers, moments, rows = {}, [], []
    for frame in range(min(scene.frame_start, args.start), args.end + 1):     # from the first frame, so physics is right
        scene.frame_set(frame)
        if frame < args.start:
            continue
        moments = (moments + [Moment(scene, numbers)])[-3:]           # keep only the last three
        if len(moments) == 3:
            rows.append(measure(*moments, plain_sky))
    with open(args.out, "w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0].keys())
        table.writeheader()
        for row in rows:
            table.writerow({k: round(float(v), 5) if k != "frame" else v for k, v in row.items()})


if __name__ == "__main__":
    main()
