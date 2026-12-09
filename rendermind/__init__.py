bl_info = {
    "name": "RenderMind",
    "author": "RenderMind Team",
    "version": (0, 2, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > RenderMind",
    "description": "Complexity-aware rendering and frame interpolation assistant",
    "category": "Render",
}

import csv
import json
import os
import signal
import subprocess
import sys
import textwrap

import bpy
from bpy.props import IntProperty, StringProperty


# ---------------------------------------------------------------------------
# BACKEND
# The panel starts run.py as a separate program, so Blender does not freeze.
# run.py writes its progress to status.json. A timer reads that file twice a second.
# ---------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))


class Job:
    """The run that is going on now (one at a time)."""
    process = None
    folder = ""
    installing = False  # True while PyTorch is being downloaded
    step = 0
    text = ""
    lines = []          # result, shown when it is finished


def preferences(context):
    return context.preferences.addons[__package__].preferences


def packages():
    """Where "Install RIFE" puts PyTorch. It stays there when the add-on is updated."""
    return bpy.utils.user_resource('DATAFILES', path="rendermind_packages")


def blender_python():
    name = "python.exe" if os.name == "nt" else f"python{sys.version_info.major}.{sys.version_info.minor}"
    return os.path.join(sys.prefix, "bin", name)


def rife_ready(context):
    return bool(preferences(context).own_python) or os.path.isdir(os.path.join(packages(), "torch"))


def launch(command, log):
    env = dict(os.environ, PYTHONPATH=packages(), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    with open(log, "w") as f:
        Job.process = subprocess.Popen(command, stdout=f, stderr=f, env=env, start_new_session=True)
    Job.step, Job.text, Job.lines = 0, "Starting", []
    bpy.app.timers.register(watch, first_interval=0.5)


def install():
    """Download PyTorch and OpenCV once, with Blender's own Python. RIFE itself is already in the add-on."""
    Job.folder, Job.installing = os.path.dirname(packages()), True
    os.makedirs(Job.folder, exist_ok=True)
    launch([blender_python(), "-m", "pip", "install", "--upgrade", "--target", packages(),
            "torch", "numpy", "opencv-python-headless"], os.path.join(Job.folder, "rendermind_install.txt"))
    Job.text = "Downloading PyTorch. This can take a few minutes"


def start(operator, context, blend=None, read_only=False):
    """Start run.py on a saved .blend file. blend=None means the open file."""
    python = bpy.path.abspath(preferences(context).own_python) or blender_python()
    problem = None
    if Job.process:
        problem = "RenderMind is already running."
    elif blend is None and not bpy.data.filepath:
        problem = "Save your file first. RenderMind works on the saved file."
    elif blend is not None and not os.path.isfile(blend):
        problem = "Choose a .blend file."
    elif not os.path.isfile(python):
        problem = "Python was not found: " + python
    elif not read_only and not rife_ready(context):
        problem = "Press Install RIFE first."
    if problem:
        operator.report({'ERROR'}, problem)
        return {'CANCELLED'}

    if blend is None and bpy.data.is_dirty:            # some files look changed right after opening, so only warn
        operator.report({'WARNING'}, "Unsaved changes are not used. RenderMind works on the saved file.")
    blend = blend or bpy.data.filepath
    Job.folder = os.path.splitext(blend)[0] + "_rendermind"
    os.makedirs(Job.folder, exist_ok=True)
    status = os.path.join(Job.folder, "status.json")
    if os.path.exists(status):
        os.remove(status)
    command = [python, os.path.join(HERE, "run.py"), blend, "--out", Job.folder,
               "--python", python, "--blender", bpy.app.binary_path]
    if read_only:
        command.append("--read-only")
    launch(command, os.path.join(Job.folder, "log.txt"))
    return {'FINISHED'}


def watch():
    """Read status.json and redraw the panel. Returns the seconds until the next look."""
    if Job.process is None:
        return None
    finished = Job.process.poll() is not None
    if Job.installing:
        if finished:
            ok = Job.process.returncode == 0
            Job.text = "RIFE is ready" if ok else "Install failed. Check the internet and see rendermind_install.txt"
            Job.process, Job.installing = None, False
        redraw()
        return None if finished else 0.5
    status = {}
    try:
        with open(os.path.join(Job.folder, "status.json")) as f:
            status = json.load(f)
        Job.step, Job.text = status["step"], status["text"]
    except (OSError, ValueError):
        pass                                # not written yet
    if finished:
        Job.process = None
        if status.get("done"):
            Job.text, Job.lines = "Done", result_lines()
        elif not status.get("failed"):
            Job.text = "STOPPED: see log.txt in the result folder"
    redraw()
    return None if finished else 0.5


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def result_lines():
    report = os.path.join(Job.folder, "report.json")
    if os.path.exists(report):
        with open(report) as f:
            r = json.load(f)
        return [f"Frames: {r['frames']}",
                f"Rendered by Blender: {r['rendered']}",
                f"Made by RIFE: {r['by_rife']}",
                f"Check frames RIFE passed: {r['checks_passed']} of {r['checks']}",
                f"Time: {r['seconds_total']:.0f} s",
                f"Full render, estimated: {r['full_render_estimate']:.0f} s",
                f"Time saved: {r['saved_pct']}%"]
    with open(os.path.join(Job.folder, "reader.csv")) as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return [float(row[name]) for row in rows]
    light = [a + b + c for a, b, c in zip(column("light_energy_delta"), column("world_change"), column("emit_change"))]
    return [f"Frames read: {len(rows)}",
            f"Fastest object: {max(column('obj_travel_max_px')):.0f} px",
            f"Most area hidden or revealed: {100 * max(column('occ_one_frac')):.1f}%",
            f"Most area changing shape: {100 * max(column('nonrigid_frac')):.1f}%",
            f"Frames with a light change: {sum(v > 0.001 for v in light)}",
            f"Frames with a slipping pattern: {sum(v > 0.01 for v in column('pattern_slip_frac'))}"]


def stop():
    """Stop run.py and everything it started."""
    if Job.process and Job.process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(Job.process.pid)])
        else:
            os.killpg(Job.process.pid, signal.SIGTERM)
    Job.process, Job.installing = None, False
    Job.text = "STOPPED by you"


# ---------------------------------------------------------------------------
# CAROUSEL ITEMS
# ---------------------------------------------------------------------------

ITEMS = (
    {
        "label": "Browse",
        "operator": "rendermind.browse",
        "icon": 'FILEBROWSER',
        "description": (
            "Choose another .blend file. We read it, render the risky frames "
            "and let RIFE make the safe ones."
        ),
    },
    {
        "label": "Interpolate",
        "operator": "rendermind.interpolate",
        "icon": 'IPO_BEZIER',
        "description": (
            "We read the open scene, render the risky frames in Blender "
            "and let RIFE make the safe ones. Save your file first."
        ),
    },
    {
        "label": "Info",
        "operator": "rendermind.info",
        "icon": 'INFO',
        "description": "A small brief about our add-on's aim, how it works and the team.",
    },
    {
        "label": "Render",
        "operator": "rendermind.render",
        "icon": 'RENDER_STILL',
        "description": "Run a normal render of the currently open scene.",
    },
    {
        "label": "Test",
        "operator": "rendermind.test",
        "icon": 'CHECKMARK',
        "description": "Only read the scene and show what we measured. Nothing is rendered.",
    },
    {
        "label": "Exit",
        "operator": "rendermind.exit",
        "icon": 'QUIT',
        "description": "Close the add-on.",
    },
)


def wrapped_label(layout, context, text, scale_y=0.85):
    """Draw text wrapped to the current panel width."""
    width_px = context.region.width if context.region else 300
    chars = max(12, int(width_px / (8 * context.preferences.system.ui_scale)))
    col = layout.column(align=True)
    col.scale_y = scale_y
    for line in textwrap.wrap(text, chars):
        col.label(text=line)


# ---------------------------------------------------------------------------
# OPERATORS
# ---------------------------------------------------------------------------

class RENDERMIND_OT_nav(bpy.types.Operator):
    """Move the carousel"""
    bl_idname = "rendermind.nav"
    bl_label = "Navigate"
    bl_options = {'INTERNAL'}

    step: IntProperty(default=1)

    def execute(self, context):
        wm = context.window_manager
        wm.rendermind_index = (wm.rendermind_index + self.step) % len(ITEMS)
        return {'FINISHED'}


class RENDERMIND_OT_browse(bpy.types.Operator):
    """Choose a file, render the risky frames and let RIFE make the safe ones"""
    bl_idname = "rendermind.browse"
    bl_label = "Browse"

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.blend", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        return start(self, context, blend=self.filepath)


class RENDERMIND_OT_interpolate(bpy.types.Operator):
    """Render the risky frames of the open scene and let RIFE make the safe ones"""
    bl_idname = "rendermind.interpolate"
    bl_label = "Interpolate"

    def execute(self, context):
        return start(self, context)


class RENDERMIND_OT_info(bpy.types.Operator):
    """About RenderMind"""
    bl_idname = "rendermind.info"
    bl_label = "About RenderMind"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        layout.label(text="RenderMind", icon='INFO')
        for text in (
            "Aim: faster rendering without breaking complex scenes.",
            "How it works: the Scene Reader measures every frame. Blender renders "
            "the risky frames and an AI called RIFE makes the safe ones.",
            "The Complexity Scorer is a first version. It can still let a broken frame through.",
            "Team: Abdelrahman Mohamed, Kevin Bassem, Merna Moawed",
        ):
            wrapped = textwrap.wrap(text, 60)
            col = layout.column(align=True)
            col.scale_y = 0.85
            for line in wrapped:
                col.label(text=line)
            layout.separator()

    def execute(self, context):
        return {'FINISHED'}


class RENDERMIND_OT_render(bpy.types.Operator):
    """Run a normal render of the open scene"""
    bl_idname = "rendermind.render"
    bl_label = "Render"

    def execute(self, context):
        bpy.ops.render.render('INVOKE_DEFAULT')
        return {'FINISHED'}


class RENDERMIND_OT_test(bpy.types.Operator):
    """Only read the scene. Nothing is rendered"""
    bl_idname = "rendermind.test"
    bl_label = "Test"

    def execute(self, context):
        return start(self, context, read_only=True)


class RENDERMIND_OT_install(bpy.types.Operator):
    """Download PyTorch, which RIFE needs to run. Only once"""
    bl_idname = "rendermind.install"
    bl_label = "Install RIFE (one time)"

    def execute(self, context):
        if not Job.process:
            install()
        return {'FINISHED'}


class RENDERMIND_OT_stop(bpy.types.Operator):
    """Stop the run"""
    bl_idname = "rendermind.stop"
    bl_label = "Stop"

    def execute(self, context):
        stop()
        return {'FINISHED'}


class RENDERMIND_OT_open(bpy.types.Operator):
    """Open the folder with the finished frames"""
    bl_idname = "rendermind.open"
    bl_label = "Open result folder"

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=Job.folder)
        return {'FINISHED'}


class RenderMindPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    own_python: StringProperty(name="Own Python (optional)", subtype='FILE_PATH',
                               description="Leave empty. Only if you already have a Python with PyTorch and OpenCV")

    def draw(self, context):
        self.layout.prop(self, "own_python")


def _close_addon():
    """Runs on a timer so the operator has finished before it is unregistered."""
    try:
        bpy.ops.preferences.addon_disable(module=__package__)
    except Exception as exc:
        print("RenderMind: could not close add-on:", exc)
    return None


class RENDERMIND_OT_exit(bpy.types.Operator):
    """Close the add-on"""
    bl_idname = "rendermind.exit"
    bl_label = "Exit"

    def execute(self, context):
        bpy.app.timers.register(_close_addon, first_interval=0.1)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# PANEL
# ---------------------------------------------------------------------------

class RENDERMIND_PT_main(bpy.types.Panel):
    bl_label = "RenderMind"
    bl_idname = "RENDERMIND_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RenderMind"

    def draw(self, context):
        layout = self.layout
        wm = context.window_manager
        index = wm.rendermind_index % len(ITEMS)
        count = len(ITEMS)

        # Welcome message
        wrapped_label(
            layout, context,
            "We are RenderMind, where we are here to aid you with your projects.",
        )
        layout.separator()

        # Carousel row: [<] [prev (dim)] [CURRENT] [next (dim)] [>]
        prev_item = ITEMS[(index - 1) % count]
        cur_item = ITEMS[index]
        next_item = ITEMS[(index + 1) % count]

        row = layout.row(align=True)

        sub = row.row(align=True)
        sub.scale_x = 0.6
        sub.scale_y = 1.8
        op = sub.operator("rendermind.nav", text="", icon='TRIA_LEFT')
        op.step = -1

        sub = row.row(align=True)
        sub.scale_x = 0.9
        sub.scale_y = 1.4
        sub.active = False  # dimmed
        op = sub.operator("rendermind.nav", text=prev_item["label"])
        op.step = -1

        sub = row.row(align=True)
        sub.scale_x = 2.2
        sub.scale_y = 1.8
        sub.operator(cur_item["operator"], text=cur_item["label"], icon=cur_item["icon"])

        sub = row.row(align=True)
        sub.scale_x = 0.9
        sub.scale_y = 1.4
        sub.active = False  # dimmed
        op = sub.operator("rendermind.nav", text=next_item["label"])
        op.step = 1

        sub = row.row(align=True)
        sub.scale_x = 0.6
        sub.scale_y = 1.8
        op = sub.operator("rendermind.nav", text="", icon='TRIA_RIGHT')
        op.step = 1

        # Page indicator
        info = layout.row()
        info.alignment = 'CENTER'
        info.label(text=f"{index + 1} / {count}")

        # Description box
        box = layout.box()
        box.label(text=cur_item["label"], icon=cur_item["icon"])
        wrapped_label(box, context, cur_item["description"])

        if not rife_ready(context) and not Job.process:
            layout.operator("rendermind.install", icon='IMPORT')

        # Progress and result
        if Job.text:
            box = layout.box()
            if Job.process and not Job.installing:
                box.progress(factor=Job.step / 8, text=f"Step {Job.step} of 8")
            wrapped_label(box, context, Job.text)
            lines = box.column(align=True)
            for line in Job.lines:
                lines.label(text=line)
            if Job.process:
                box.operator("rendermind.stop", icon='CANCEL')
            else:
                box.operator("rendermind.open", icon='FILE_FOLDER')


# ---------------------------------------------------------------------------
# REGISTRATION
# ---------------------------------------------------------------------------

classes = (
    RENDERMIND_OT_nav,
    RENDERMIND_OT_browse,
    RENDERMIND_OT_interpolate,
    RENDERMIND_OT_info,
    RENDERMIND_OT_render,
    RENDERMIND_OT_test,
    RENDERMIND_OT_install,
    RENDERMIND_OT_stop,
    RENDERMIND_OT_open,
    RenderMindPreferences,
    RENDERMIND_OT_exit,
    RENDERMIND_PT_main,
)


def register():
    bpy.types.WindowManager.rendermind_index = IntProperty(default=0)
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    stop()
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    if hasattr(bpy.types.WindowManager, "rendermind_index"):
        del bpy.types.WindowManager.rendermind_index


