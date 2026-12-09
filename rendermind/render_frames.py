"""Runs inside Blender. Renders only the frames it is told to.
    blender -b scene.blend -P render_frames.py -- job.json
job.json: {"frames": [1, 3], "out": folder, "times": times.json}   or   {"info": info.json} to only read the settings"""
import bpy, sys, json, os, time
job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
s = bpy.context.scene; r = s.render
if "info" in job:
    json.dump(dict(start=s.frame_start, end=s.frame_end, step=s.frame_step, x=r.resolution_x, y=r.resolution_y, pct=r.resolution_percentage,
                   blur=r.use_motion_blur, camera=s.camera is not None, engine=r.engine), open(job["info"], "w"))
else:
    if r.engine == "CYCLES" and s.cycles.device == "GPU":          # the file asks for the GPU: make sure Blender has one switched on
        cy = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cy.compute_device_type = kind
            except TypeError:
                continue                              # not on this computer
            cy.get_devices()
            if any(d.type == kind for d in cy.devices):
                for d in cy.devices:
                    d.use = d.type == kind
                print("[render] GPU:", kind, [d.name for d in cy.devices if d.use], flush=True)
                break
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGB"; r.image_settings.color_depth = "8"
    r.use_file_extension = True
    want, times = set(job["frames"]), {}
    for f in range(min(s.frame_start, min(want)), max(want) + 1):      # step through EVERY frame, so simulations stay right
        s.frame_set(f)
        if f in want:
            r.filepath = os.path.join(job["out"], f"{f:04d}.png")
            t = time.time(); bpy.ops.render.render(write_still=True); times[f] = time.time() - t
            print(f"[render] {f} {times[f]:.2f}", flush=True)
    json.dump(times, open(job["times"], "w"))
