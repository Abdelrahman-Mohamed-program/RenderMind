# RenderMind

A Blender add-on for faster rendering without breaking complex scenes. Blender renders the risky frames, and an AI called RIFE makes the safe ones.

Graduation project by Abdelrahman Mohamed, Kevin Bassem and Merna Moawed.

## Install
1. Put the `rendermind` folder in a zip file.
2. In Blender: Edit > Preferences > Add-ons > Install from Disk, and choose the zip.
3. In the 3D view, press N, open the RenderMind tab and press **Install RIFE**. It downloads PyTorch once.
4. Save your scene and press **Interpolate**. The frames are saved next to your .blend file.

Tested with Blender 5.1.1 on a Mac with Apple silicon.

## How it works
1. `small_reader.py` measures every frame of the 3D scene, without rendering it.
2. `scheduler.py` plans the frames: every 2nd frame is rendered, and some of the others are check frames.
3. `rife_step.py` lets RIFE make the check frames and compares them with the real renders.
4. `scheduler.py` and `reader/plain_scorer.py` decide which of the other frames are safe for RIFE.
5. `run.py` runs all the steps. `__init__.py` is the panel.

![What the reader sees](docs/what_the_reader_sees.jpg)

## Status
The Complexity Scorer is a first version. On our 21 test scenes it gave 279 frames to RIFE, 7 of them broken (below 35 dB), and saved 8.2% of the time. This was not a blind test: one rule was made after seeing these scenes.

## Credits
RIFE 4.25 by hzwer, MIT licence: https://github.com/hzwer/Practical-RIFE
