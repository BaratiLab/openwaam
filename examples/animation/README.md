# Robot-to-melt-pool animation

    pip install "openwaam[bullet]"        # also needs ffmpeg on the PATH
    python record.py 0.3e-3 1.5 rec.npz   # two-way co-simulation, about 20 min on two cores
    python render.py rec.npz              # writes openwaam_robot_to_meltpool.mp4 (24 s, 1280x720)

`record.py` runs the coupled arm and fluid solver and stores a section of the
melt pool, the deposit height map, the arm's joint angles and the exchanged
signals every 4 ms. `render.py` draws the PyBullet cell, moves the camera down
to the torch, and cross-fades into the fluid solver's view of the same instant.
