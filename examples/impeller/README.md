# Impeller build

A centrifugal impeller in Ti-6Al-4V, from parameters to an animation of the build.

    python plan.py 0          # geometry, layers, robot motion, RAPID / G-code / joint CSV   (1 min)
    python draw.py            # impeller.stl and the drawings
    python thermal.py         # part-scale thermal history with a 200 C interpass limit     (20 min on 2 cores)
    python render.py thermal.npz     # the animation, scene by scene                         (5 min)
    printf "file 's0.mp4'\nfile 's1.mp4'\nfile 's2.mp4'\nfile 's3.mp4'\nfile 's4.mp4'\n" > list.txt
    ffmpeg -f concat -safe 0 -i list.txt -c copy openwaam_impeller_build.mp4

Needs `openwaam[bullet]` and ffmpeg. See docs/impeller.md for what comes out and what to make of it.
