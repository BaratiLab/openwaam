# Impeller build

A centrifugal impeller in Ti-6Al-4V, from parameters to an animation of the build, the map of possible defects and the distortion estimate.

    python plan.py 0          # geometry, layers, robot motion, RAPID / G-code / joint CSV   (1 min)
    python draw.py            # impeller.stl and the drawings
    mkdir ti64 in718 ss316
    python thermal.py Ti-6Al-4V ti64   # thermal history (200 C interpass), defect map, distortion   (45 min on 2 cores)
    cd ti64 && python ../render.py thermal.npz     # the animation, scene by scene, written into ti64/         (15 min)
    printf "file 's0.mp4'\nfile 's1.mp4'\nfile 's2.mp4'\nfile 's3.mp4'\nfile 's4.mp4'\nfile 's5.mp4'\nfile 's6.mp4'\n" > list.txt
    ffmpeg -f concat -safe 0 -i list.txt -c copy openwaam_impeller_build.mp4

The same build in three alloys, side by side (one column per alloy, then the comparison chart):

    python thermal.py IN718 in718; python thermal.py 316L ss316
    for a in 'ti64 "Ti-6Al-4V" Ti-6Al-4V' 'in718 "Inconel 718" IN718' 'ss316 "316L stainless" 316L'; do eval python panel.py $a stats; done
    python compose.py prep
    for a in ...; do for s in build cool defects distortion; do eval python panel.py $a $s; done; done
    python compose.py all; python compose.py chart
    # then join ti64/s0.mp4 ti64/s1.mp4 c_build.mp4 c_cool.mp4 c_defects.mp4 c_distortion.mp4 c_chart.mp4 with the concat demuxer

Needs `openwaam[bullet]` and ffmpeg. See docs/impeller.md for what comes out and what to make of it.
