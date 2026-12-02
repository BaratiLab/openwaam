import sys, os, subprocess, numpy as np
from PIL import Image
import render_base as R
W, H, FPS = R.W, R.H, R.FPS
if sys.argv[1] == "test":
    for f in map(int, sys.argv[2:]): Image.fromarray(R.frame_build(f)).save(f"k_{f}.png"); print(f)
else:
    lo, hi = int(sys.argv[1]), int(sys.argv[2]); tag = f"c_robot_{lo:04d}"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", tag + ".tmp.mp4"], stdin=subprocess.PIPE)
    for f in range(lo, hi): ff.stdin.write(np.ascontiguousarray(R.frame_build(f)).tobytes())
    ff.stdin.close()
    if ff.wait() == 0: os.replace(tag + ".tmp.mp4", "../" + tag + ".mp4")
