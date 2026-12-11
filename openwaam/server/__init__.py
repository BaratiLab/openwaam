"""A small web server around the planning and build-simulation chain.

    pip install "openwaam[server]"
    openwaam serve --port 8000

Someone uploads an STL or a photo of a part, chooses an alloy, arc settings and a robot, and gets back the sliced
beads, the robot motion, the programs and, on request, a simulated build with its thermal history. See docs/server.md.
"""
from .jobs import JobSpec, SpecError, load_part, run_job

__all__ = ["JobSpec", "SpecError", "load_part", "run_job"]
