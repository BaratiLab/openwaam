#!/usr/bin/env python
"""Change any default or hard-coded value of OpenWAAM from outside the package, for one run.

Written mainly for LLM agents that test OpenWAAM against a paper: every value a paper may fix (bead shape,
track spacing, plate, grids, material data, defect thresholds, rates, server limits) can be set from one
YAML profile or from --set KEY=VALUE, without editing a file of the package. The changes live in the
running process only; nothing on disk is modified.

    python tools/override_defaults.py list [--grep TEXT]          named knobs, their current values and meaning
    python tools/override_defaults.py audit [--out docs/knobs.md] every default, dataclass field and constant
    python tools/override_defaults.py get KEY [KEY ...]           current value of a knob or of any address
    python tools/override_defaults.py check -c PROFILE [--set K=V] [--plan --stl F]  apply, print old -> new; --plan: plan the part
    python tools/override_defaults.py job   -c PROFILE [--set K=V] [--stl F] [--out DIR | --jobs-dir DIR]
                                                                  one web-server job (same code as the browser app)
    python tools/override_defaults.py serve -c PROFILE [--port 8765] [--timeout-h 6]
                                                                  the web server; its job processes get the overrides too
    python tools/override_defaults.py cli   -c PROFILE -- run wall    any `openwaam ...` command with the overrides
    python tools/override_defaults.py run   -c PROFILE -- script.py   any Python script with the overrides

From Python:
    import sys; sys.path.insert(0, "tools"); import override_defaults as od
    od.apply({"bead.aspect_ratio": 1.26, "plan.step_over_mm": 2.0})

KEYS. A key is either a named knob (see `list`) or a direct address of any value in the package:

    module:Name                      module constant or class attribute       openwaam.server.jobs:MAX_SIZE_M
    module:Class.field               dataclass field default                  openwaam.process:Process.efficiency
    module:func(param)               keyword default of a function            openwaam.workflow:thermal_history(final_cooling)
    module:Class.method(param)       keyword default of a method              openwaam.robot.bead:BeadModel.from_process(aspect_ratio)
    module:Class(param)              same as Class.field (constructor)        openwaam.partscale.thermal:ThermalConfig(h_base)
    module:DICT[key]                 dict entry                               openwaam.process:MELTING_REFERENCE[a]
    module:DICT[key].field           field of a (frozen) object in a dict     openwaam.materials:MATERIALS[ER70S-6].rho

Append "!" to a function/method/constructor parameter to FORCE it: the value is used even when a caller passes
its own (a plain default only applies when the caller leaves the argument out). Example: the web server passes
setting="isotropic" to estimate_distortion, so only `openwaam.partscale:estimate_distortion(setting)!` changes it.

Values are YAML: 1.26, 2e-3, [0.18, 0.18], null, true, "text". Units are those of the target (SI unless the
knob name says _mm, _C, _deg ...).

Limits. Constants read inside compiled Numba kernels (melt-pool and part-scale thermal kernels) are frozen when
the kernel compiles and cannot be changed this way; `docs/knobs.md` lists them. A default is not a model input
when the calling code passes its own value: use "!" or a named knob, and check with `check`.
"""
from __future__ import annotations

import argparse
import ast
import contextvars
import dataclasses
import functools
import importlib
import inspect
import json
import os
import pkgutil
import re
import runpy
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if (REPO / "openwaam" / "__init__.py").exists() and str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))            # this checkout's package, also when it is not installed

ENV_PROFILE, ENV_SET, ENV_TOOLS = "OPENWAAM_OVERRIDES", "OPENWAAM_OVERRIDES_SET", "OPENWAAM_OVERRIDE_TOOLS"
OPTIONAL = ("openwaam.robot.bullet", "openwaam.cosim", "openwaam.server.app", "openwaam.ml", "openwaam.ml.beads",
            "openwaam.reconstruct", "openwaam.viz")

# ======================================================================================================== utilities
def import_all():
    """Import every openwaam module that imports, so that copies made by `from x import y` can be found."""
    import openwaam
    skipped = {}
    for m in pkgutil.walk_packages(openwaam.__path__, "openwaam."):
        if m.name.endswith((".__main__",)) or ".tests" in m.name:
            continue
        try:
            importlib.import_module(m.name)
        except Exception as e:                      # optional dependencies (pybullet, fastapi, sklearn, ...)
            skipped[m.name] = f"{type(e).__name__}: {e}"
    return skipped


def _modules():
    return [m for n, m in sorted(sys.modules.items()) if (n == "openwaam" or n.startswith("openwaam.")) and isinstance(m, types.ModuleType)]


def _replace_everywhere(old, new, name=None):
    """Point every module-level copy of `old` (same object) at `new`. Returns the modules changed."""
    hit = []
    for m in _modules():
        for k, v in list(vars(m).items()):
            if v is old and (name is None or k == name):
                setattr(m, k, new)
                hit.append(f"{m.__name__}.{k}")
    return hit


def parse_value(text):
    import yaml
    if not isinstance(text, str):
        return text
    try:
        return yaml.safe_load(text)
    except Exception:
        return text


def _coerce(old, new):
    """Keep tuples tuples and floats floats where the old value says so."""
    if isinstance(old, tuple) and isinstance(new, list):
        return tuple(new)
    if isinstance(old, float) and isinstance(new, int) and not isinstance(new, bool):
        return float(new)
    return new


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (types.FunctionType, types.MethodType)):
        return f"<function {v.__qualname__}>"
    s = repr(v)
    return s if len(s) < 120 else s[:117] + "..."


# ======================================================================================================== addresses
_TOK = re.compile(r"\.?([A-Za-z_]\w*)|\[([^\]]+)\]|\(([A-Za-z_]\w*)\)")


@dataclasses.dataclass
class Target:
    """One resolved address: how to read it and how to change it."""
    key: str
    kind: str            # 'param' | 'field' | 'attr' | 'item' | 'frozen'
    owner: object = None # module, class, container or instance
    name: object = None  # attribute name, dict key or parameter name
    func: object = None  # for 'param': the function whose default is meant
    attr: str = None     # for 'param': owner attribute that holds the function
    holder: tuple = None # for 'frozen': (container, key) or (owner, attr) that holds the frozen instance
    force: bool = False

    def get(self):
        if self.kind == "param":
            forced = _forced(self.func)
            return forced[self.name] if self.name in forced else _param_default(_base(self.func), self.name)
        if self.kind == "field":
            forced = _forced(self.owner.__init__)
            if self.name in forced:
                return forced[self.name]
            f = self.owner.__dataclass_fields__[self.name]
            if f.default is not dataclasses.MISSING:
                return f.default
            return f.default_factory() if f.default_factory is not dataclasses.MISSING else dataclasses.MISSING
        if self.kind == "attr":
            v = inspect.getattr_static(self.owner, self.name) if isinstance(self.owner, type) else getattr(self.owner, self.name)
            return v
        if self.kind == "item":
            return self.owner[self.name]
        if self.kind == "frozen":
            return getattr(self.owner, self.name)
        raise ValueError(self.kind)


def _forced(f):
    """Values forced on a wrapped function ({} when none)."""
    f = f.__func__ if isinstance(f, (classmethod, staticmethod)) else f
    while f is not None:
        if getattr(f, "_od_forced", None):
            return f._od_forced
        f = getattr(f, "__wrapped__", None)
    return {}


def _base(f):
    return inspect.unwrap(f.__func__ if isinstance(f, (classmethod, staticmethod)) else f)


def _param_default(f, p):
    sig = inspect.signature(f)
    if p not in sig.parameters:
        raise KeyError(f"{f.__qualname__} has no parameter {p!r}; it has {list(sig.parameters)}")
    d = sig.parameters[p].default
    return d if d is not inspect.Parameter.empty else dataclasses.MISSING


def _key(container, raw):
    raw = raw.strip().strip("'\"")
    if raw in container:
        return raw
    for conv in (int, float):
        try:
            k = conv(raw)
            if k in container:
                return k
        except ValueError:
            pass
    raise KeyError(f"no entry {raw!r}; entries: {sorted(map(str, container))[:40]}")


def resolve(key: str) -> Target:
    """Resolve an address 'module:path' (see the module docstring) to a Target."""
    force = key.endswith("!")
    spec = key[:-1] if force else key
    if ":" not in spec:
        raise KeyError(f"{key!r} is neither a named knob nor an address 'module:path' (see `list`)")
    modname, path = spec.split(":", 1)
    obj = importlib.import_module(modname)
    toks = [m for m in _TOK.finditer(path)]
    if "".join(m.group(0) for m in toks) != path:
        raise KeyError(f"cannot parse address {path!r}")
    parent, pname, pcontainer = None, None, None   # where obj came from
    for i, m in enumerate(toks):
        last = i == len(toks) - 1
        attr, item, param = m.groups()
        if param:                                            # (param) on a callable
            if not last:
                raise KeyError("a (param) must end the address")
            if isinstance(obj, type) and dataclasses.is_dataclass(obj) and param in obj.__dataclass_fields__:
                return Target(key, "field", obj, param, force=force)
            if isinstance(obj, type):
                return Target(key, "param", obj, param, func=obj.__init__, attr="__init__", force=force)
            raw = inspect.getattr_static(parent, pname) if parent is not None else obj
            return Target(key, "param", parent, param, func=raw, attr=pname, force=force)
        if item is not None:
            k = _key(obj, item)
            if last:
                return Target(key, "item", obj, k)
            parent, pname, pcontainer = obj, k, True
            obj = obj[k]
            continue
        # attribute
        if last:
            if isinstance(obj, type) and dataclasses.is_dataclass(obj) and attr in obj.__dataclass_fields__:
                return Target(key, "field", obj, attr, force=force)
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and obj.__dataclass_params__.frozen:
                return Target(key, "frozen", obj, attr, holder=(parent, pname, bool(pcontainer)))
            if not hasattr(obj, attr):
                raise KeyError(f"{type(obj).__name__ if not isinstance(obj, types.ModuleType) else obj.__name__} has no attribute {attr!r}")
            return Target(key, "attr", obj, attr)
        parent, pname, pcontainer = obj, attr, False
        obj = getattr(obj, attr)
    raise KeyError(f"empty address {key!r}")


# ======================================================================================================== setters
def _set_default(f, p, v):
    """Change the default of parameter p of function f in place (reaches every copy of f)."""
    f = _base(f)
    code = f.__code__
    pos = code.co_varnames[:code.co_argcount]
    kwo = code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount]
    if p in pos:
        defs = list(f.__defaults__ or ())
        i = pos.index(p) - (len(pos) - len(defs))
        if i < 0:
            raise KeyError(f"{f.__qualname__}({p}) has no default; force it with '!' instead")
        old = defs[i]
        defs[i] = _coerce(old, v)
        f.__defaults__ = tuple(defs)
        return old
    if p in kwo:
        kd = dict(f.__kwdefaults__ or {})
        if p not in kd:
            raise KeyError(f"{f.__qualname__}({p}) has no default; force it with '!' instead")
        old = kd[p]
        kd[p] = _coerce(old, v)
        f.__kwdefaults__ = kd
        return old
    raise KeyError(f"{f.__qualname__} has no parameter {p!r}")


def _force(owner, attr, p, v):
    """Wrap owner.attr so that parameter p is always v, whatever the caller passes. Reaches module-level copies."""
    raw = inspect.getattr_static(owner, attr) if isinstance(owner, type) else getattr(owner, attr)
    kind = classmethod if isinstance(raw, classmethod) else staticmethod if isinstance(raw, staticmethod) else None
    f = raw.__func__ if kind else raw
    if type(f).__name__ in ("CPUDispatcher", "Dispatcher"):
        raise TypeError(f"{attr} is a compiled Numba kernel; its arguments cannot be forced from here")
    if getattr(f, "_od_forced", None) is not None:                   # already wrapped: add to it
        base = inspect.unwrap(f)
        old = f._od_forced[p] if p in f._od_forced else (
            _param_default(base, p) if p in inspect.signature(base).parameters else dataclasses.MISSING)
        f._od_forced[p] = v
        return old
    base = inspect.unwrap(f)
    sig = inspect.signature(base)
    if p not in sig.parameters and not any(q.kind is q.VAR_KEYWORD for q in sig.parameters.values()):
        raise KeyError(f"{base.__qualname__} has no parameter {p!r}")
    varkw = next((q.name for q in sig.parameters.values() if q.kind is q.VAR_KEYWORD), None)
    forced = {p: v}

    @functools.wraps(f)
    def wrapper(*a, **k):
        ba = sig.bind_partial(*a, **k)
        for name, val in forced.items():
            if name in sig.parameters:
                ba.arguments[name] = val
            else:
                ba.arguments.setdefault(varkw, {})[name] = val
        return f(*ba.args, **ba.kwargs)
    wrapper._od_forced = forced
    new = kind(wrapper) if kind else wrapper
    setattr(owner, attr, new)
    if not isinstance(owner, type):
        _replace_everywhere(f, wrapper, attr)
    old = _param_default(base, p) if p in sig.parameters else dataclasses.MISSING
    return old


def set_target(t: Target, value):
    """Apply a value to a Target. Returns the old value."""
    if t.kind == "param":
        if t.force:
            return _force(t.owner if t.owner is not None else importlib.import_module(t.key.split(":")[0]), t.attr, t.name,
                          _coerce(_safe_get(t), value))
        return _set_default(t.func, t.name, value)
    if t.kind == "field":
        cls, name = t.owner, t.name
        f = cls.__dataclass_fields__[name]
        if t.force:
            return _force(cls, "__init__", name, _coerce(_safe_get(t), value))
        if f.default is dataclasses.MISSING:                       # default_factory: inject when not given
            return _inject(cls, name, value)
        old = f.default
        value = _coerce(old, value)
        _set_default(cls.__init__, name, value)
        f.default = value
        try:
            setattr(cls, name, value)
        except (AttributeError, TypeError):
            pass
        return old
    if t.kind == "attr":
        old = t.get()
        value = _coerce(old, value)
        setattr(t.owner, t.name, value)
        if isinstance(t.owner, types.ModuleType):          # also the copies other modules made with `from x import NAME`
            _replace_copies_by_name(t.owner, t.name, old, value)
        return old
    if t.kind == "item":
        old = t.owner[t.name]
        t.owner[t.name] = _coerce(old, value)
        return old
    if t.kind == "frozen":
        inst = t.owner
        old = getattr(inst, t.name)
        new = dataclasses.replace(inst, **{t.name: _coerce(old, value)})
        holder, hkey, is_item = t.holder
        if is_item:
            holder[hkey] = new
        else:
            setattr(holder, hkey, new)
        _replace_everywhere(inst, new)
        return old
    raise ValueError(t.kind)


def _replace_copies_by_name(src_module, name, old, new):
    """Scalar constants: also change `from src import NAME` copies that still hold the old value."""
    for m in _modules():
        if m is src_module:
            continue
        if name in vars(m) and vars(m)[name] is old:
            setattr(m, name, new)


def _inject(cls, name, value):
    """Default for a field with a default_factory: give the value when the caller does not."""
    init = cls.__init__
    sig = inspect.signature(inspect.unwrap(init))

    @functools.wraps(init)
    def wrapper(self, *a, **k):
        ba = sig.bind_partial(self, *a, **k)
        if name not in ba.arguments:
            k[name] = value() if callable(value) else (type(value)(value) if isinstance(value, (dict, list)) else value)
        return init(self, *a, **k)
    cls.__init__ = wrapper
    return dataclasses.MISSING


def _safe_get(t):
    try:
        return t.get()
    except Exception:
        return None


# ======================================================================================================== hooks
# Values written as literals inside function bodies cannot be reached through an address. Each hook below
# replaces the one function or property that holds the literal with an equivalent that reads STATE, so that
# the default value of each hook reproduces the package exactly. A hook is installed only when its knob is set.
STATE: dict = {}
_INSTALLED: set = set()
_IN_RECORD = contextvars.ContextVar("openwaam_in_build_record", default=False)


def _install_bead():
    from openwaam.robot.bead import BeadModel, interlayer_width_factor
    import numpy as np
    old_fp = inspect.getattr_static(BeadModel, "from_process").__func__
    ar_default = _param_default(_base(old_fp), "aspect_ratio")

    def from_process(cls, process, aspect_ratio=ar_default):
        """Bead from mass conservation plus an assumed width/height ratio (shape factor from override_defaults)."""
        c = STATE.get("bead.shape_factor", 2.0 / 3.0)
        area = process.bead_area
        height = np.sqrt(area / (c * aspect_ratio))
        return cls(width=aspect_ratio * height, height=height)
    BeadModel.from_process = classmethod(from_process)
    BeadModel.area = property(lambda self: STATE.get("bead.shape_factor", 2.0 / 3.0) * self.width * self.height)
    BeadModel.step_over = property(lambda self: STATE.get("bead.step_over_factor", 0.738) * self.width,
                                   doc="Centre distance between adjacent beads: factor (default 0.738, Ding 2015) x width.")

    def layer_height_wall(self, wall_width=None, interlayer_temperature=None, reference_temperature=None, T_solidus=None):
        w = wall_width or self.width
        if interlayer_temperature is not None:
            if reference_temperature is None or T_solidus is None:
                raise ValueError("an interlayer temperature needs reference_temperature (where the width holds) and T_solidus")
            w = w * interlayer_width_factor(interlayer_temperature, reference_temperature, T_solidus)
        return self.area / (STATE.get("bead.wall_layer_factor", 0.9) * w)
    BeadModel.layer_height_wall = layer_height_wall


def _install_plan():
    import numpy as np
    import openwaam.workflow as wf
    from openwaam.robot import BeadModel, Toolpath
    old = wf.plan_build
    ds_default = _param_default(_base(old), "ds")

    def plan_build(part, process, arm="abb_irb2600", part_frame=None, feature_power=None, ds=ds_default):
        """workflow.plan_build with the bead, track spacing, layer height and part placement of override_defaults."""
        bw, bh = STATE.get("plan.bead_width_mm"), STATE.get("plan.bead_height_mm")
        if (bw is None) != (bh is None):
            raise ValueError("plan.bead_width_mm and plan.bead_height_mm must be given together")
        bead = BeadModel(width=1e-3 * bw, height=1e-3 * bh) if bw is not None else BeadModel.from_process(process)
        so = 1e-3 * STATE["plan.step_over_mm"] if STATE.get("plan.step_over_mm") is not None else bead.step_over
        if STATE.get("plan.layer_height_mm") is not None:
            lh = 1e-3 * STATE["plan.layer_height_mm"]
        elif STATE.get("plan.layer_from", "area") == "bead_height":
            lh = bead.height
        else:                       # mass conservation: the area the wire supplies, spread over the track spacing
            lh = process.bead_area / so    # = bead.layer_height_multibead without overrides
        if hasattr(part, "fit_to_bead"):
            part = part.fit_to_bead(lh, so)
        fp = dict(feature_power or {})
        power = (lambda k, loop: fp.get(part.feature(k, loop), 1.0)) if fp else None
        tp = Toolpath.from_contours(part.layers(lh, so), lh, process.travel_speed, bead, bead_width=so, power=power)
        traj = wf.plan_tcp_trajectory(tp, ds=ds)
        if part_frame is None:
            x, y, z = STATE.get("plan.part_position_m", (1.05, 0.0, 0.40))
            frame = wf.translate(float(x), float(y), float(z))
        else:
            frame = np.asarray(part_frame, dtype=float)
        if arm is not None:
            traj = wf.plan_robot_motion(traj, wf.get_arm(arm), part_frame=frame)
        return wf.BuildPlan(part, process, bead, lh, so, tp, traj, fp, frame)
    plan_build.__wrapped_original__ = old
    _replace_everywhere(old, plan_build)


def _install_server_voxels():
    import numpy as np
    import openwaam.server.jobs as jobs

    def _thermal_voxel(part):
        if STATE.get("server.thermal_voxel_mm") is not None:
            return 1e-3 * float(STATE["server.thermal_voxel_mm"])
        lo, hi = STATE.get("server.thermal_voxel_range_mm", (3.0, 8.0))
        n = STATE.get("server.thermal_target_voxels", 40_000.0)
        return float(np.clip((part.volume()["total"] / n) ** (1 / 3), 1e-3 * lo, 1e-3 * hi))

    def _part_voxel(ext):
        if STATE.get("server.part_voxel_mm") is not None:
            return 1e-3 * float(STATE["server.part_voxel_mm"])
        lo, hi = STATE.get("server.part_voxel_range_mm", (1.0, 3.0))
        return float(np.clip(ext / STATE.get("server.part_voxel_divisor", 140.0), 1e-3 * lo, 1e-3 * hi))
    jobs._thermal_voxel, jobs._part_voxel = _thermal_voxel, _part_voxel


def _install_thermal():
    from openwaam.partscale.thermal import ThermalModel
    init = ThermalModel.__init__

    @functools.wraps(init)
    def __init__(self, material, process, trajectory, bead_width, layer_height, cfg=None):
        init(self, material, process, trajectory, bead_width, layer_height, cfg)
        c, dx, dz = self.cfg, float(self.d[0]), float(self.d[2])
        m = c.min_source_cells or 0.0
        a = c.goldak_a or max(STATE.get("thermal.goldak_a_factor", 0.6) * bead_width, m * dx)
        self.goldak = dict(a=a, b=c.goldak_b or max(STATE.get("thermal.goldak_b_factor", 1.5) * layer_height, 2 * dz, m * dz),
                           cf=c.goldak_cf or max(STATE.get("thermal.goldak_front_factor", 1.0) * a, m * dx),
                           cr=c.goldak_cr or STATE.get("thermal.goldak_rear_factor", 2.5) * a, ff=c.goldak_ff)
        self._hp[1] = STATE.get("thermal.T_arm_factor", 0.75) * self.mat.T_solidus
    ThermalModel.__init__ = __init__


def _install_record():
    import openwaam.certify as certify
    from openwaam.process import Process
    old_br, old_eq = certify.build_record, Process.equilibrium_current

    @functools.wraps(old_br)
    def build_record(*a, **k):
        tok = _IN_RECORD.set(True)
        try:
            return old_br(*a, **k)
        finally:
            _IN_RECORD.reset(tok)

    @functools.wraps(old_eq)
    def equilibrium_current(self, extension, wire_feed_speed=None):
        if _IN_RECORD.get() and abs(extension - 0.012) < 1e-12 and STATE.get("record.electrode_extension_mm") is not None:
            extension = 1e-3 * float(STATE["record.electrode_extension_mm"])
        return old_eq(self, extension, wire_feed_speed)
    _replace_everywhere(old_br, build_record)
    Process.equilibrium_current = equilibrium_current


def _install_criteria():
    import dataclasses as dc
    import openwaam.defects as defects
    old = defects.criteria_for

    @functools.wraps(old)
    def criteria_for(material_name):
        c = old(material_name)
        upd = dict(STATE.get("defects.criteria_all", {}) or {})
        n = material_name.lower()
        for pat, fields in (STATE.get("defects.criteria_by_material", {}) or {}).items():
            if pat.lower() in n:
                upd.update(fields)
        upd = {k: (tuple(v) if isinstance(v, list) else v) for k, v in upd.items()}
        return dc.replace(c, **upd) if upd else c
    _replace_everywhere(old, criteria_for)


def _install_materials():
    import openwaam.materials as mats
    for key, spec in (STATE.get("materials.add", {}) or {}).items():
        spec = dict(spec)
        base = spec.pop("base", None)
        if base:
            mats.MATERIALS[key] = mats.MATERIALS[base].with_(**spec)
        else:
            mats.MATERIALS[key] = mats.Material(**spec)


HOOKS = {"bead": _install_bead, "plan": _install_plan, "server_voxels": _install_server_voxels, "thermal": _install_thermal,
         "record": _install_record, "criteria": _install_criteria, "materials": _install_materials}


def _hook(name):
    def setter(key, value):
        old = STATE.get(key, KNOBS[key]["default"])
        STATE[key] = value
        if name == "materials":
            _install_materials()
        elif name not in _INSTALLED:
            HOOKS[name]()
            _INSTALLED.add(name)
        return old
    return setter


# ======================================================================================================== named knobs
def _K(addr=None, hook=None, default=None, unit="", doc="", group=""):
    return dict(addr=addr, hook=hook, default=default, unit=unit, doc=doc, group=group)


KNOBS: dict = {
    "process.transfer_mode": _K("openwaam.process:Process.transfer_mode", group="process", doc="Transfer mode (Process, SI)."),
    "process.arc_power_W": _K("openwaam.process:Process.arc_power_W", group="process", doc="Arc power w (Process, SI)."),
    "thermal.evaporation": _K("openwaam.partscale.thermal:ThermalConfig.evaporation", group="thermal", doc="Evaporation (ThermalConfig, SI)."),
    "thermal.evap_onset": _K("openwaam.partscale.thermal:ThermalConfig.evap_onset", group="thermal", doc="Evap onset (ThermalConfig, SI)."),
    "thermal.evap_recoil_beta": _K("openwaam.partscale.thermal:ThermalConfig.evap_recoil_beta", group="thermal", doc="Evap recoil beta (ThermalConfig, SI)."),
    "thermal.occupancy": _K("openwaam.partscale.thermal:ThermalConfig.occupancy", group="thermal", doc="Occupancy (ThermalConfig, SI)."),
    "thermal.auto_z_refine": _K("openwaam.partscale.thermal:ThermalConfig.auto_z_refine", group="thermal", doc="Auto z refine (ThermalConfig, SI)."),
    "thermal.deposit_superheat": _K("openwaam.partscale.thermal:ThermalConfig.deposit_superheat", group="thermal", doc="Deposit superheat (ThermalConfig, SI)."),
    "thermal.model_min_source_cells": _K("openwaam.partscale.thermal:ThermalConfig.min_source_cells", group="thermal", doc="Min source cells (ThermalConfig, SI)."),
    "defects.occupancy_min": _K("openwaam.defects:DefectCriteria.occupancy_min", group="defects", doc="Occupancy min (DefectCriteria, SI)."),
    "defects.cap_duration": _K("openwaam.defects:DefectMapCriteria.cap_duration", group="defects", doc="Cap duration (DefectMapCriteria, SI)."),
    "defects.evaporation_fraction": _K("openwaam.defects:DefectMapCriteria.evaporation_fraction", group="defects", doc="Evaporation fraction (DefectMapCriteria, SI)."),
    "meltpool.arc_shear": _K("openwaam.meltpool.solver:MeltPoolConfig.arc_shear", group="meltpool", doc="Arc shear (MeltPoolConfig, SI)."),
    "meltpool.tau_max": _K("openwaam.meltpool.solver:MeltPoolConfig.tau_max", group="meltpool", doc="Tau max (MeltPoolConfig, SI)."),
    "meltpool.sigma_tau": _K("openwaam.meltpool.solver:MeltPoolConfig.sigma_tau", group="meltpool", doc="Sigma tau (MeltPoolConfig, SI)."),
    "meltpool.droplet_speed": _K("openwaam.meltpool.solver:MeltPoolConfig.droplet_speed", group="meltpool", doc="Droplet speed (MeltPoolConfig, SI)."),
    "meltpool.droplet_impact": _K("openwaam.meltpool.solver:MeltPoolConfig.droplet_impact", group="meltpool", doc="Droplet impact (MeltPoolConfig, SI)."),
    "meltpool.contact_angle": _K("openwaam.meltpool.solver:MeltPoolConfig.contact_angle", group="meltpool", doc="Contact angle (MeltPoolConfig, SI)."),
    # ---------------------------------------------------------------------------- bead and plan (literals: hooks)
    "bead.aspect_ratio": _K("openwaam.robot.bead:BeadModel.from_process(aspect_ratio)", unit="-", group="bead and plan",
        doc="Bead width/height assumed by the planner (area from mass conservation). 3.5 suits flat GMAW beads; CMT and low-voltage beads are taller (Karade 2025: 2.4/1.9 = 1.26). Case files set it with bead.aspect_ratio."),
    "bead.shape_factor": _K(hook="bead", default=2 / 3, unit="-", group="bead and plan",
        doc="Bead area = factor x width x height (2/3: parabolic section). Also sets the height that from_process derives."),
    "bead.step_over_factor": _K(hook="bead", default=0.738, unit="x width", group="bead and plan",
        doc="Track spacing as a fraction of bead width (Ding et al. 2015 tangent-overlap model). Ignored when plan.step_over_mm is set."),
    "bead.wall_layer_factor": _K(hook="bead", default=0.9, unit="-", group="bead and plan",
        doc="Single-bead wall layer height = area / (factor x width). Used by case files (pipeline), not by run_part/server."),
    "plan.bead_width_mm": _K(hook="plan", default=None, unit="mm", group="bead and plan",
        doc="Fixed planned bead width (with plan.bead_height_mm); replaces the aspect-ratio bead. Path of run_part, the server and certify."),
    "plan.bead_height_mm": _K(hook="plan", default=None, unit="mm", group="bead and plan", doc="Fixed planned bead height, with plan.bead_width_mm."),
    "plan.step_over_mm": _K(hook="plan", default=None, unit="mm", group="bead and plan",
        doc="Absolute track spacing (centre to centre). Then the layer height is deposited area / spacing unless plan.layer_height_mm is set."),
    "plan.layer_height_mm": _K(hook="plan", default=None, unit="mm", group="bead and plan",
        doc="Absolute layer height (slicing step). Note: deposited volume per layer is then not checked against the wire supply."),
    "plan.layer_from": _K(hook="plan", default="area", unit="'area'|'bead_height'", group="bead and plan",
        doc="When no layer height is given: 'area' = area / spacing (default, mass conservation); 'bead_height' = planned bead height."),
    "plan.part_position_m": _K(hook="plan", default=(1.05, 0.0, 0.40), unit="m", group="bead and plan",
        doc="Part origin in the robot base frame on the run_part/server path (cosim uses 1.0,0,0.35; case files 1.0,0,0.3)."),
    "plan.path_step_m": _K("openwaam.workflow:plan_build(ds)", unit="m", group="bead and plan", doc="Spacing of TCP samples along the path."),
    "plan.slice_ds_m": _K("openwaam.solids:VoxelSolid.layers(ds)", unit="m", group="bead and plan", doc="Point spacing of the contours sliced from a voxel solid (STL, photo)."),
    "plan.slice_pixel_m": _K("openwaam.solids:VoxelSolid.layers(pixel)", unit="m", group="bead and plan", doc="Raster resolution used to offset contours of a voxel solid."),
    "plan.max_overhang_deg": _K("openwaam.solids:VoxelSolid.best_orientation(max_overhang_deg)", unit="deg", group="bead and plan",
        doc="Overhang limit when choosing the build direction (the one-layer support test is fixed near 45 deg)."),
    "path.accel_m_s2": _K("openwaam.robot.trajectory:plan_tcp_trajectory(accel)", unit="m/s2", group="bead and plan", doc="TCP acceleration of the timed path (affects robot time, not arc time)."),
    "path.corner_tol_deg": _K("openwaam.robot.trajectory:plan_tcp_trajectory(corner_tol_deg)", unit="deg", group="bead and plan", doc="Direction change below which a corner is not slowed."),
    "path.rapid_speed_m_s": _K("openwaam.robot.toolpath:Toolpath.rapid_speed", unit="m/s", group="bead and plan", doc="Travel (arc off) speed."),
    "path.clearance_m": _K("openwaam.robot.toolpath:Toolpath.clearance", unit="m", group="bead and plan", doc="Lift above the part for travel moves."),
    "path.interpass_dwell_s": _K("openwaam.robot.toolpath:Toolpath.from_contours(interpass_dwell)", unit="s", group="bead and plan", doc="Fixed dwell between layers written into the path (in addition to any interpass-temperature wait)."),
    # ---------------------------------------------------------------------------- process
    "process.arc_efficiency": _K("openwaam.process:Process.efficiency", unit="-", group="process", doc="Arc thermal efficiency (net/gross power). GMAW 0.75-0.85, CMT ~0.85."),
    "process.deposition_efficiency": _K("openwaam.process:Process.deposition_efficiency", unit="-", group="process", doc="Fraction of fed wire that ends up in the bead (sets the bead area)."),
    "process.melting_a": _K("openwaam.process:MELTING_REFERENCE[a]", unit="m/(s A)", group="process", doc="Wire melting constant a of WFS = aI + bLI^2 (1.2 mm steel reference; scaled with 1/d^2)."),
    "process.melting_b": _K("openwaam.process:MELTING_REFERENCE[b]", unit="1/(s A^2)", group="process", doc="Wire melting constant b (resistive heating; scaled with 1/d^4)."),
    "record.electrode_extension_mm": _K(hook="record", default=12.0, unit="mm", group="process",
        doc="Electrode extension (CTWD minus arc length) used for the current/feed consistency check of the build record."),
    # ---------------------------------------------------------------------------- materials
    "materials.add": _K(hook="materials", default={}, unit="dict", group="materials",
        doc="New alloys: {KEY: {base: ER70S-6, rho: 7850, ...}} copies a built-in alloy with changes; without base all Material fields are needed. Usable by name in the server and the API."),
    # (any property: openwaam.materials:MATERIALS[ER70S-6].rho; see `audit`)
    # ---------------------------------------------------------------------------- part-scale thermal
    "thermal.voxel_m": _K("openwaam.workflow:thermal_history(voxel)!", unit="m", group="part-scale thermal",
        doc="In-plane thermal voxel, forced on every route that calls workflow.thermal_history, the server included (server.thermal_voxel_mm only replaces the server's own sizing)."),
    "thermal.voxel_z_m": _K("openwaam.partscale.thermal:ThermalConfig.voxel_z", unit="m", group="part-scale thermal", doc="Vertical voxel; default layer height / round(layer height / voxel)."),
    "thermal.substrate_thickness_m": _K("openwaam.workflow:thermal_history(substrate_thickness)", unit="m", group="part-scale thermal", doc="Plate thickness on the run_part/server/certify route (ThermalConfig's own default, 10 mm, applies to case files)."),
    "thermal.substrate_margin_m": _K("openwaam.workflow:thermal_history(substrate_margin)", unit="m", group="part-scale thermal", doc="Plate extends this far beyond the deposit (plus half a bead)."),
    "thermal.substrate_size_m": _K("openwaam.partscale.thermal:ThermalConfig.substrate_size", unit="[lx, ly] m", group="part-scale thermal", doc="Plate size, centred on the deposit; overrides the margin. Rectangles only."),
    "thermal.preheat_K": _K("openwaam.partscale.thermal:ThermalConfig.T_substrate", unit="K", group="part-scale thermal", doc="Initial plate temperature."),
    "thermal.ambient_K": _K("openwaam.partscale.thermal:ThermalConfig.T_ambient", unit="K", group="part-scale thermal", doc="Ambient temperature."),
    "thermal.h_conv": _K("openwaam.partscale.thermal:ThermalConfig.h_conv", unit="W/m2K", group="part-scale thermal", doc="Convection on every free face (top, sides)."),
    "thermal.h_base": _K("openwaam.partscale.thermal:ThermalConfig.h_base", unit="W/m2K", group="part-scale thermal", doc="Heat loss under the plate (200 plate on table; see partscale.FIXTURE_H_BASE)."),
    "thermal.pool_conductivity_factor": _K("openwaam.workflow:thermal_history(pool_conductivity_factor)", unit="-", group="part-scale thermal", doc="Multiplier on liquid conductivity standing in for pool convection (run_part route default 3)."),
    "thermal.final_cooling_s": _K("openwaam.workflow:thermal_history(final_cooling)", unit="s", group="part-scale thermal", doc="Simulated cooling after the last bead."),
    "thermal.monitor_dt_s": _K("openwaam.partscale.thermal:ThermalConfig(monitor_dt)!", unit="s", group="part-scale thermal", doc="Probe/pool sampling interval (run_part hard-codes 2.0)."),
    "thermal.deposit_superheat_K": _K("openwaam.workflow:thermal_history(deposit_superheat)", unit="K", group="part-scale thermal", doc="New metal is born at liquidus + this on the run_part/server/certify route; null (default) = workflow.deposit_superheat_for: 500 K unless the deposit would carry over 65 % of the arc power. Direct ThermalModel users: ThermalConfig.deposit_superheat (100)."),
    "thermal.dt_safety": _K("openwaam.partscale.thermal:ThermalConfig.dt_safety", unit="-", group="part-scale thermal", doc="Fraction of the explicit stability limit used as time step."),
    "thermal.interpass_max_wait_s": _K("openwaam.partscale.thermal:ThermalConfig.interpass_max_wait", unit="s", group="part-scale thermal", doc="Give up waiting for the interpass temperature after this."),
    "thermal.goldak_a_m": _K("openwaam.partscale.thermal:ThermalConfig.goldak_a", unit="m", group="part-scale thermal", doc="Goldak half width (absolute); default goldak_a_factor x bead width."),
    "thermal.goldak_b_m": _K("openwaam.partscale.thermal:ThermalConfig.goldak_b", unit="m", group="part-scale thermal", doc="Goldak depth (absolute)."),
    "thermal.goldak_cf_m": _K("openwaam.partscale.thermal:ThermalConfig.goldak_cf", unit="m", group="part-scale thermal", doc="Goldak front length (absolute)."),
    "thermal.goldak_cr_m": _K("openwaam.partscale.thermal:ThermalConfig.goldak_cr", unit="m", group="part-scale thermal", doc="Goldak rear length (absolute)."),
    "thermal.goldak_ff": _K("openwaam.partscale.thermal:ThermalConfig.goldak_ff", unit="-", group="part-scale thermal", doc="Goldak front fraction (rear = 2 - ff)."),
    "thermal.goldak_a_factor": _K(hook="thermal", default=0.6, unit="x bead width", group="part-scale thermal", doc="Goldak half width relative to the bead when goldak_a is not set."),
    "thermal.goldak_b_factor": _K(hook="thermal", default=1.5, unit="x layer height", group="part-scale thermal", doc="Goldak depth relative to the layer height (at least 2 vertical voxels)."),
    "thermal.goldak_front_factor": _K(hook="thermal", default=1.0, unit="x a", group="part-scale thermal", doc="Goldak front length relative to a."),
    "thermal.goldak_rear_factor": _K(hook="thermal", default=2.5, unit="x a", group="part-scale thermal", doc="Goldak rear length relative to a."),
    "thermal.source_depth_m": _K("openwaam.partscale.thermal:ThermalConfig.source_depth", unit="m", group="part-scale thermal", doc="Goldak centre this far below the torch tip (default 0: on top of the bead being laid). On the run_part/server route set thermal.source_depth_layers to null for this to apply."),
    "thermal.source_depth_layers": _K("openwaam.workflow:thermal_history(source_depth_layers)", unit="x layer height", group="part-scale thermal", doc="Source depth in layer heights on the run_part/server/certify route (1: on the surface the arc acts on). null: ThermalConfig.source_depth."),
    "thermal.min_source_cells": _K("openwaam.workflow:thermal_history(min_source_cells)", unit="voxels", group="part-scale thermal", doc="Derived Goldak lengths are at least this many voxels on the run_part/server/certify route (1.75; null: off, as ThermalConfig)."),
    "thermal.T_arm_factor": _K(hook="thermal", default=0.75, unit="x T_solidus", group="part-scale thermal", doc="Temperature below which reheat-peak tracking starts (lack-of-fusion indicator)."),
    # ---------------------------------------------------------------------------- defects and acceptance
    "defects.criteria_all": _K(hook="criteria", default={}, unit="dict", group="defects and acceptance",
        doc="DefectCriteria fields for every alloy, applied after criteria_for: {fusion_deficit: [0, 0.15], vaporisation: [0.85, 1.0], T_critical: 1373, ...}."),
    "defects.criteria_by_material": _K(hook="criteria", default={}, unit="dict", group="defects and acceptance",
        doc="Per alloy, matched as a substring of the material name: {'70s': {T_critical: 1373, time_critical: [20, 90]}}."),
    "defects.map_lack_of_fusion_risk": _K("openwaam.defects:DefectMapCriteria.lack_of_fusion_risk", unit="0-1", group="defects and acceptance", doc="Risk at which a voxel is marked as possible lack of fusion."),
    "defects.map_porosity_risk": _K("openwaam.defects:DefectMapCriteria.porosity_risk", unit="0-1", group="defects and acceptance", doc="Risk at which a voxel is marked as possible porosity."),
    "defects.map_plate_fusion_deficit": _K("openwaam.defects:DefectMapCriteria.plate_fusion_deficit", unit="(ok, bad)", group="defects and acceptance", doc="(T_solidus - plate surface peak)/T_solidus under the first layer."),
    "defects.map_gas_entrapment": _K("openwaam.defects:DefectMapCriteria.gas_entrapment", unit="K/s (none, full)", group="defects and acceptance", doc="Fast-freezing porosity indicator; off (null) by default."),
    "defects.plate_fusion_at": _K("openwaam.defects:DefectMapCriteria.plate_fusion_at", unit="interface|centre", group="defects and acceptance", doc="Where fusion to the plate is judged: 'interface' (0.15 default) on the face shared with the first-layer metal, as for beads; 'centre' (before 0.15) at the centre of the plate's top voxel."),
    "defects.map_min_region_voxels": _K("openwaam.defects:DefectMapCriteria.min_region_voxels", unit="voxels", group="defects and acceptance", doc="Smaller connected regions are dropped."),
    "accept.max_lack_of_fusion_fraction": _K("openwaam.certify:AcceptanceCriteria(max_lack_of_fusion_fraction)!", unit="-", group="defects and acceptance", doc="Acceptance limit (null = record, do not judge)."),
    "accept.max_porosity_fraction": _K("openwaam.certify:AcceptanceCriteria(max_porosity_fraction)!", unit="-", group="defects and acceptance", doc="Acceptance limit."),
    "accept.max_distortion_mm": _K("openwaam.certify:AcceptanceCriteria(max_distortion_mm)!", unit="mm", group="defects and acceptance", doc="Acceptance limit."),
    "accept.max_build_time_s": _K("openwaam.certify:AcceptanceCriteria(max_build_time_s)!", unit="s", group="defects and acceptance", doc="Acceptance limit."),
    "accept.max_arc_mismatch": _K("openwaam.certify:AcceptanceCriteria(max_arc_mismatch)!", unit="-", group="defects and acceptance", doc="Current/feed consistency limit (0.15)."),
    "accept.max_interpass_temperature_C": _K("openwaam.certify:AcceptanceCriteria(max_interpass_temperature_C)!", unit="C", group="defects and acceptance", doc="Interpass limit of the record (default: the simulated one)."),
    "accept.max_bead_width_error": _K("openwaam.certify:AcceptanceCriteria(max_bead_width_error)!", unit="-", group="defects and acceptance", doc="Melt-pool vs planned bead width."),
    "accept.min_boiling_margin_C": _K("openwaam.certify:AcceptanceCriteria(min_boiling_margin_C)!", unit="C", group="defects and acceptance", doc="Melt-pool peak below boiling by at least this."),
    # ---------------------------------------------------------------------------- distortion
    "distortion.setting": _K("openwaam.partscale:estimate_distortion(setting)!", unit="wall|block|isotropic", group="distortion",
        doc="Inherent-strain setting, forced on every route (the server passes 'isotropic', certify its --distortion flag)."),
    "distortion.coarsen": _K("openwaam.partscale:estimate_distortion(coarsen)!", unit="[cx, cy, cz] voxels", group="distortion", doc="Thermal voxels per mechanics element."),
    "distortion.clamp": _K("openwaam.partscale:estimate_distortion(clamp)!", unit="bottom|corners|none", group="distortion", doc="Clamping before release."),
    "distortion.release": _K("openwaam.partscale:estimate_distortion(release)!", unit="bool", group="distortion", doc="Release the clamps at the end."),
    # ---------------------------------------------------------------------------- melt pool (single bead)
    "meltpool.h_m": _K("openwaam.meltpool.solver:MeltPoolConfig.h", unit="m", group="melt pool", doc="Cell size of MeltPoolConfig (the server's own melt pool: server.pool_h_m)."),
    "meltpool.sigma_q_m": _K("openwaam.meltpool.solver:MeltPoolConfig.sigma_q", unit="m", group="melt pool", doc="Gaussian radius of the arc heat flux."),
    "meltpool.sigma_p_m": _K("openwaam.meltpool.solver:MeltPoolConfig.sigma_p", unit="m", group="melt pool", doc="Gaussian radius of the arc pressure."),
    "meltpool.sigma_j_m": _K("openwaam.meltpool.solver:MeltPoolConfig.sigma_j", unit="m", group="melt pool", doc="Current-density radius (Lorentz force; also the pressure peak)."),
    "meltpool.wetting": _K("openwaam.meltpool.solver:MeltPoolConfig.wetting", unit="neutral|...", group="melt pool", doc="Contact-line model (sets bead width/height)."),
    "meltpool.contact_angle_deg": _K("openwaam.meltpool.solver:MeltPoolConfig.contact_angle", unit="deg", group="melt pool", doc="Contact angle on solid metal."),
    "meltpool.transfer": _K("openwaam.meltpool.solver:MeltPoolConfig.transfer", unit="surface|droplets", group="melt pool", doc="Wire metal as surface deposition or resolved droplets."),
    "meltpool.droplet_superheat_K": _K("openwaam.meltpool.solver:MeltPoolConfig.droplet_superheat", unit="K", group="melt pool", doc="Arriving metal at liquidus + this."),
    "meltpool.arc_length_m": _K("openwaam.meltpool.solver:MeltPoolConfig.arc_length", unit="m", group="melt pool", doc="Arc length."),
    "meltpool.darcy_constant": _K("openwaam.meltpool.solver:MeltPoolConfig.darcy_constant", unit="-", group="melt pool", doc="Mushy-zone drag constant."),
    "meltpool.coherency_fraction": _K("openwaam.meltpool.solver:MeltPoolConfig.coherency_fraction", unit="-", group="melt pool", doc="Solid fraction that blocks a face (open top face is fixed at 0.95 in the kernel)."),
    "meltpool.far_field_length_m": _K("openwaam.meltpool.solver:MeltPoolConfig.far_field_length", unit="m", group="melt pool", doc="Heat sink through cut walls (0 = off)."),
    "meltpool.cfl": _K("openwaam.meltpool.solver:MeltPoolConfig.cfl", unit="-", group="melt pool", doc="Advective CFL number."),
    # ---------------------------------------------------------------------------- web server and server jobs
    "server.thermal_voxel_mm": _K(hook="server_voxels", default=None, unit="mm", group="server",
        doc="Fixed thermal voxel of a server job (default: (volume/40000)^(1/3), clipped to 3-8 mm)."),
    "server.thermal_target_voxels": _K(hook="server_voxels", default=40_000.0, unit="voxels", group="server", doc="Part voxels the server aims at when sizing the thermal grid."),
    "server.thermal_voxel_range_mm": _K(hook="server_voxels", default=(3.0, 8.0), unit="[lo, hi] mm", group="server", doc="Clip of the automatic thermal voxel."),
    "server.part_voxel_mm": _K(hook="server_voxels", default=None, unit="mm", group="server", doc="Fixed voxel used to read the part (default: size/140 clipped to 1-3 mm)."),
    "server.part_voxel_divisor": _K(hook="server_voxels", default=140.0, unit="-", group="server", doc="Part voxel = largest dimension / this."),
    "server.part_voxel_range_mm": _K(hook="server_voxels", default=(1.0, 3.0), unit="[lo, hi] mm", group="server", doc="Clip of the automatic part voxel."),
    "server.pool_h_m": _K("openwaam.server.jobs:_melt_pool(h)!", unit="m", group="server", doc="Melt-pool cell size of a full-record job (0.5 mm)."),
    "server.pool_time_s": _K("openwaam.server.jobs:_melt_pool(t_end)!", unit="s", group="server", doc="Melt-pool simulated time of a full-record job (3 s)."),
    "server.pool_frames": _K("openwaam.server.jobs:_melt_pool(frames)!", unit="-", group="server", doc="Melt-pool frames kept for the page."),
    "server.max_size_m": _K("openwaam.server.jobs:MAX_SIZE_M", unit="m", group="server", doc="Largest part dimension accepted by load_part (0.5). The page's own check uses server.limits; set both."),
    "server.max_size_limit_m": _K("openwaam.server.app:Limits.max_size_m", unit="m", group="server", doc="Largest part dimension of the server limits."),
    "server.job_timeout_s": _K("openwaam.server.app:Limits.job_timeout_s", unit="s", group="server", doc="A job running longer is stopped (1800)."),
    "server.max_weld_m": _K("openwaam.server.app:Limits.max_weld_m", unit="m", group="server", doc="Longest bead one job may plan (600)."),
    "server.max_upload_mb": _K("openwaam.server.app:Limits.max_upload_mb", unit="MB", group="server", doc="Largest upload."),
    "server.jobs_per_hour": _K("openwaam.server.app:Limits.jobs_per_hour", unit="-", group="server", doc="Per client address."),
    "server.keep_hours": _K("openwaam.server.app:Limits.keep_hours", unit="h", group="server", doc="Results are deleted after this."),
    "server.max_queue": _K("openwaam.server.app:Limits.max_queue", unit="-", group="server", doc="Waiting jobs."),
    # ---------------------------------------------------------------------------- robot
    "robot.ik_max_iter": _K("openwaam.robot.kinematics:SerialArm.ik(max_iter)!", unit="-", group="robot", doc="IK iterations per path point (plan_robot_motion passes 60)."),
    "robot.ik_restarts": _K("openwaam.robot.kinematics:SerialArm.ik_restarts(n_restarts)!", unit="-", group="robot", doc="IK random restarts on failure (plan_robot_motion passes 5)."),
    "robot.ik_tol_m": _K("openwaam.robot.kinematics:SerialArm.ik(tol)", unit="m", group="robot", doc="IK position tolerance."),
    "robot.retime": _K("openwaam.robot.trajectory:plan_robot_motion(retime)", unit="bool", group="robot", doc="Slow the path where a joint would exceed its speed limit."),
    "robot.torch_axis": _K("openwaam.robot.trajectory:plan_robot_motion(torch_axis)", unit="[x, y, z]", group="robot", doc="Torch direction in the part frame (straight down)."),
    "robot.torch_length_m": _K("openwaam.robot.kinematics:torch_tool(length)", unit="m", group="robot", doc="Torch of DH arms (UR10e, generic); the ABB torch is in its URDF."),
    "robot.torch_angle_rad": _K("openwaam.robot.kinematics:torch_tool(angle)", unit="rad", group="robot", doc="Torch angle of DH arms."),
    # ---------------------------------------------------------------------------- cost
    "cost.wire_price": _K("openwaam.cost:WIRE_PRICE", unit="{alloy: per kg}", group="cost", doc="Wire prices by alloy key (or set one: openwaam.cost:WIRE_PRICE[ER70S-6])."),
    "cost.machine_rate": _K("openwaam.cost:CostRates.machine_rate", unit="per h", group="cost", doc="Machine hourly rate."),
    "cost.labour_rate": _K("openwaam.cost:CostRates.labour_rate", unit="per h", group="cost", doc="Operator hourly rate."),
    "cost.gas_price": _K("openwaam.cost:CostRates.gas_price", unit="per litre", group="cost", doc="Shielding gas price."),
    "cost.gas_flow": _K("openwaam.cost:CostRates.gas_flow", unit="l/min", group="cost", doc="Shielding gas flow."),
    "cost.electricity_price": _K("openwaam.cost:CostRates.electricity_price", unit="per kWh", group="cost", doc="Electricity price."),
    "cost.setup_time": _K("openwaam.cost:CostRates.setup_time", unit="h", group="cost", doc="Setup time per build."),
    "cost.currency": _K("openwaam.cost:CostRates.currency", unit="text", group="cost", doc="Currency label."),
}


def _check_knob_addresses():
    """Names of knobs whose address does not resolve in this version of the package."""
    bad = []
    for k, d in KNOBS.items():
        if d["addr"]:
            try:
                resolve(d["addr"]).get()
            except Exception as e:
                bad.append((k, f"{type(e).__name__}: {e}"))
    return bad


# ======================================================================================================== apply
APPLIED: list = []


def get(key):
    """Current value of a named knob or an address."""
    if key in KNOBS:
        d = KNOBS[key]
        if d["hook"]:
            return STATE.get(key, d["default"])
        key = d["addr"]
    return resolve(key).get()


def set_one(key, value):
    """Set one knob or address. Returns (key, address, old, new)."""
    value = parse_value(value)
    if key.endswith("!") and key[:-1] in KNOBS:
        addr = KNOBS[key[:-1]]["addr"]
        if not addr:
            raise ValueError("Only a parameter override can be forced")
        return set_one(addr.rstrip("!") + "!", value)
    if key in KNOBS:
        d = KNOBS[key]
        if d["hook"]:
            old = _hook(d["hook"])(key, value)
            rec = (key, f"hook:{d['hook']}", old, value)
            APPLIED.append(rec)
            return rec
        addr = d["addr"]
    else:
        addr = key
    t = resolve(addr)
    old = set_target(t, value)
    rec = (key, addr, None if old is dataclasses.MISSING else old, value)
    APPLIED.append(rec)
    return rec


def apply(overrides: dict | None = None, verbose: bool = False):
    """Apply {key: value}. Keys are named knobs or addresses. Returns the list of (key, address, old, new)."""
    import_all()
    out = []
    for k, v in (overrides or {}).items():
        try:
            out.append(set_one(k, v))
        except Exception as e:
            raise type(e)(f"override {k!r}: {e}") from e
    if verbose:
        print_changes(out)
    return out


def load_profile(path) -> dict:
    """A profile is YAML: {description: ..., overrides: {key: value}, job: {...}}. Returns the dict."""
    import yaml
    with open(path) as f:
        prof = yaml.safe_load(f) or {}
    if not isinstance(prof, dict) or "overrides" not in prof and "job" not in prof:
        raise ValueError(f"{path}: a profile needs 'overrides' and/or 'job'")
    return prof


def apply_from_env():
    """Used by tools/override_hook/sitecustomize.py inside server job processes."""
    ov = {}
    if os.environ.get(ENV_PROFILE):
        ov.update(load_profile(os.environ[ENV_PROFILE]).get("overrides") or {})
    if os.environ.get(ENV_SET):
        ov.update(json.loads(os.environ[ENV_SET]))
    return apply(ov)


def print_changes(rows, file=sys.stdout):
    if not rows:
        print("no overrides", file=file)
        return
    w = max(len(r[0]) for r in rows)
    for key, addr, old, new in rows:
        a = "" if addr == key else f"   [{addr}]"
        print(f"  {key:<{w}}  {_fmt(old)} -> {_fmt(new)}{a}", file=file)


def changes_json(rows):
    return [dict(key=k, address=a, old=o if isinstance(o, (int, float, str, bool, list, tuple, dict, type(None))) else repr(o), new=n)
            for k, a, o, n in rows]


# ======================================================================================================== audit
def audit(out_path=None):
    """Inventory of every default, dataclass field and module constant, with addresses that `set` accepts."""
    import openwaam
    skipped = import_all()
    root = Path(openwaam.__file__).parent
    rows = []
    for p in sorted(root.rglob("*.py")):
        mod = "openwaam." + ".".join(p.relative_to(root).with_suffix("").parts)
        mod = mod[:-9] if mod.endswith(".__init__") else mod
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        rel = f"openwaam/{p.relative_to(root)}"

        def val(node):
            try:
                return ast.unparse(node)
            except Exception:
                return "?"

        for s in tree.body:
            if isinstance(s, (ast.Assign, ast.AnnAssign)):
                tg = s.targets[0] if isinstance(s, ast.Assign) else s.target
                if isinstance(tg, ast.Name) and tg.id.isupper() and s.value is not None:
                    rows.append((mod, "constant", f"{mod}:{tg.id}", val(s.value), f"{rel}:{s.lineno}"))

        def funcs(body, prefix):
            for s in body:
                if isinstance(s, ast.ClassDef):
                    dc = any((isinstance(d, ast.Name) and d.id == "dataclass") or (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "dataclass")
                             for d in s.decorator_list)
                    if dc:
                        for f in s.body:
                            if isinstance(f, ast.AnnAssign) and isinstance(f.target, ast.Name) and f.value is not None:
                                v = val(f.value)
                                rows.append((mod, "field", f"{mod}:{prefix}{s.name}.{f.target.id}", v, f"{rel}:{f.lineno}"))
                    funcs(s.body, f"{prefix}{s.name}.")
                elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    a = s.args
                    pos = a.posonlyargs + a.args
                    for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
                        rows.append((mod, "param", f"{mod}:{prefix}{s.name}({arg.arg})", val(d), f"{rel}:{s.lineno}"))
                    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                        if d is not None:
                            rows.append((mod, "param", f"{mod}:{prefix}{s.name}({arg.arg})", val(d), f"{rel}:{s.lineno}"))
        funcs(tree.body, "")
    numba = _numba_functions(root)
    lines = ["# OpenWAAM knobs: every default, dataclass field and module constant", "",
             f"Generated by `python tools/override_defaults.py audit` from openwaam {openwaam.__version__}. "
             "Each address can be given to `--set ADDRESS=VALUE` or put under `overrides:` in a profile.",
             "A parameter default only acts when the caller leaves that argument out; append `!` to force it. "
             "Named knobs (`python tools/override_defaults.py list`) cover the values that matter most and the literals "
             "written inside function bodies. See also `docs/hardcoded.md`.", "",
             f"{len(rows)} entries. Functions compiled with Numba ({sum(len(v) for v in numba.values())}) are marked: their defaults and the module "
             "constants they read are frozen at compile time and cached on disk, so overriding them has no effect.", ""]
    if skipped:
        lines += ["Modules not imported here (optional dependencies; their entries are listed but `check` cannot reach them): "
                  + ", ".join(f"`{k}`" for k in sorted(skipped)), ""]
    cur = None
    for mod, kind, addr, v, where in rows:
        if mod != cur:
            lines += ["", f"## {mod}", "", "| kind | address | default | where |", "|---|---|---|---|"]
            cur = mod
        nb = " (numba)" if addr.split(":", 1)[1].split("(")[0] in numba.get(mod, set()) else ""
        v = v.replace("|", "\\|").replace("\n", " ")
        if len(v) > 80:
            v = v[:77] + "..."
        lines.append(f"| {kind}{nb} | `{addr}` | `{v}` | {where} |")
    text = "\n".join(lines) + "\n"
    if out_path:
        Path(out_path).write_text(text)
    return rows, text


def _numba_functions(root):
    out = {}
    for p in root.rglob("*.py"):
        mod = "openwaam." + ".".join(p.relative_to(root).with_suffix("").parts)
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for s in tree.body:
            if isinstance(s, ast.FunctionDef) and any("njit" in ast.unparse(d) or "jit" in ast.unparse(d) for d in s.decorator_list):
                out.setdefault(mod, set()).add(s.name)
    return out


# ======================================================================================================== commands
def _gather(args):
    """Overrides and job settings from -c profile(s) and --set."""
    ov, job, desc = {}, {}, []
    for c in args.config or []:
        prof = load_profile(c)
        ov.update(prof.get("overrides") or {})
        job.update(prof.get("job") or {})
        if prof.get("description"):
            desc.append(str(prof["description"]).strip())
    for s in args.set or []:
        if "=" not in s:
            raise SystemExit(f"--set {s!r}: use KEY=VALUE")
        k, v = s.split("=", 1)
        ov[k.strip()] = parse_value(v)
    return ov, job, desc


def cmd_list(args):
    import_all()
    groups = {}
    for k, d in KNOBS.items():
        groups.setdefault(d["group"], []).append(k)
    for g, keys in groups.items():
        if args.grep and not any(args.grep.lower() in (k + KNOBS[k]["doc"]).lower() for k in keys):
            continue
        print(f"\n# {g}")
        for k in keys:
            d = KNOBS[k]
            if args.grep and args.grep.lower() not in (k + d["doc"]).lower():
                continue
            try:
                cur = _fmt(get(k))
            except Exception as e:
                cur = f"<{type(e).__name__}: {e}>"
            how = d["addr"] if d["addr"] else f"hook ({d['hook']}): replaces the code holding the literal"
            print(f"  {k} = {cur}  [{d['unit']}]\n      {d['doc']}\n      -> {how}")
    bad = _check_knob_addresses()
    if bad:
        print("\nWARNING: knobs whose address no longer resolves (package changed?):")
        for k, e in bad:
            print(f"  {k}: {e}")


def cmd_get(args):
    import_all()
    for k in args.keys:
        try:
            print(f"{k} = {_fmt(get(k))}")
        except Exception as e:
            print(f"{k}: {type(e).__name__}: {e}")


def cmd_audit(args):
    rows, text = audit(args.out)
    if args.out:
        print(f"{len(rows)} entries written to {args.out}")
    else:
        print(text)


def cmd_check(args):
    ov, job, desc = _gather(args)
    for d in desc:
        print(d)
    rows = apply(ov)
    print_changes(rows)
    if job:
        print("job:", json.dumps(job))
    if args.plan:                       # plan the job's part quickly to show what the overrides do to the plan
        if args.stl:
            job["stl"] = args.stl
        if "stl" not in job:
            raise SystemExit("check --plan: give the part with --stl or job.stl in the profile")
        _quick_plan(job)


def _quick_plan(job):
    import openwaam.server.jobs as jobs
    import openwaam.workflow as wf
    spec = _spec(job)
    import shutil, tempfile
    d = tempfile.mkdtemp(prefix="od_plan_")
    shutil.copy(job["stl"], os.path.join(d, "input.stl"))
    part = jobs.load_part(spec, os.path.join(d, "input.stl"))
    plan = wf.plan_build(part, spec.process(), arm=None)
    print(f"plan (no robot): bead {1e3 * plan.bead.width:.2f} x {1e3 * plan.bead.height:.2f} mm, step-over {1e3 * plan.step_over:.2f} mm, "
          f"layer {1e3 * plan.layer_height:.2f} mm, {plan.toolpath.n_layers} layers, {plan.toolpath.weld_length:.1f} m of bead")


def _spec(job):
    from openwaam.server.jobs import JobSpec
    names = {f.name for f in dataclasses.fields(JobSpec)}
    unknown = set(job) - names - {"stl", "max_weld_m", "max_size_m", "pool_options"}
    if unknown:
        raise SystemExit(f"job: unknown keys {sorted(unknown)}; JobSpec has {sorted(names)}")
    return JobSpec(**{k: v for k, v in job.items() if k in names})


def cmd_job(args):
    ov, job, desc = _gather(args)
    if args.stl:
        job["stl"] = args.stl
    if args.level:
        job["level"] = args.level
    if "stl" not in job:
        raise SystemExit("job: give the part with --stl or job.stl in the profile")
    rows = apply(ov)
    import shutil
    import uuid
    import openwaam
    import openwaam.server.jobs as jobs
    from openwaam.server.worker import write_status
    spec = _spec(job)
    if args.jobs_dir:
        out = Path(args.jobs_dir) / uuid.uuid4().hex
    else:
        out = Path(args.out or f"out/override_job_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    stl = Path(job["stl"]).expanduser()
    if not stl.is_absolute() and args.config:
        cand = Path(args.config[0]).parent / stl
        stl = cand if cand.exists() else stl
    shutil.copy(stl, out / "input.stl")
    applied = dict(openwaam_version=openwaam.__version__, profiles=[str(c) for c in args.config or []], description=desc,
                   job=dict(job, stl=str(stl)), overrides=changes_json(rows), started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out / "overrides_applied.json").write_text(json.dumps(applied, indent=1, default=str))
    (out / "job.json").write_text(json.dumps(dict(spec=dataclasses.asdict(spec), input="input.stl"), default=str))
    print(f"job folder: {out}")
    print_changes(rows)
    write_status(str(out), state="running", stage="geometry", message="starting", started=time.time())

    def say(stage, message):
        print(f"[{time.strftime('%H:%M:%S')}] {stage}: {message}", flush=True)
        write_status(str(out), stage=stage, message=message)
    try:
        jobs.run_job(spec, str(out), "input.stl", progress=say, max_size_m=float(job.get("max_size_m", jobs.MAX_SIZE_M)),
                     max_weld_m=float(job.get("max_weld_m", 2000.0)), pool_options=job.get("pool_options"))
        write_status(str(out), state="done", stage="done", message="finished", finished=time.time())
        print(f"[{time.strftime('%H:%M:%S')}] done: {out}/result.json")
        if args.jobs_dir:
            print(f"open it in a running server: http://HOST:PORT/#job={out.name}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        write_status(str(out), state="failed", error=f"{type(e).__name__}: {e}", finished=time.time())
        raise SystemExit(1)


def cmd_serve(args):
    ov, job, desc = _gather(args)
    rows = apply(ov)                    # in this process too: alloys added here appear on the page
    print_changes(rows)
    env = os.environ
    env[ENV_TOOLS] = str(HERE)
    hook = str(HERE / "override_hook")
    env["PYTHONPATH"] = hook + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop(ENV_PROFILE, None)
    env[ENV_SET] = json.dumps(ov, default=list)          # merged profiles and --set, read by the job processes
    if args.threads:
        env["NUMBA_NUM_THREADS"] = str(args.threads)
    import uvicorn
    from openwaam.server.app import Limits, create_app
    lim = Limits(job_timeout_s=3600.0 * args.timeout_h) if args.timeout_h else Limits()
    print(f"serving on http://{args.host}:{args.port}  (jobs in {args.jobs}; job processes apply the same overrides)")
    uvicorn.run(create_app(args.jobs, lim), host=args.host, port=args.port)


def cmd_cli(args):
    ov, _, _ = _gather(args)
    print_changes(apply(ov), file=sys.stderr)
    from openwaam.cli import main
    sys.argv = ["openwaam"] + args.rest
    return main()


def cmd_run(args):
    ov, _, _ = _gather(args)
    print_changes(apply(ov), file=sys.stderr)
    if not args.rest:
        raise SystemExit("run: give a script after --")
    sys.argv = list(args.rest)
    runpy.run_path(args.rest[0], run_name="__main__")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring (python tools/override_defaults.py --help-long) and README section 'Changing defaults'.")
    ap.add_argument("--help-long", action="store_true", help="print the full usage text")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("-c", "--config", action="append", help="profile YAML (repeatable; later ones win)")
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="one override (repeatable; wins over profiles)")
    p = sub.add_parser("list", help="named knobs with current values"); p.add_argument("--grep"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("get", help="current value of knobs or addresses"); p.add_argument("keys", nargs="+"); p.set_defaults(fn=cmd_get)
    p = sub.add_parser("audit", help="inventory of every default (markdown)"); p.add_argument("--out"); p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("check", help="apply and print old -> new"); common(p)
    p.add_argument("--plan", action="store_true", help="also plan the profile's part without the robot and print bead, layers, length")
    p.add_argument("--stl", help="part for --plan (else job.stl of the profile)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("job", help="run one web-server job with the overrides"); common(p)
    p.add_argument("--stl"); p.add_argument("--level", choices=["plan", "build", "full"])
    g = p.add_mutually_exclusive_group(); g.add_argument("--out"); g.add_argument("--jobs-dir", help="a running server's jobs folder: the result opens in the page")
    p.set_defaults(fn=cmd_job)
    p = sub.add_parser("serve", help="web server whose jobs use the overrides"); common(p)
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--jobs", default="openwaam_jobs"); p.add_argument("--timeout-h", type=float, default=None)
    p.add_argument("--threads", type=int, default=None, help="NUMBA_NUM_THREADS for the jobs")
    p.set_defaults(fn=cmd_serve)
    for name, fn, h in (("cli", cmd_cli, "openwaam CLI with the overrides: ... cli -c P -- run wall"),
                        ("run", cmd_run, "Python script with the overrides: ... run -c P -- script.py args")):
        p = sub.add_parser(name, help=h); common(p); p.add_argument("rest", nargs=argparse.REMAINDER); p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    if args.help_long:
        print(__doc__)
        return
    if not getattr(args, "fn", None):
        ap.print_help()
        return
    if hasattr(args, "rest") and args.rest and args.rest[0] == "--":
        args.rest = args.rest[1:]
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
