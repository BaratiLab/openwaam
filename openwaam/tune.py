"""Choose process settings that minimise a defect score from the thermal model."""
from __future__ import annotations

import time


def coordinate_search(evaluate, space: dict, start: dict, rounds: int = 1, verbose: bool = True):
    """Vary one setting at a time over its listed values, keep the best, move on.

    evaluate(settings) -> (objective, info). Results are cached, so a setting
    already tried costs nothing. Returns (best settings, log of every run).
    """
    cache, log = {}, []

    def run(s):
        key = tuple(sorted(s.items()))
        if key not in cache:
            t0 = time.time()
            obj, info = evaluate(dict(s))
            cache[key] = (obj, info)
            log.append(dict(settings=dict(s), objective=obj, info=info, seconds=time.time() - t0))
            if verbose:
                print(f"  {s} -> {obj:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        return cache[key][0]

    best = dict(start)
    best_obj = run(best)
    for _ in range(rounds):
        changed = False
        for name, values in space.items():
            for v in values:
                trial = dict(best, **{name: v})
                obj = run(trial)
                if obj < best_obj - 1e-12:
                    best, best_obj, changed = trial, obj, True
        if not changed:
            break
    return best, log
