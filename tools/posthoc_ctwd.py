"""Lower-feed transfer only. Reuse the original window selection and training anchor."""
import json
import sys
from pathlib import Path

import numpy as np
from openwaam import Process

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'examples/validation_holscher_ctwd'))
import holscher_ctwd as h

data = root.parent / 'datasets/holscher_ctwd/holscher_dataset'
train, _ = h.windows(data / 'trainings_data.csv')
test, _ = h.windows(data / 'eval_lower_wire_feed.csv')
ref = train[train.valid & (abs(train.ctwd - h.CTWD_REF) <= .5)].I_mean.mean()
p = Process()
pred, valid = h.predict(test.ctwd.values, 2.5, ref, const=p.melting_constants())
mask = test.valid & valid
result = h.metrics(test.I_mean.values[mask], pred['revised'][mask])
result.update(constants=p.melting_constants(), reference_A=ref)
Path("result.json").write_text(json.dumps(result,indent=2))
print(result)
