import pickle, json, numpy as np
from openwaam import Process
from openwaam.vision import impeller_from_image
from openwaam.workflow import plan_build
IMG = "/mnt/user-data/uploads/635d2c8e-image.png"
proc = Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06, wire_diameter=0.0012, travel_speed=0.006)
est = impeller_from_image(IMG, 0.2, index=0)
plan = plan_build(est.part, proc, arm="abb_irb2600")
tuned = plan_build(est.part, proc, arm=None, feature_power={"blade": 0.7})
print(est.blade_count, plan.part.n_blades, plan.part.n_splitters, plan.toolpath.summary(), plan.trajectory.info)
pickle.dump(dict(est=est, plan=plan, tuned_power=tuned.trajectory.power), open("film_plan.pkl", "wb"))
plan.part.save_stl("impeller.stl")
