import json,numpy as np,sys
def steady(f):
    d=json.load(open(f+".json")); r=np.load(f+"_sections.npy"); x=r[:,0]*1e3; m=x>=x.max()-10
    a=np.load(f+"_fields.npz"); al=a["alpha"]; ks=int(a["ks"]); h=float(a["h"]); prof=al[int(0.029/h):int(0.037/h),:,ks:].sum(axis=2).mean(axis=0)*h*1e3
    return f"w {1e3*r[m,2].mean():.2f} h {1e3*r[m,1].mean():.2f} A {1e6*r[m,3].mean():.2f} pen {d['default_metrics']['penetration']*1e3:.2f} n {m.sum()} | profile {np.round(prof[:10],2)}"
for t in sys.argv[1:]:
    try: print(t, steady(t))
    except Exception as e: print(t,"missing",e)
