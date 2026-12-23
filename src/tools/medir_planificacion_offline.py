"""Comparacion de planes y tiempos con pose grabada, sin puerto serie ni camaras."""
import argparse,contextlib,io,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
import pick_place_real as pp
ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);a=ap.parse_args()
pose=dict(shoulder_pan=2058,shoulder_lift=1881,elbow_flex=1974,wrist_flex=3086,wrist_roll=2061,gripper=2750)
original_plan=pp.plan_pick_place;original_ik=pp.SO101Kin.ik
calls=[0];plans=[]
def ik(self,*args,**kwargs):calls[0]+=1;return original_ik(self,*args,**kwargs)
def plan(*args,**kwargs):
 s,info=original_plan(*args,**kwargs)
 attrs=('label','T','gripper','p0','p1','z0','z1','x_des','q0','q1')
 plans.append(dict(info=info,segments=[{k:getattr(v,k) for k in attrs if hasattr(v,k)} for v in s]))
 return s,info
pp.SO101Kin.ik=ik;pp.plan_pick_place=plan
results=[]
for src,dst,piece in [('d7','d5','pawn'),('c7','c5','pawn'),('g8','f6','knight')]:
 calls[0]=0;plans.clear();buf=io.StringIO();start=time.perf_counter();error=None
 sys.argv=['pick_place_real',src,dst,'--piece',piece,'--arco_continuo','--agil','--pose',json.dumps(pose),'--grasp_z_mm','26.3','--closing','tangential','--open_margin_mm','4','--comp_map','--use_patches']
 try:
  with contextlib.redirect_stdout(buf):pp.main()
 except (RuntimeError,SystemExit) as e:error=str(e)
 elapsed=time.perf_counter()-start
 results.append(dict(src=src,dst=dst,piece=piece,seconds=elapsed,ik_calls=calls[0],plans=list(plans),error=error))
 print(src,dst,'s',round(elapsed,3),'IK',calls[0],'error',error,flush=True)
a.output.write_text(json.dumps(results,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v)))
