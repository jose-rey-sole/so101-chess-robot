"""Contrasta giros relativos de FK y ChArUco; no ajusta mapa ni mueve hardware."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from localize_platform import load_intrinsics
from servo_hibrido import matriz_pose

def angle(R):return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))

def analyze(folder,local_path):
 rows=json.loads((folder/'observaciones.json').read_text());model=json.loads(local_path.read_text());Y=np.array(model['T_tcp_camera']);W=np.array(model['T_world_pattern']);K,D,*_=load_intrinsics('wrist');poses=[]
 for row in rows:
  views=[]
  for s in row['samples']:
   obj=np.array(s['object_points_m']);pix=np.array(s['image_points_px']);ok,r,t=cv2.solvePnP(obj,pix,K,D,flags=cv2.SOLVEPNP_IPPE)
   if not ok:raise RuntimeError('No hay pose del patron')
   ok,r,t=cv2.solvePnP(obj,pix,K,D,r,t,True);C=matriz_pose(r,t);V=W@np.linalg.inv(C)@np.linalg.inv(Y);F=np.array(s['world_tcp_fk']);pr,_=cv2.projectPoints(obj,r,t,K,D)
   views.append(dict(F=F,V=V,reprojection_rms_px=float(np.sqrt(np.mean(np.sum((pr.reshape(-1,2)-pix)**2,axis=1)))),raw=s['raw']))
  poses.append((row['pose'],views))
 first=poses[0][1][0];F0=first['F'];V0=first['V'];alignment=F0@np.linalg.inv(V0);base_raw=first['raw']['shoulder_pan'];report=[]
 for index,views in poses:
  measurements=[]
  for v in views:
   F=v['F'];V=alignment@v['V'];measurements.append(dict(fk_angle_deg=angle(F0[:3,:3].T@F[:3,:3]),visual_angle_deg=angle(V0[:3,:3].T@v['V'][:3,:3]),relative_orientation_disagreement_deg=angle(F[:3,:3].T@V[:3,:3]),relative_position_disagreement_mm=float(np.linalg.norm(F[:3,3]-V[:3,3])*1000),pan_delta_deg=(v['raw']['shoulder_pan']-base_raw)*360/4096,reprojection_rms_px=v['reprojection_rms_px'],tcp_fk_mm=(F[:3,3]*1000).tolist(),tcp_visual_aligned_mm=(V[:3,3]*1000).tolist()))
  report.append(dict(pose=index,measurements=measurements))
 board=cv2.aruco.CharucoBoard((6,8),.03,.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100));det=cv2.aruco.CharucoDetector(board);references={};fixed=[]
 for index,_ in poses:
  im=cv2.imread(str(folder/f'fixed_{index}.jpg'));cc,ci,_,_=det.detectBoard(im)
  if cc is None:continue
  current={int(j):p for j,p in zip(ci.ravel(),cc.reshape(-1,2))}
  if not references:references=current
  common=set(current)&set(references);shifts=[np.linalg.norm(current[j]-references[j]) for j in common]
  fixed.append(dict(pose=index,common_corners=len(common),median_shift_px=float(np.median(shifts)),max_shift_px=float(max(shifts))))
 allrows=[m for r in report for m in r['measurements']];summary=dict(postures=len(poses),measurements=len(allrows),max_relative_rotation_error_deg=max(v['relative_orientation_disagreement_deg'] for v in allrows),max_relative_position_error_mm=max(v['relative_position_disagreement_mm'] for v in allrows),max_fixed_pattern_shift_px=max(v['max_shift_px'] for v in fixed),mapping_changed=False,reference_alignment='Primera pose alineada una sola vez; restantes posturas sin reajustar',reference_handeye=str(local_path),poses=report,fixed_pattern=fixed)
 (folder/'verificacion_giro.json').write_text(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path);ap.add_argument('--handeye',type=Path,default=ROOT/'reports/handeye_charuco_nuevo/20261203_013851/handeye_local_diagnostico.json');a=ap.parse_args();r=analyze(a.folder,a.handeye);print({k:v for k,v in r.items() if k not in ['poses','fixed_pattern']})
 for row in r['poses']:
  m=row['measurements'][0];print('postura',row['pose'],'encoder',round(m['pan_delta_deg'],3),'visual',round(m['visual_angle_deg'],3),'error relativo mm',round(m['relative_position_disagreement_mm'],3))
