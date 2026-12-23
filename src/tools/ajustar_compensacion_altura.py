"""Ajuste offline de derivadas XYZ; no escribe modelo activo ni mueve el robot."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from agarre_local import TemplateFeature,base_local,ajustar_derivadas_altura
from centrado import detectar
from localize_platform import load_intrinsics

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path);a=ap.parse_args();folder=a.folder
 K,D,*_=load_intrinsics('wrist');files=sorted(folder.glob('muestra_*.json'),key=lambda p:int(p.stem.split('_')[1]))
 if len(files)<9:raise RuntimeError('Faltan poses completas para ajustar XYZ')
 first=json.loads(files[0].read_text())[0];image=cv2.imread(str(folder/first['image']));detected=detectar(image,'N',pieza='pawn')
 if detected is None:raise RuntimeError('No detecto el peon inicial')
 template,tracker=TemplateFeature.create(image,detected,K,D);origin=np.array(first['tcp_mm']);basis=base_local(origin/1000);R0=np.array(first['R']);samples=[];measurements=[]
 for file in files:
  snapshots=json.loads(file.read_text());uv=[];xyz=[];orientations=[]
  for row in snapshots:
   image=cv2.imread(str(folder/row['image']));m=tracker.measure(image)
   uv.append([m['u'],m['v']]);xyz.append(basis.T@(np.array(row['tcp_mm'])-origin))
   angle=float(np.degrees(np.arccos(np.clip((np.trace(R0.T@np.array(row['R']))-1)/2,-1,1))))
   if angle>1.:raise RuntimeError(f'Orientacion cambia {angle:.2f} grados; no atribuyo todo a XYZ')
   orientations.append(angle);measurements.append(dict(image=row['image'],measurement=m,xyz_mm=xyz[-1].tolist(),orientation_deg=angle))
  if np.max(np.ptp(uv,axis=0))>1.:raise RuntimeError('Rasgo visual inestable entre capturas de la misma pose')
  samples.append(dict(segment=snapshots[0]['segment'],xyz_mm=np.median(xyz,axis=0).tolist(),uv=np.median(uv,axis=0).tolist()))
 (folder/'observaciones_visuales.json').write_text(json.dumps(measurements,indent=2))
 reference=dict(operator_validated=False,z_mm=float(origin[2]),tcp_mm=origin.tolist(),R_local=(basis.T@R0).tolist(),**template)
 model=ajustar_derivadas_altura(samples,reference,'pawn','N')
 (folder/'compensacion_altura_candidata.json').write_text(json.dumps(model,indent=2))
 print('Candidato guardado. Centro fisico pendiente; modelo activo sin cambios.')
 print('J XY px/mm',model['J_px_per_mm'],'J Z px/mm',model['J_z_px_per_mm'])
 print('Rango altura mm',model['z_range_mm'],'error max ajuste mm',model['residual_max_mm'],'error max pose excluida mm',model['heldout_max_mm'])

if __name__=='__main__':main()
