#!/usr/bin/env python3
"""Visualización CAD aislada: soporte ArUco PROPUESTO, sin hardware, cámaras reales ni mj_step."""
import argparse,copy,json,os,time,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--view',action='store_true');p.add_argument('--seconds',type=float,default=0);a=p.parse_args()
os.environ['MUJOCO_GL']='glfw' if a.view else 'egl'
os.environ['PYGLFW_LIBRARY_VARIANT']='x11'
import mujoco
OUT=ROOT/'reports/aruco_gripper_print';OUT.mkdir(exist_ok=True)
source=ET.parse(ROOT.parent/'hardware/model/so101_robonine.xml').getroot()
root=ET.Element('mujoco',model='PROPUESTA_SOPORTE_FIJO_ArUco_sin_hardware')
ET.SubElement(root,'compiler',angle='radian',meshdir=str(ROOT.parent/'hardware/model/assets'),autolimits='true')
ET.SubElement(root,'option',gravity='0 0 0');ET.SubElement(ET.SubElement(root,'visual'),'global',offwidth='1280',offheight='960')
root.append(copy.deepcopy(source.find('default')))
assets=copy.deepcopy(source.find('asset'));root.append(assets)
marker=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),11,600)
marker=cv2.copyMakeBorder(marker,96,96,96,96,cv2.BORDER_CONSTANT,value=255)
texture=OUT/'propuesta_id11_textura.png';cv2.imwrite(str(texture),marker)
ET.SubElement(assets,'texture',name='aruco11_propuesta',type='2d',file=str(texture))
ET.SubElement(assets,'material',name='aruco11_propuesta',texture='aruco11_propuesta',texrepeat='1 1',reflectance='0')
world=ET.SubElement(root,'worldbody')
ET.SubElement(world,'light',pos='.2 -.2 .6',dir='-.2 .2 -.6',diffuse='.8 .8 .8')
ET.SubElement(world,'light',pos='-.2 .2 .5',dir='.2 -.2 -.5',diffuse='.6 .6 .6')
g=copy.deepcopy(next(b for b in source.iter('body') if b.get('name')=='gripper'))
g.set('pos','0 0 0')
# The fixed root has no wrist-roll joint, so the reference can be inspected without the full arm.
for j in list(g.findall('joint')):g.remove(j)
world.append(g)
# Highlight fixed structure and distinguish movable fingers. No source model is altered.
for geom in g.findall('geom'):
 if geom.get('mesh')=='gripper_print':geom.set('rgba','.12 .55 .68 1')
for name in ['jaw_1','jaw_2']:
 body=next(b for b in g.findall('body') if b.get('name')==name)
 for geom in body.findall('geom'):
  if geom.get('mesh','').endswith('_print'):geom.set('rgba','.9 .42 .12 1')
 ET.SubElement(body,'site',name='DEDO_'+name[-1],pos='0 -.02 0',size='.001',rgba='.95 .5 .1 1')
# Illustrative bracket on a side of the fixed structure, outside the central wrist-camera line.
# This is not a CAD-approved hole pattern or a certified mounting/clearance solution.
ET.SubElement(g,'geom',name='anclaje_propuesto',type='capsule',fromto='.064 .065 0 .085 .065 .035',size='.0025',rgba='.2 .9 .4 1',contype='0',conaffinity='0',mass='0')
plate=ET.SubElement(g,'body',name='SOPORTE_PROPUESTO_NO_EXISTENTE',pos='.085 .065 .035')
ET.SubElement(plate,'geom',name='placa_33mm_propuesta',type='box',size='.0165 .0165 .0008',rgba='.95 .95 .95 1',contype='0',conaffinity='0',mass='0')
ET.SubElement(plate,'geom',name='pegatina_ArUco11_propuesta',type='plane',pos='0 0 .00085',size='.0165 .0165 .001',material='aruco11_propuesta',contype='0',conaffinity='0',mass='0')
ET.SubElement(plate,'site',name='ARUCO_AQUI',pos='0 0 .0015',size='.001',rgba='0 .7 0 1')
ET.SubElement(g,'site',name='CUERPO_FIJO',pos='0 .045 .025',size='.001',rgba='0 .7 .9 1')
ET.indent(root);xml=OUT/'propuesta_soporte_aruco.xml';ET.ElementTree(root).write(xml,encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)

def opening(opened):
 for name,value in [('gripper',5.55538 if opened else 1.5),('jaw_1_slide',.04 if opened else .0108),('jaw_2_slide',.04 if opened else .0108)]:
  j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name);d.qpos[m.jnt_qposadr[j]]=value
 mujoco.mj_forward(m,d)
opening(True)
if not a.view:
 cam=mujoco.MjvCamera();cam.lookat[:]=[.025,.06,.02];cam.distance=.36;cam.azimuth=115;cam.elevation=-35
 with mujoco.Renderer(m,height=900,width=1200) as renderer:
  opt=mujoco.MjvOption();opt.geomgroup[3]=False;opt.label=mujoco.mjtLabel.mjLABEL_SITE
  renderer.update_scene(d,camera=cam,scene_option=opt);rgb=renderer.render()
 cv2.imwrite(str(OUT/'propuesta_soporte_aruco.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 print(OUT/'propuesta_soporte_aruco.png')
else:
 import glfw
 glfw.init_hint(glfw.PLATFORM,glfw.PLATFORM_X11)
 import mujoco.viewer
 state={'open':True,'toggle':False}
 def key(keycode):
  if keycode in (ord('A'),ord('a')):state['toggle']=True
 with mujoco.viewer.launch_passive(m,d,key_callback=key) as viewer:
  viewer.cam.lookat[:]=[.025,.06,.02];viewer.cam.distance=.36;viewer.cam.azimuth=115;viewer.cam.elevation=-35
  viewer.opt.geomgroup[3]=False;viewer.opt.label=mujoco.mjtLabel.mjLABEL_SITE
  print('VISOR_LISTO: azul=cuerpo fijo, naranja=dedos moviles, verde=soporte PROPUESTO. A abre/cierra solo el modelo.',flush=True)
  start=time.monotonic()
  while viewer.is_running() and (a.seconds==0 or time.monotonic()-start<a.seconds):
   if state['toggle']:
    with viewer.lock():state['open']=not state['open'];opening(state['open'])
    state['toggle']=False
   viewer.sync();time.sleep(.03)
