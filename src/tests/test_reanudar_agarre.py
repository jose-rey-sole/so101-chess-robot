"""Reanudar no repite el preagarre ni acepta una pose alta."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LOW={'shoulder_pan':2105,'shoulder_lift':1581,'elbow_flex':2640,'wrist_flex':2838,'wrist_roll':2084,'gripper':2866}
HIGH={**LOW,'shoulder_lift':1881,'elbow_flex':1974,'wrist_flex':3086}
def plan(pose):
 return subprocess.run([str(ROOT/'py.sh'),'control/pick_place_real.py','d7','d5','--piece','pawn','--arco_continuo','--reanudar_agarre','--agil','--comp_map','--comp_src','-13.57','-7.82','--grasp_z_mm','26.3','--pose',json.dumps(pose)],cwd=ROOT,text=True,capture_output=True)
def test_resume_starts_at_actual_grasp_without_approach():
 r=plan(LOW)
 assert r.returncode==0,r.stdout+r.stderr
 assert "etapas a ejecutar: ['cerrar', 'arco continuo', 'soltar', 'retirada']" in r.stdout
 assert 'sin repetir aproximacion' in r.stdout
 assert 'PLAN OK' in r.stdout

def test_resume_refuses_high_pose():
 r=plan(HIGH)
 assert r.returncode!=0
 assert 'no esta en el preagarre esperado' in r.stderr
