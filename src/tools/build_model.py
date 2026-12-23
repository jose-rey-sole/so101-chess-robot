#!/usr/bin/env python3
"""Reconstruye el modelo MuJoCo (MJCF + mallas) a partir de lo exportado de Fusion 360.

Entradas  : fusion_export/ (mallas por cuerpo en coordenadas MUNDO, mm; manifest; joints; parametros)
            config/mass_config.yaml  (densidades/masas editables)
Salidas   : model/assets/*.stl (metros, en el sistema de cada eslabon)
            model/so101_robonine.xml   (solo robot)
            model/scene_chess.xml      (robot + tablon + tablero + piezas libres)
            model/robot_inertials.json (reporte de masas/inercias por eslabon)

Convenciones (verificadas moviendo cada junta en Fusion):
  * Cada eslabon tiene un frame con ORIGEN en su eje de junta y EJES ALINEADOS CON EL MUNDO en la
    configuracion cero de Fusion (todas las juntas = 0). qpos=0  ==  pose de Fusion (brazo plegado).
  * Fusion rota el 'occurrence one' (+valor) alrededor de rotationAxisVector. Para pan/lift/elbow/flex
    el hijo es 'one' -> eje MJCF = eje Fusion. Para wrist_roll el hijo es 'two' -> eje MJCF = -eje Fusion.
  * Gripper: cremallera-pinon (m0.8, 18T => radio primitivo 7.2 mm). Rotar el pinon +Y abre. Cero de Fusion
    = ABIERTO (80.8 mm entre pads). En MJCF q=0 es CERRADO y q=max abierto (usando 'ref' = pose de Fusion).
"""
import json
from pathlib import Path
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
FE = ROOT.parent / "hardware" / "fusion_export"
OUT = ROOT.parent / "hardware" / "model"
ASSETS = OUT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open(ROOT.parent / "configs" / "mass_config.yaml"))
man = json.load(open(FE / "bodies_manifest.json"))
for _b in man:   # correcciones de asignacion pieza -> eslabon (config/mass_config.yaml: link_overrides)
    for _pref, _lk in (cfg.get("link_overrides") or {}).items():
        if _b["component"].startswith(_pref):
            _b["link"] = _lk
jp = json.load(open(FE / "joints_and_params.json", encoding="utf8"))
J = {j["name"]: j for j in jp["joints"]}
P = {p["name"]: p for p in jp["parameters"]}
MM = 1e-3

# ----------------------------------------------------------------------------- frames (mm, mundo)
org = {
    "L0": np.zeros(3),
    "L1": np.array(J["J_shoulder_pan"]["origin_mm"]),
    "L2": np.array(J["J_shoulder_lift"]["origin_mm"]),
    "L3": np.array(J["J_elbow_flex"]["origin_mm"]),
    "L4": np.array(J["J_wrist_flex"]["origin_mm"]),
    "L5": np.array(J["J_wrist_roll_Robonine"]["origin_mm"]),
    "G": np.array(J["J_engranaje"]["origin_mm"]),
    "F1": np.array(J["J_dedo_1"]["origin_mm"]),
    "F2": np.array(J["J_dedo_2"]["origin_mm"]),
}
parent = {"L1": "L0", "L2": "L1", "L3": "L2", "L4": "L3", "L5": "L4", "G": "L5", "F1": "L5", "F2": "L5"}
LINK_NAME = {"L0": "base", "L1": "shoulder", "L2": "upper_arm", "L3": "lower_arm", "L4": "wrist",
             "L5": "gripper", "G": "pinion", "F1": "jaw_1", "F2": "jaw_2"}
CLASS_RGBA = {"print": (0.77, 0.21, 0.15, 1), "servo": (0.10, 0.10, 0.10, 1),
              "metal": (0.72, 0.72, 0.74, 1)}


# ----------------------------------------------------------------------------- masas
def body_mass_kg(m, group_vol):
    k, v, c = m["kind"], m["vol_cm3"], m["component"]
    if k == "print":
        if c.startswith("Dedo"):
            d = cfg["finger_density_g_cm3"]
        elif c.startswith("Pad_TPU"):
            d = cfg["tpu_pad_density_g_cm3"]
        else:
            d = cfg["print_effective_density_g_cm3"]
        return v * d / 1000
    if k == "servo":
        return cfg["servo_mass_g"] / 1000 * v / group_vol[m["servo_group"]]
    if k == "camera":
        return cfg["camera_mass_g"] / 1000 * v / group_vol["__camera__"]
    return v * cfg["steel_density_g_cm3"] / 1000  # hw / metal


group_vol = {}
for m in man:
    if m["kind"] == "servo":
        group_vol[m["servo_group"]] = group_vol.get(m["servo_group"], 0) + m["vol_cm3"]
    if m["kind"] == "camera":
        group_vol["__camera__"] = group_vol.get("__camera__", 0) + m["vol_cm3"]


def load(m):
    return trimesh.load(FE / m["file"], force="mesh")


def props(mesh):
    """volumen (mm3), COM (mm), inercia sobre el COM con densidad 1 (mm5)."""
    mm = mesh if (mesh.is_watertight and mesh.volume > 0) else mesh.convex_hull
    return mm.volume, mm.center_mass, mm.moment_inertia


def simplify(mesh, target):
    if len(mesh.faces) <= target:
        return mesh
    try:
        return mesh.simplify_quadric_decimation(face_count=int(target))
    except Exception as e:  # noqa
        print("  (sin simplificar)", e)
        return mesh


# ----------------------------------------------------------------------------- por eslabon
links = {}
for lk in org:
    items = [m for m in man if m["link"] == lk]
    meshes = {}
    mtot = 0.0
    mcom = np.zeros(3)
    parts = []
    for m in items:
        me = load(m)
        me.apply_translation(-org[lk])  # -> frame del eslabon (mm)
        v, c, I1 = props(me)
        mass = body_mass_kg(m, group_vol)
        parts.append((mass, c, I1 / v * mass))  # inercia (kg mm2) sobre su COM
        mtot += mass
        mcom += mass * c
        meshes.setdefault(m["kind"], []).append(me)
    mcom /= mtot
    Itot = np.zeros((3, 3))
    for mass, c, Ic in parts:
        d = c - mcom
        Itot += Ic + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    Itot *= 1e-6  # kg mm2 -> kg m2
    links[lk] = dict(mass=mtot, com=mcom * MM, I=Itot, meshes=meshes)
    print(f"{LINK_NAME[lk]:10s} masa={mtot*1000:7.1f} g  com(mm)={np.round(mcom,1)}  cuerpos={len(items)}")
total = sum(l["mass"] for l in links.values())
print(f"MASA TOTAL robot = {total*1000:.0f} g")


# ----------------------------------------------------------------------------- mallas (metros)
def save_mesh(name, mesh):
    mesh = mesh.copy()
    mesh.apply_scale(MM)
    mesh.export(ASSETS / f"{name}.stl")


vis_assets = {}  # link -> [(meshname, rgba)]
col_assets = {}  # link -> meshname
for lk, L in links.items():
    n = LINK_NAME[lk]
    groups = {}
    for kind, lst in L["meshes"].items():
        cls = {"camera": "servo", "hw": "metal"}.get(kind, kind)
        groups.setdefault(cls, []).extend(lst)
    vis_assets[lk] = []
    for cls, lst in groups.items():
        allm = trimesh.util.concatenate(lst)
        allm = simplify(allm, 14000 if cls != "metal" else 6000)
        nm = f"{n}_{cls}"
        save_mesh(nm, allm)
        vis_assets[lk].append((nm, CLASS_RGBA[cls]))
    body = [m for k, l in L["meshes"].items() if k in ("print", "servo", "camera", "metal") for m in l]
    hull = simplify(trimesh.util.concatenate(body).convex_hull, 400)
    save_mesh(f"{n}_col", hull)
    col_assets[lk] = f"{n}_col"
for lk in ("F1", "F2"):
    n = LINK_NAME[lk]
    pad = [load(m) for m in man if m["link"] == lk and m["component"].startswith("Pad_TPU")][0]
    pad.apply_translation(-org[lk])
    save_mesh(f"{n}_pad_col", simplify(pad.convex_hull, 200))
    fin = [load(m) for m in man if m["link"] == lk and m["component"].startswith("Dedo")][0]
    fin.apply_translation(-org[lk])
    save_mesh(f"{n}_finger_col", simplify(fin.convex_hull, 300))

env_assets = []  # estatico, coordenadas mundo
for m in man:
    if m["link"].startswith("E"):
        me = load(m)
        nm = "env_" + m["link"][1:].lower() + "_" + Path(m["file"]).stem
        save_mesh(nm, me)
        env_assets.append((nm, m["link"]))
piece_files = {}
piece_info = {}
KIND_BY_COMP = {"Pieza_Peon": "pawn", "Pieza_Torre": "rook", "Pieza_Alfil": "bishop", "Pieza_Dama": "queen",
                "Pieza_Rey": "king", "Pieza_Caballo": "knight"}
# Las piezas son concavas (cuello estrecho, brida, cabeza): el hull convexo de MuJoCo las volveria un cono y el
# gripper las expulsaria. Se descomponen en bandas z (base / columna / cabeza), cada una con su casco convexo.
BANDS = [(-1.0, 4.2), (4.2, 24.6), (24.6, 27.0), (27.0, 1e3)]  # base / columna 16 mm / brida 20 mm / cabeza


def band_hull(mesh, z0, z1):
    m = mesh.slice_plane([0, 0, z0], [0, 0, 1], cap=False)
    m = m.slice_plane([0, 0, z1], [0, 0, -1], cap=False)
    return m.convex_hull


for fpath in sorted((FE / "pieces").glob("*.stl")):
    me = trimesh.load(fpath, force="mesh")
    nm = "piece_" + fpath.stem.replace("Pieza_", "").lower()
    save_mesh(nm, me)
    cols = []
    for i, (z0, z1) in enumerate(BANDS):
        h = band_hull(me, z0, z1)
        save_mesh(f"{nm}_col{i}", h)
        cols.append((f"{nm}_col{i}", h.volume))
    mtot = me.volume / 1000 * cfg["piece_density_g_cm3"] / 1000  # mm3->cm3 ; g->kg
    vt = sum(v for _, v in cols)
    piece_files[fpath.stem] = (nm, [(n, mtot * v / vt) for n, v in cols])
    piece_info[KIND_BY_COMP[fpath.stem]] = dict(height_m=float(me.bounds[1][2]) * MM, mass_kg=mtot)


# ----------------------------------------------------------------------------- XML
def f(x):
    return " ".join(f"{v:.6g}" for v in np.atleast_1d(x))


def rel(lk):
    return (org[lk] - org[parent[lk]]) * MM


def inertial(lk):
    L = links[lk]
    I = L["I"]
    return (f'<inertial pos="{f(L["com"])}" mass="{L["mass"]:.6g}" '
            f'fullinertia="{I[0,0]:.6g} {I[1,1]:.6g} {I[2,2]:.6g} {I[0,1]:.6g} {I[0,2]:.6g} {I[1,2]:.6g}"/>')


def vis(lk, ind):
    return "".join(f'{ind}<geom type="mesh" mesh="{nm}" rgba="{f(c)}" contype="0" conaffinity="0" group="2" mass="0"/>\n'
                   for nm, c in vis_assets[lk])


def col(lk, ind):
    return f'{ind}<geom type="mesh" mesh="{col_assets[lk]}" class="col" mass="0"/>\n'


def ax(name):
    a = np.array(J[name]["axis_fusion"])
    return a / np.linalg.norm(a)


def lim(name):
    return J[name]["limits_rad"]


gear_ax = -ax("J_engranaje")  # +q = abre
gear_max = J["J_engranaje"]["limits_rad"][1]
R_PITCH = 0.8e-3 * 18 / 2  # radio primitivo del pinon (m)
trav = J["J_dedo_1"]["limits_mm"][1] * MM  # recorrido por dedo (m)

pad_bb = [m["bbox_mm"] for m in man if m["component"].startswith("Pad_TPU")]
xs = [pad_bb[0][0][0], pad_bb[0][1][0], pad_bb[1][0][0], pad_bb[1][1][0]]
tcp_world = np.array([0.5 * (min(xs) + max(xs)), 0.5 * (pad_bb[0][0][1] + pad_bb[0][1][1]),
                      0.5 * (pad_bb[0][0][2] + pad_bb[0][1][2])])
tip_world = tcp_world.copy()
tip_world[1] = pad_bb[0][1][1]
cam_world = np.mean([m["com_mm"] for m in man if m["kind"] == "camera"], axis=0)
tcp_l = (tcp_world - org["L5"]) * MM
tip_l = (tip_world - org["L5"]) * MM
cam_l = (cam_world - org["L5"]) * MM
print("TCP (mundo, mm, pose cero Fusion):", np.round(tcp_world, 2), " camara:", np.round(cam_world, 1))

names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
jn = {"shoulder_pan": "J_shoulder_pan", "shoulder_lift": "J_shoulder_lift", "elbow_flex": "J_elbow_flex",
      "wrist_flex": "J_wrist_flex", "wrist_roll": "J_wrist_roll_Robonine"}


def hinge(name, axis, rng):
    return f'<joint name="{name}" type="hinge" axis="{f(axis)}" range="{rng[0]:.6g} {rng[1]:.6g}"/>'


allmeshes = []
for lk in links:
    allmeshes += [nm for nm, _ in vis_assets[lk]]
    if lk not in ("G", "F1", "F2"):
        allmeshes.append(col_assets[lk])
allmeshes += ["jaw_1_pad_col", "jaw_2_pad_col", "jaw_1_finger_col", "jaw_2_finger_col"]

X = []
X.append('''<mujoco model="so101_robonine">
  <!-- GENERADO por tools/build_model.py desde Fusion 360 (Robot_workspace_prueba_gripper).
       No editar a mano: cambia config/mass_config.yaml o el script y regenera. -->
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" impratio="10" noslip_iterations="3"/>
  <default>
    <joint damping="0.08" armature="0.02" frictionloss="0.03"/>
    <position kp="60" kv="2.5"/>
    <default class="col"><geom contype="2" conaffinity="1" group="3" friction="0.7 0.01 0.001" rgba="0.2 0.8 0.2 0.2"/></default>
    <default class="pad"><geom contype="2" conaffinity="1" group="3" friction="1.5 0.05 0.01" condim="6" solref="0.004 1" rgba="0.2 0.4 1 0.4"/></default>
  </default>
  <asset>''')
for nm in allmeshes:
    X.append(f'    <mesh name="{nm}" file="{nm}.stl"/>')
X.append("  </asset>\n  <worldbody>")
X.append(f'    <body name="base" pos="0 0 0">\n      {inertial("L0")}')
X.append(vis("L0", "      ") + col("L0", "      ").rstrip())
X.append(f'''      <body name="shoulder" pos="{f(rel("L1"))}">
        {hinge("shoulder_pan", ax("J_shoulder_pan"), lim("J_shoulder_pan"))}
        {inertial("L1")}''')
X.append(vis("L1", "        ") + col("L1", "        ").rstrip())
X.append(f'''        <body name="upper_arm" pos="{f(rel("L2"))}">
          {hinge("shoulder_lift", ax("J_shoulder_lift"), lim("J_shoulder_lift"))}
          {inertial("L2")}''')
X.append(vis("L2", "          ") + col("L2", "          ").rstrip())
X.append(f'''          <body name="lower_arm" pos="{f(rel("L3"))}">
            {hinge("elbow_flex", ax("J_elbow_flex"), lim("J_elbow_flex"))}
            {inertial("L3")}''')
X.append(vis("L3", "            ") + col("L3", "            ").rstrip())
X.append(f'''            <body name="wrist" pos="{f(rel("L4"))}">
              {hinge("wrist_flex", ax("J_wrist_flex"), lim("J_wrist_flex"))}
              {inertial("L4")}''')
X.append(vis("L4", "              ") + col("L4", "              ").rstrip())
X.append(f'''              <body name="gripper" pos="{f(rel("L5"))}">
                {hinge("wrist_roll", -ax("J_wrist_roll_Robonine"), lim("J_wrist_roll_Robonine"))}
                {inertial("L5")}''')
X.append(vis("L5", "                ") + col("L5", "                ").rstrip())
X.append(f'''                <site name="tcp" pos="{f(tcp_l)}" xyaxes="-1 0 0 0 0 1" size="0.005" rgba="1 0 0 1"/>
                <site name="tip" pos="{f(tip_l)}" xyaxes="-1 0 0 0 0 1" size="0.003" rgba="1 0.5 0 1"/>
                <camera name="wrist_cam" pos="{f(cam_l)}" xyaxes="1 0 0 0 0 1" fovy="70" resolution="640 480"/>
                <body name="pinion" pos="{f(rel("G"))}">
                  <joint name="gripper" type="hinge" axis="{f(gear_ax)}" range="0 {gear_max:.6g}" ref="{gear_max:.6g}" damping="0.02" armature="0.005" frictionloss="0.001"/>
                  {inertial("G")}''')
X.append(vis("G", "                  ").rstrip())
X.append("                </body>")
for lk, sgn in (("F1", -1), ("F2", 1)):
    n = LINK_NAME[lk]
    X.append(f'''                <body name="{n}" pos="{f(rel(lk))}">
                  <joint name="{n}_slide" type="slide" axis="{sgn} 0 0" range="0 {trav:.6g}" ref="{trav:.6g}" damping="1.0" armature="0.002" frictionloss="0.01"/>
                  {inertial(lk)}''')
    X.append(vis(lk, "                  ").rstrip())
    X.append(f'                  <geom type="mesh" mesh="{n}_finger_col" class="col" mass="0"/>')
    X.append(f'                  <geom type="mesh" mesh="{n}_pad_col" class="pad" mass="0"/>')
    X.append("                </body>")
X.append('''              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="gripper" body2="jaw_1"/><exclude body1="gripper" body2="jaw_2"/>
    <exclude body1="gripper" body2="pinion"/><exclude body1="jaw_1" body2="jaw_2"/>
  </contact>''')
X.append(f'''  <equality>
    <!-- cremallera-pinon: cada dedo avanza R*theta (R={R_PITCH*1000:.1f} mm); ambos abren con +theta -->
    <joint joint1="jaw_1_slide" joint2="gripper" polycoef="0 {R_PITCH:.6g} 0 0 0" solref="0.002 1"/>
    <joint joint1="jaw_2_slide" joint2="gripper" polycoef="0 {R_PITCH:.6g} 0 0 0" solref="0.002 1"/>
  </equality>
  <actuator>''')
for n in names:
    lo, hi = lim(jn[n])
    X.append(f'    <position name="act_{n}" joint="{n}" ctrlrange="{lo:.6g} {hi:.6g}" forcerange="-1.9 1.9"/>')
X.append(f'    <position name="act_gripper" joint="gripper" ctrlrange="0 {gear_max:.6g}" kp="10" kv="0.3" forcerange="-0.10 0.10"/>')
X.append("  </actuator>\n  <sensor>")
for n in names + ["gripper"]:
    X.append(f'    <jointpos name="q_{n}" joint="{n}"/>')
for n in names + ["gripper"]:
    X.append(f'    <jointvel name="dq_{n}" joint="{n}"/>')
for n in names + ["gripper"]:
    X.append(f'    <actuatorfrc name="tau_{n}" actuator="act_{n}"/>')
X.append(f'''    <framepos name="tcp_pos" objtype="site" objname="tcp"/>
    <framequat name="tcp_quat" objtype="site" objname="tcp"/>
    <framelinvel name="tcp_vel" objtype="site" objname="tcp"/>
  </sensor>
  <keyframe>
    <key name="fusion_zero" qpos="0 0 0 0 0 {gear_max:.6g} {trav:.6g} {trav:.6g}" ctrl="0 0 0 0 0 {gear_max:.6g}"/>
    <key name="ready" qpos="0 1.5708 -1.5708 0 0 {gear_max:.6g} {trav:.6g} {trav:.6g}" ctrl="0 1.5708 -1.5708 0 0 {gear_max:.6g}"/>
  </keyframe>
</mujoco>''')
(OUT / "so101_robonine.xml").write_text("\n".join(X) + "\n")

# ----------------------------------------------------------------------------- escena ajedrez
sq = P["sq"]["value_cm_or_rad"] * 10  # mm
bx0 = P["T_base_to_board_x"]["value_cm_or_rad"] * 10
by0 = P["T_base_to_board_y"]["value_cm_or_rad"] * 10
files = "abcdefgh"
inst = json.load(open(FE / "piece_instances.json"))
KIND = {"Pieza_Peon": "pawn", "Pieza_Torre": "rook", "Pieza_Alfil": "bishop", "Pieza_Dama": "queen",
        "Pieza_Rey": "king", "Pieza_Caballo": "knight"}
ENVCOL = {"E02_Tablon_Madera": "0.78 0.62 0.42 1", "E03_Tablero": "0.85 0.85 0.8 1",
          "E04_Zonas_Descarte": "0.3 0.5 0.8 1", "E05_Marcadores_ArUco": "0.1 0.1 0.1 1",
          "E09_Tornilleria_Robot": "0.7 0.7 0.7 1"}
S = ['''<mujoco model="so101_chess_scene">
  <include file="so101_robonine.xml"/>
  <statistic center="0 0.2 0.1" extent="0.6"/>
  <visual><global azimuth="150" elevation="-25" offwidth="1280" offheight="960"/><headlight ambient="0.45 0.45 0.45"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.75 0.9" rgb2="0.1 0.1 0.15" width="256" height="256"/>''']
for nm, _ in env_assets:
    S.append(f'    <mesh name="{nm}" file="{nm}.stl"/>')
for k, (nm, cols) in piece_files.items():
    S.append(f'    <mesh name="{nm}" file="{nm}.stl"/>')
    for cn, _ in cols:
        S.append(f'    <mesh name="{cn}" file="{cn}.stl"/>')
S.append('  </asset>\n  <worldbody>\n    <light pos="0 0.2 1.2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>')
S.append('    <geom name="floor" type="plane" pos="0 0 -0.0185" size="1.5 1.5 0.1" contype="1" conaffinity="2" rgba="0.35 0.35 0.38 1"/>')
for nm, link in env_assets:
    S.append(f'    <geom name="{nm}" type="mesh" mesh="{nm}" rgba="{ENVCOL[link]}" contype="1" conaffinity="2" friction="0.9 0.01 0.001"/>')
S.append('    <camera name="overhead" pos="0 0.21 0.36" xyaxes="1 0 0 0 1 0" fovy="55" resolution="640 480"/>')
for it in inst:
    T = np.array(it["T_cm"]).reshape(4, 4)
    pos = T[:3, 3] * 10 * MM
    q = Rot.from_matrix(T[:3, :3]).as_quat()  # x y z w
    qw = [q[3], q[0], q[1], q[2]]
    fi = int(round((pos[0] * 1000 - bx0 - sq / 2) / sq))
    ri = int(round((pos[1] * 1000 - by0 - sq / 2) / sq))
    kind = KIND[it["component"]]
    sqname = f"{files[fi]}{ri + 1}"
    nm, cols = piece_files[it["component"]]
    rgba = "0.95 0.93 0.85 1" if ri < 4 else "0.18 0.18 0.2 1"
    S.append(f'    <body name="piece_{sqname}_{kind}" pos="{f(pos)}" quat="{f(qw)}">\n      <freejoint/>')
    S.append(f'      <geom type="mesh" mesh="{nm}" rgba="{rgba}" contype="0" conaffinity="0" group="2" mass="0"/>')
    for cn, cm in cols:
        S.append(f'      <geom type="mesh" mesh="{cn}" mass="{cm:.5g}" rgba="{rgba}" group="3" contype="1" '
                 f'conaffinity="3" friction="0.8 0.05 0.01" condim="6" solref="0.004 1"/>')
    S.append("    </body>")
S.append("  </worldbody>\n</mujoco>")
(OUT / "scene_chess.xml").write_text("\n".join(S) + "\n")
json.dump({LINK_NAME[k]: dict(mass_kg=v["mass"], com_m=v["com"].tolist(), inertia_kgm2=v["I"].tolist())
           for k, v in links.items()}, open(OUT / "robot_inertials.json", "w"), indent=1)
json.dump(piece_info, open(OUT / "pieces_info.json", "w"), indent=1)
print("OK ->", OUT)
