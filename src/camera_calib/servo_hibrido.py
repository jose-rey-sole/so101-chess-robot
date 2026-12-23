#!/usr/bin/env python3
"""Calibración y medidas PBVS/IBVS para el preagarre del SO-101."""
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "control"), str(ROOT / "camera_calib")]
from chess_board import Board
from localize_platform import load_intrinsics
from so101_kin import load_config
from verificar_fija import centers


def foto(nombre, *, timeout=1.):
    with urlopen(f"http://127.0.0.1:8766/{nombre}_raw.jpg", timeout=timeout) as respuesta:
        jpeg = respuesta.read()
    imagen = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if imagen is None:
        raise RuntimeError(f"Fotograma inválido de {nombre}")
    return imagen, jpeg


def matriz_pose(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = np.ravel(tvec)
    return T


def localizar_tablero(imagen, cfg):
    """Estima cámara→base usando la cuadrícula vacía y la pose métrica del tablero."""
    from jugar import HE, no_vacias, rejilla

    reticula = rejilla(imagen, np.load(HE / "lattice_fija_px.npy"))
    if reticula is None or no_vacias(imagen, reticula):
        raise RuntimeError("La fija necesita las 49 esquinas y el tablero despejado")
    return pose_fija(imagen, reticula, cfg)


def pose_fija(imagen, reticula, cfg):
    """Resuelve la pose métrica a partir de una retícula ya orientada."""
    K, D, tam, _ = load_intrinsics("global")
    if imagen.shape[:2][::-1] != tam:
        raise RuntimeError("La resolución difiere de la calibración de la Redragon")
    board = Board(cfg, cfg["real_robot"]["plays"])
    borde_x = [board.square_center(f + "4")[0] for f in "abcdefgh"]
    borde_y = [board.square_center("d" + str(r))[1] for r in range(8, 0, -1)]
    x, y = np.meshgrid((np.array(borde_x[:-1]) + borde_x[1:]) / 2,
                       (np.array(borde_y[:-1]) + borde_y[1:]) / 2)
    puntos = np.stack([x, y, np.full_like(x, board.top_z)], axis=-1).reshape(-1, 3)
    pix = reticula.reshape(-1, 2)
    ok, r, t = cv2.solvePnP(puntos, pix, K, D)
    if not ok:
        raise RuntimeError("PnP no encontró la pose de la cámara")
    mundo_camara = np.linalg.inv(matriz_pose(r, t))
    reproyectados, _ = cv2.projectPoints(puntos, r, t, K, D)
    rms = float(np.sqrt(np.mean(np.sum((reproyectados.reshape(-1, 2) - pix) ** 2, axis=1))))
    if mundo_camara[2, 3] <= board.top_z or mundo_camara[2, 2] >= 0 or rms > 4:
        raise RuntimeError(f"La pose fija no es válida ({rms:.2f} px RMS)")
    med = mundo_camara[:3, 3] - [x.mean(), y.mean(), board.top_z]
    angulo = float(np.degrees(np.arcsin(-mundo_camara[2, 2])))
    return mundo_camara, {"camara_desde_centro_mm": (med * 1000).tolist(), "angulo_mesa_deg": angulo,
                          "reproyeccion_rms_px": rms}, reticula


class PBVS:
    def __init__(self, calibracion):
        if "marca_tcp" not in calibracion:
            raise RuntimeError("Falta anclar el ArUco de la pinza al TCP")
        self.mundo_camara = np.asarray(calibracion["mundo_camara"], float)
        self.marca_tcp = np.asarray(calibracion["marca_tcp"], float)
        self._anclaje_provisional = calibracion.get('marca_tcp_calibrada') is False
        tam = float(calibracion.get("lado_marca_mm", 25)) / 2000
        self.id = int(calibracion.get("id_marca", 10))
        for T in (self.mundo_camara, self.marca_tcp):
            if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
                    or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
                    or np.linalg.det(T[:3, :3]) < 0):
                raise RuntimeError("Transformación PBVS inválida")
        if not np.isfinite(tam) or tam <= 0 or not 0 <= self.id < 50:
            raise RuntimeError("Identificador o lado de ArUco inválido")
        self.cuadrado = np.array([[-tam, tam, 0], [tam, tam, 0], [tam, -tam, 0], [-tam, -tam, 0]])
        self.K, self.D, self.resolucion, _ = load_intrinsics("global")
        diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parametros = cv2.aruco.DetectorParameters()
        parametros.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(diccionario, parametros)
        self._marca_previa = None
        self._marca_t = 0.
        self.diagnostico = {}

    def seleccionar_pose(self, candidatos, now=None):
        """No devuelve poses antiguas: ambiguedad inicial o saltos => sin medida."""
        now = time.monotonic() if now is None else now
        candidatos = sorted(candidatos, key=lambda c:c[1])
        if not candidatos:
            self.diagnostico = dict(estado='sin_soluciones_validas')
            return None
        previous = self._marca_previa if now-self._marca_t <= .75 else None
        if previous is None:
            if len(candidatos)>1:
                angle = np.degrees(np.arccos(np.clip((np.trace(candidatos[0][0][:3,:3].T@candidatos[1][0][:3,:3])-1)/2,-1,1)))
                if angle>20 and candidatos[1][1]-candidatos[0][1]<.15:
                    self.diagnostico = dict(estado='ambiguo_sin_referencia')
                    return None
            selected = candidatos[0]
        else:
            compatibles=[]
            for pose,error in candidatos:
                angle=np.degrees(np.arccos(np.clip((np.trace(previous[:3,:3].T@pose[:3,:3])-1)/2,-1,1)))
                distance=np.linalg.norm(previous[:3,3]-pose[:3,3])
                if angle<=20 and distance<=.010 and error<=candidatos[0][1]+.3:
                    compatibles.append((pose,error,angle))
            if not compatibles:
                self.diagnostico=dict(estado='salto_pose_rechazado')
                return None
            pose,error,_=min(compatibles,key=lambda c:c[2]);selected=(pose,error)
        pose,error=selected
        self._marca_previa=pose.copy();self._marca_t=now
        self.diagnostico=dict(estado='pose_temporalmente_consistente',reproyeccion_rms_px=float(error),anclaje_tcp_validado=False)
        return pose

    def medir_marca(self, imagen):
        if imagen.shape[:2][::-1] != self.resolucion:
            raise RuntimeError("Resolución fija incompatible con PBVS")
        esquinas, ids, _ = self.detector.detectMarkers(cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY))
        if ids is None or self.id not in ids:
            return None
        pix = esquinas[list(ids.flat).index(self.id)].reshape(4, 2)
        if min(np.linalg.norm(pix - np.roll(pix, 1, axis=0), axis=1)) < 16:
            return None
        ok, rs, ts, _ = cv2.solvePnPGeneric(self.cuadrado, pix, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates=[]
        if ok:
            for r,t in zip(rs,ts):
                pose=matriz_pose(r,t)
                if not np.isfinite(pose).all() or np.min((self.cuadrado@pose[:3,:3].T+pose[:3,3])[:,2])<=0:continue
                uv,_=cv2.projectPoints(self.cuadrado,r,t,self.K,self.D)
                errors=np.linalg.norm(uv.reshape(4,2)-pix,axis=1)
                if errors.max()<=1.5:candidates.append((pose,float(np.sqrt(np.mean(errors**2)))))
        return self.seleccionar_pose(candidates)

    def medir(self, imagen):
        if self._anclaje_provisional:
            raise RuntimeError('PBVS: anclaje marcador-TCP provisional; validar fisicamente antes de corregir el brazo')
        marca = self.medir_marca(imagen)
        return None if marca is None else self.mundo_camara @ marca @ self.marca_tcp


class IBVS:
    """Modelo diferencial de la característica visual en los dos ejes de la pinza."""
    def __init__(self, pieza):
        import centrado
        self.pieza, self.detectar = pieza, centrado.detectar
        self.K, self.D, _, _ = load_intrinsics("wrist")
        modelo = json.loads(centrado.MODELO.read_text())
        radial_todos = json.loads(centrado.MODELO_R.read_text())
        radial = radial_todos.get(pieza)
        self.radial_respaldo = not (radial and radial.get("activo"))
        if self.radial_respaldo:
            radial = radial_todos.get("pawn") or next((v for v in radial_todos.values() if v.get("activo")), None)
        if not radial or not radial.get("activo"):
            raise RuntimeError(f"Falta calibración IBVS radial de {pieza} y no hay respaldo activo")
        self.a, self.b, self.c, self.m = [modelo[k] for k in "abcm"]
        self.z_ref = modelo["alturas_ref_mm"].get(pieza, modelo["alturas_ref_mm"]["pawn"])
        self.sesgo = modelo.get("sesgo_mm", {}).get(pieza, 0.0)
        self.z_min, self.z_max = min(radial["z"]), max(radial["z"])
        grado = min(1, len(radial["z"]) - 1)
        self.k = np.polyfit(radial["z"], radial["k"], grado)
        self.v0 = np.polyfit(radial["z"], radial["v0"], grado)

    def medir(self, imagen, altura_mm, color="N"):
        medida = self.detectar(imagen, color, K=self.K, D=self.D, pieza=self.pieza)
        if medida is None:
            return None
        z_rad = float(np.clip(altura_mm, self.z_min - 5, self.z_max + 5))
        denom = max(1e-4, self.a + self.b * (altura_mm - self.z_ref))
        ku = 1 / denom
        kv = np.polyval(self.k, z_rad)
        referencia = [self.c + (self.m - self.sesgo) * ku, np.polyval(self.v0, z_rad)]
        error_px = np.array([medida["u"], medida["v"]]) - referencia
        return -error_px / [ku, kv] / 1000


class BaseFija:
    """Ajusta la base del peón en el plano métrico, a partir de una sola toma."""
    def __init__(self, carpeta, board):
        self.board = board
        datos = json.loads((carpeta / "calibracion_fija.json").read_text())
        self.T = np.asarray(datos["mundo_camara"], float)
        self.ref = cv2.imread(str(carpeta / "tablero_vacio.png"))
        if self.ref is None:
            raise RuntimeError("No se pudo abrir el tablero vacío de referencia")
        self.K, self.D, _, _ = load_intrinsics("global")
        L = np.asarray(datos["reticula_px"], np.float32)
        self.pixeles, _ = centers(L)
        self.anclas = np.vstack([L[0], L[-1], L[1:-1, 0], L[1:-1, -1]]).reshape(-1, 1, 2)
        self.gris = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY)
        self.reticula = L

    def cenital(self, imagen):
        ancho = round(8 * self.board.sqx * 3000)
        alto = round(8 * self.board.sqy * 3000)
        x, y = np.meshgrid(np.arange(1, 8) * ancho / 8, np.arange(1, 8) * alto / 8)
        destino = np.stack([x, y], axis=-1).reshape(-1, 2)
        puntos = cv2.undistortPoints(self.reticula.reshape(-1, 1, 2), self.K, self.D, P=self.K)
        H, _ = cv2.findHomography(puntos.reshape(-1, 2), destino)
        if H is None:
            raise RuntimeError("No se pudo rectificar el tablero")
        return cv2.warpPerspective(cv2.undistort(imagen, self.K, self.D), H, (ancho, alto))

    def plano(self, pixeles):
        rayos = cv2.undistortPoints(pixeles.reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)
        mundo = np.c_[rayos, np.ones(len(rayos))] @ self.T[:3, :3].T
        camara = self.T[:3, 3]
        escala = (self.board.top_z - camara[2]) / mundo[:, 2]
        return camara[:2] + mundo[:, :2] * escala[:, None]

    def centro_casilla(self, casilla):
        """Proyecta al plano métrico el centro de la casilla de la retícula calibrada."""
        pixel = self.pixeles[(casilla[0], int(casilla[1]))]
        return self.plano(np.asarray([pixel], dtype=float))[0]

    def medir_ficha(self, imagen, casilla, color):
        """Estima XY de la base en el plano del tablero a partir de su arco visible."""
        from medir_destino import fit_circle_ransac

        if imagen.shape != self.ref.shape or color not in ("N", "B"):
            return None
        centro = self.centro_casilla(casilla) * 1000.
        u, v = np.rint(self.pixeles[(casilla[0], int(casilla[1]))]).astype(int)
        x, y = max(0, u - 105), max(0, v - 105)
        roi = np.s_[y:v + 106, x:u + 106]
        actual = imagen[roi]
        fondo = self.ref[roi]
        dif = cv2.absdiff(cv2.GaussianBlur(actual, (5, 5), 0), cv2.GaussianBlur(fondo, (5, 5), 0)).max(axis=2)
        brillo = actual.max(axis=2) if color == "N" else actual.min(axis=2)
        if color == "N":
            especificas = [(brillo < t) & (dif > 16) for t in (95, 115)]
        else:
            especificas = [(brillo > t) & (dif > 22) for t in (85, 115)]
        hacia_camara = self.T[:2, 3] * 1000. - centro
        hacia_camara /= max(np.linalg.norm(hacia_camara), 1e-6)
        medidas = []
        for mascara in (*especificas, dif > 40, dif > 60):
            limpia = cv2.morphologyEx(mascara.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            candidatos = []
            for contorno in contornos:
                if cv2.contourArea(contorno) < 700:
                    continue
                xy = self.plano(contorno[:, 0].astype(float) + [x, y]) * 1000. - centro
                arco = xy[(np.linalg.norm(xy, axis=1) < 19.5) & (xy @ hacia_camara > -2.5)]
                if len(arco) < 28:
                    continue
                ajuste = fit_circle_ransac(arco, 9.5, 14., iters=130, tol=.85)
                if ajuste is None:
                    continue
                base, radio, n, total = ajuste
                if not (9.5 <= radio <= 14. and n >= 25 and n / total >= .57 and np.linalg.norm(base) <= 5.):
                    continue
                puntos = arco[np.abs(np.linalg.norm(arco - base, axis=1) - radio) < 1.]
                if len(puntos) < 25:
                    continue
                angulos = np.sort(np.arctan2(puntos[:, 1] - base[1], puntos[:, 0] - base[0]))
                cobertura = 2 * np.pi - np.diff(np.r_[angulos, angulos[0] + 2 * np.pi]).max()
                if cobertura >= np.radians(95.):
                    candidatos.append(base)
            if len(candidatos) == 1:
                medidas.append(candidatos[0])
        if len(medidas) < 2:
            return None
        medidas = np.asarray(medidas)
        cercanas = np.linalg.norm(medidas[:, None] - medidas[None, :], axis=2) <= 1.
        grupo = cercanas[np.argmax(cercanas.sum(axis=1))]
        if 2 * grupo.sum() <= len(medidas):
            return None
        return (centro + np.median(medidas[grupo], axis=0)) / 1000.

    def medir(self, imagen, casilla):
        from medir_destino import fit_circle_ransac

        if imagen.shape != self.ref.shape:
            return None
        centro = self.board.square_center(casilla)[:2]
        u, v = self.pixeles[(casilla[0], int(casilla[1]))].astype(int)
        h, w = imagen.shape[:2]
        x, y = max(0, u - 115), max(0, v - 115)
        roi = np.s_[y:min(h, v + 116), x:min(w, u + 116)]
        dif = np.max(np.abs(cv2.GaussianBlur(imagen[roi], (5, 5), 0).astype(np.int16)
                           - cv2.GaussianBlur(self.ref[roi], (5, 5), 0).astype(np.int16)), axis=2)
        mascara = cv2.morphologyEx(np.uint8(dif > 30), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hacia_camara = self.T[:2, 3] - centro
        hacia_camara /= max(np.linalg.norm(hacia_camara), 1e-9)
        candidatos = []
        for contorno in contornos:
            if len(contorno) < 30:
                continue
            xy = self.plano(contorno.reshape(-1, 2).astype(np.float32) + [x, y])
            borde = xy[(np.linalg.norm(xy - centro, axis=1) < .020) & ((xy - centro) @ hacia_camara > -.004)]
            if len(borde) < 30:
                continue
            ajuste = fit_circle_ransac(borde * 1000, 10.5, 15.5, iters=120, tol=1.3)
            if ajuste is None:
                continue
            base, radio, n, total = ajuste
            delta = base / 1000 - centro
            inliers = borde[np.abs(np.linalg.norm(borde * 1000 - base, axis=1) - radio) <= 1.3]
            if (n >= 20 and n / total >= .50 and len(inliers) >= 20
                    and np.linalg.norm(np.ptp(inliers, axis=0)) >= .015 and np.linalg.norm(delta) <= .005):
                candidatos.append(delta)
        return candidatos[0] if len(candidatos) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imagen", type=Path, help="foto del tablero vacío")
    ap.add_argument("--salida", type=Path, help="carpeta para diagnóstico y matriz de cámara")
    ap.add_argument("--anclar", type=Path, help="ancla el ArUco visible al TCP actual, sin mover el robot")
    ap.add_argument("--id-marca", type=int, default=10)
    ap.add_argument("--lado-marca-mm", type=float, default=25)
    a = ap.parse_args()
    if a.anclar:
        if not 0 <= a.id_marca < 50 or not np.isfinite(a.lado_marca_mm) or a.lado_marca_mm <= 0:
            ap.error("identificador o tamaño de ArUco inválido")
        from mirror_raw_readonly import ARM, CAL, IDS, to_model
        from random_squares import Driver
        from so101_kin import SO101Kin

        cfg = load_config()
        datos = json.loads(a.anclar.read_text())
        datos.update(id_marca=a.id_marca, lado_marca_mm=a.lado_marca_mm, marca_tcp=np.eye(4).tolist())
        pbvs = PBVS(datos)
        bus = Driver(cfg["real_robot"]["port"])
        try:
            primera = {n: bus.r2(IDS[n], 56) for n in (*ARM, "gripper")}
            marca = pbvs.medir_marca(foto("fixed")[0])
            segunda = {n: bus.r2(IDS[n], 56) for n in primera}
        finally:
            bus.close()
        if marca is None:
            ap.error(f"La fija no tiene una lectura válida del ArUco {a.id_marca}")
        if any(primera[n] is None or segunda[n] is None or abs(primera[n] - segunda[n]) > 2 for n in primera):
            ap.error("El TCP se movió durante el anclaje o los encoders no respondieron")
        q = to_model(segunda, cfg, json.loads(CAL.read_text()))[:5]
        p, R = SO101Kin(cfg=cfg).fk(q)
        mundo_tcp = np.eye(4)
        mundo_tcp[:3, :3], mundo_tcp[:3, 3] = R, p
        datos["marca_tcp"] = (np.linalg.inv(pbvs.mundo_camara @ marca) @ mundo_tcp).tolist()
        a.anclar.write_text(json.dumps(datos, indent=2) + "\n")
        print(f"ArUco {a.id_marca} anclado al TCP en {(p * 1000).round(1)} mm")
        return
    imagen = cv2.imread(str(a.imagen)) if a.imagen else foto("fixed")[0]
    if imagen is None:
        ap.error("no pude abrir la imagen")
    cfg = load_config()
    T, resumen, L = localizar_tablero(imagen, cfg)
    if a.salida:
        a.salida.mkdir(parents=True, exist_ok=True)
        (a.salida / "calibracion_fija.json").write_text(json.dumps({**resumen, "mundo_camara": T.tolist(),
                                                                  "reticula_px": L.tolist()}, indent=2) + "\n")
        cv2.imwrite(str(a.salida / "tablero_vacio.png"), imagen)
        fija = BaseFija(a.salida, Board(cfg, cfg["real_robot"]["plays"]))
        cv2.imwrite(str(a.salida / "cenital.png"), fija.cenital(imagen))
        puntos, _ = centers(L)
        for casilla in (("a", 1), ("a", 8), ("h", 1), ("h", 8), ("d", 5)):
            u, v = np.rint(puntos[casilla]).astype(int)
            cv2.drawMarker(imagen, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 25, 2)
            cv2.putText(imagen, f"{casilla[0]}{casilla[1]}", (u + 9, v - 8), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 255), 2)
        cv2.imwrite(str(a.salida / "redragon.jpg"), imagen)
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()
