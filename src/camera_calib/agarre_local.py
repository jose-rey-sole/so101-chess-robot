"""IBVS local de agarre: Jacobiano medido a la altura, apertura y orientacion reales."""
import json
import time
from pathlib import Path
import numpy as np

MODELO = Path(__file__).resolve().parents[1] / 'reports/centrado/agarre_local.json'


def base_local(p):
    r = np.asarray(p[:2], float).copy()
    if np.linalg.norm(r) < .05:
        raise RuntimeError('Agarre local: radio demasiado pequeno')
    r /= np.linalg.norm(r)
    return np.array([[r[1], r[0], 0], [-r[0], r[1], 0], [0, 0, 1.]])


def ajustar(samples, reference, piece, color):
    """samples: desplazamiento REAL local en mm y centroide sin distorsion en px."""
    if not reference.get("operator_validated"):
        raise ValueError("La referencia de agarre debe estar validada antes de calibrar")
    xy = np.array([s['xy_mm'] for s in samples], float)
    uv = np.array([s['uv'] for s in samples], float)
    if xy.shape != (len(samples), 2) or uv.shape != xy.shape or len(samples) < 5:
        raise ValueError('Se requieren al menos cinco muestras de dos ejes')
    if not np.isfinite(xy).all() or not np.isfinite(uv).all():
        raise ValueError('Muestras no finitas')
    if np.linalg.matrix_rank(xy) < 2 or np.min(np.ptp(xy, axis=0)) < 1.5:
        raise ValueError('Falta recorrido independiente en ambos ejes')
    duv = uv - np.array(reference['uv'])
    jt, _, _, _ = np.linalg.lstsq(xy, duv, rcond=None)
    J = jt.T
    if np.linalg.cond(J) > 15 or np.min(np.linalg.svd(J, compute_uv=False)) < .5:
        raise ValueError('Jacobiano visual singular o poco sensible')
    errors = (duv - xy @ jt) @ np.linalg.inv(J).T
    residual = float(np.linalg.norm(errors, axis=1).max())
    if residual > .6:
        raise ValueError(f'Calibracion inconsistente: residuo {residual:.2f} mm')
    return dict(version=1, piece=piece, color=color, reference=reference,
                J_px_per_mm=J.tolist(), residual_max_mm=residual, samples=samples)


class LocalIBVS:
    def __init__(self, model, piece, color):
        if model.get('invalidated_reason'):
            raise RuntimeError('Agarre local: recalibracion pendiente: '+model['invalidated_reason'])
        if model['version'] not in (1,2) or model['piece'] != piece or model['color'] != color:
            raise RuntimeError('Agarre local: falta calibracion de esta pieza/color')
        if not model["reference"].get("operator_validated"):
            raise RuntimeError("Agarre local: referencia no validada")
        self.model = model
        self.ref = model['reference']
        self.J = np.array(model['J_px_per_mm'], float)
        if not np.isfinite(self.J).all() or np.linalg.cond(self.J) > 15:
            raise RuntimeError('Agarre local: Jacobiano invalido')
        self.previous = None

    def validate_pose(self, p, R, gripper_raw):
        if self.model['version']==2 and not self.model['z_range_mm'][0]<=p[2]*1000<=self.model['z_range_mm'][1]:
            raise RuntimeError('Agarre local: altura fuera del rango XYZ medido')
        if self.model['version']==1 and abs(p[2] * 1000 - self.ref['z_mm']) > 2.0:
            raise RuntimeError('Agarre local: altura fuera de calibracion (+/-2 mm)')
        if abs(gripper_raw - self.ref['gripper_raw']) > 20:
            raise RuntimeError('Agarre local: apertura distinta de la calibrada')
        local = base_local(p).T @ R
        angle = np.arccos(np.clip((np.trace(np.array(self.ref['R_local']).T @ local)-1)/2, -1, 1))
        if angle > np.radians(3):
            raise RuntimeError('Agarre local: orientacion fuera de calibracion (+/-3 grados)')

    def error_mm(self, measurement, xy_mm, *, z_mm=None):
        if measurement is None:
            raise RuntimeError('Agarre local: no veo la pieza; no cierro')
        uv = np.array([measurement['u'], measurement['v']], float)
        Jz=np.asarray(self.model.get('J_z_px_per_mm',[0.,0.]),float)
        if self.model['version']==2:
            z_mm=measurement.get('height_mm') if z_mm is None else z_mm
            if z_mm is None or not np.isfinite(z_mm) or not self.model['z_range_mm'][0]<=z_mm<=self.model['z_range_mm'][1]:
                raise RuntimeError('Agarre local: altura ausente o fuera del modelo visual 3D')
        else:z_mm=self.ref['z_mm']
        if not np.isfinite(uv).all() or not .65 <= measurement['area'] / self.ref['area'] <= 1.5:
            raise RuntimeError('Agarre local: deteccion incompatible con la referencia')
        if self.previous is not None:
            prev_uv, prev_xy, prev_z = self.previous
            predicted = prev_uv + self.J @ (np.asarray(xy_mm)-prev_xy)+Jz*(z_mm-prev_z)
            if np.linalg.norm(uv-predicted) > 20:
                raise RuntimeError('Agarre local: salto visual inconsistente; no cierro')
        self.previous = (uv, np.asarray(xy_mm).copy(),z_mm)
        return -np.linalg.solve(self.J, uv-np.asarray(self.ref['uv'])-Jz*(z_mm-self.ref['z_mm']))


def ajustar_con_altura(samples,reference,piece,color):
    """Modelo diferencial 2x3; exige excitacion independiente y validacion dejando una muestra fuera."""
    if not reference.get('operator_validated'):raise ValueError('Referencia no validada')
    xyz=np.asarray([s['xyz_mm'] for s in samples],float);uv=np.asarray([s['uv'] for s in samples],float)
    if len(samples)<9 or xyz.shape!=(len(samples),3) or uv.shape!=(len(samples),2):raise ValueError('Faltan muestras XYZ independientes')
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():raise ValueError('Muestras no finitas')
    if np.any(np.ptp(xyz,axis=0)<1.5) or np.linalg.matrix_rank(xyz)<3 or np.linalg.cond(xyz)>15:raise ValueError('Excitacion XYZ insuficiente o acoplada')
    duv=uv-np.asarray(reference['uv']);jt=np.linalg.lstsq(xyz,duv,rcond=None)[0];J=jt.T;Jxy=J[:,:2]
    if np.linalg.cond(Jxy)>15 or np.linalg.svd(Jxy,compute_uv=False)[-1]<.5:raise ValueError('Jacobiano XY singular')
    residual=float(np.linalg.norm((duv-xyz@jt)@np.linalg.inv(Jxy).T,axis=1).max())
    heldout=[]
    for i in range(len(samples)):
        mask=np.arange(len(samples))!=i
        if np.linalg.matrix_rank(xyz[mask])<3:raise ValueError('No hay redundancia para validar XYZ')
        fit=np.linalg.lstsq(xyz[mask],duv[mask],rcond=None)[0]
        heldout.append(float(np.linalg.norm(np.linalg.solve(Jxy,duv[i]-xyz[i]@fit))))
    if residual>.6 or max(heldout)>.8:raise ValueError('Modelo XYZ inconsistente al validar muestras independientes')
    return dict(version=2,piece=piece,color=color,reference=reference,J_px_per_mm=Jxy.tolist(),J_z_px_per_mm=J[:,2].tolist(),
        z_range_mm=(reference['z_mm']+np.array([xyz[:,2].min(),xyz[:,2].max()])).tolist(),residual_max_mm=residual,heldout_max_mm=max(heldout),samples=samples)


def ajustar_derivadas_altura(samples,reference,piece,color):
    """Ajusta derivadas con intercepto libre; no convierte el origen observado en centro validado."""
    xyz=np.asarray([s['xyz_mm'] for s in samples],float);uv=np.asarray([s['uv'] for s in samples],float)
    if len(samples)<9 or xyz.shape!=(len(samples),3) or uv.shape!=(len(samples),2):raise ValueError('Faltan muestras XYZ')
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():raise ValueError('Datos no finitos')
    centered=xyz-xyz.mean(axis=0)
    if np.any(np.ptp(xyz,axis=0)<1.5) or np.linalg.matrix_rank(centered)<3 or np.linalg.cond(centered)>15:raise ValueError('Excitacion XYZ insuficiente o acoplada')
    design=np.column_stack([xyz,np.ones(len(xyz))]);fit=np.linalg.lstsq(design,uv,rcond=None)[0];J=fit[:3].T;Jxy=J[:,:2]
    if np.linalg.cond(Jxy)>15 or np.linalg.svd(Jxy,compute_uv=False)[-1]<.5:raise ValueError('Jacobiano XY singular')
    residual=float(np.linalg.norm((uv-design@fit)@np.linalg.inv(Jxy).T,axis=1).max());heldout=[]
    for i in range(len(samples)):
        mask=np.arange(len(samples))!=i
        if np.linalg.matrix_rank(design[mask])<4:raise ValueError('Falta redundancia de poses XYZ')
        train=np.linalg.lstsq(design[mask],uv[mask],rcond=None)[0]
        heldout.append(float(np.linalg.norm(np.linalg.solve(Jxy,uv[i]-design[i]@train))))
    if residual>.6 or max(heldout)>.8:raise ValueError(f'Derivadas inconsistentes: ajuste {residual:.2f} mm; pose excluida {max(heldout):.2f} mm')
    ref={**reference,'operator_validated':False,'uv':fit[3].tolist()}
    return dict(version=2,piece=piece,color=color,reference=ref,J_px_per_mm=Jxy.tolist(),J_z_px_per_mm=J[:,2].tolist(),
        z_range_mm=(reference['z_mm']+np.array([xyz[:,2].min(),xyz[:,2].max()])).tolist(),residual_max_mm=residual,
        heldout_max_mm=max(heldout),samples=samples,estado='derivadas medidas; centro fisico pendiente, no activar')


def centrar(model, observe, move, log, tolerance_mm=1., max_steps=10, timeout_s=20.):
    """Callbacks de IO: exige tres medidas frescas, pasos <=1 mm y recorrido <=6 mm."""
    start = time.monotonic()
    stable = steps = 0
    distance = 0.
    while time.monotonic()-start < timeout_s:
        measurement, xy_mm = observe()
        error = model.error_mm(measurement, xy_mm)
        norm = float(np.linalg.norm(error))
        log(dict(error_mm=error.tolist(), norm_mm=norm, corrections=steps, travel_mm=distance))
        if norm > 6.:
            raise RuntimeError('Agarre local: error >6 mm; revisar aproximacion antes de cerrar')
        if norm <= tolerance_mm:
            stable += 1
            if stable >= 3:
                return dict(corrections=steps, error_mm=norm, travel_mm=distance)
            continue
        stable = 0
        if steps >= max_steps:
            raise RuntimeError('Agarre local: no converge; pinza abierta')
        delta = error * min(.6, 1./norm)
        distance += float(np.linalg.norm(delta))
        if distance > 6.:
            raise RuntimeError('Agarre local: recorrido acumulado >6 mm; pinza abierta')
        move(delta)
        steps += 1
    raise RuntimeError('Agarre local: tiempo agotado; pinza abierta')


class TemplateFeature:
    """Sigue textura de la misma pieza; evita fusiones de siluetas con piezas vecinas."""
    def __init__(self, reference, K, D):
        import cv2
        self.cv2 = cv2
        self.ref = reference
        self.K, self.D = K, D
        self.patch = np.array(reference['patch_gray'], np.uint8)
        self.shift = np.zeros(2)
        self.hh, self.hw = 100, 130
        if self.patch.shape != (2*self.hh, 2*self.hw) or self.patch.std() < 3:
            raise RuntimeError('Referencia visual sin textura suficiente')

    @classmethod
    def create(cls, image, measurement, K, D):
        import cv2
        gray = cv2.cvtColor(cv2.undistort(image, K, D), cv2.COLOR_BGR2GRAY)
        cx, cy = np.rint([measurement['u'], measurement['v']+17]).astype(int)
        patch = gray[cy-100:cy+100, cx-130:cx+130]
        ref = dict(uv=[float(cx), float(cy)], area=measurement['area'], patch_gray=patch.tolist())
        return ref, cls(ref, K, D)

    def measure(self, image):
        cv2 = self.cv2
        gray = cv2.cvtColor(cv2.undistort(image, self.K, self.D), cv2.COLOR_BGR2GRAY)
        cx, cy = np.rint(np.array(self.ref['uv'])+self.shift).astype(int)
        x0, y0 = max(0,cx-self.hw-35), max(0,cy-self.hh-35)
        roi = gray[y0:min(gray.shape[0],cy+self.hh+35), x0:min(gray.shape[1],cx+self.hw+35)]
        if roi.shape[0]<2*self.hh or roi.shape[1]<2*self.hw:
            raise RuntimeError('Region de seguimiento fuera de imagen')
        scores = cv2.matchTemplate(roi, self.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(scores)
        if not np.isfinite(score) or score < .80:
            raise RuntimeError(f'No puedo seguir la misma pieza: correlacion {score:.2f}')
        x, y = loc
        # Maximo subpixel parabólico para medir desplazamientos menores a un pixel.
        def sub(a,b,c):
            den=a-2*b+c
            return float(np.clip(.5*(a-c)/den,-.5,.5)) if abs(den)>1e-8 else 0.
        dx = sub(scores[y,x-1],scores[y,x],scores[y,x+1]) if 0<x<scores.shape[1]-1 else 0.
        dy = sub(scores[y-1,x],scores[y,x],scores[y+1,x]) if 0<y<scores.shape[0]-1 else 0.
        if x in (0,scores.shape[1]-1) or y in (0,scores.shape[0]-1):
            raise RuntimeError('Desplazamiento visual fuera de ventana local')
        uv=np.array([x0+x+self.hw+dx,y0+y+self.hh+dy])
        self.shift=uv-np.array(self.ref['uv'])
        return dict(u=float(uv[0]),v=float(uv[1]),area=self.ref['area'],score=float(score))
