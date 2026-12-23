"""Ganancias de ensayo: bloqueo intacto, respaldo previo y restauracion verificada."""
from pathlib import Path
REG={'P':21,'D':22,'I':23}
DEFAULT_PROFILE=Path(__file__).resolve().parents[1]/'reports/precision/tuning/g_piezas.json'

class GananciasTemporales:
    def __init__(self,bus,ids,profile):
        self.bus=bus;self.original={};self.profile=profile;self.ids=ids
        for name,g in profile.items():
            if name not in ids or name=='gripper' or set(g)!=set(REG):raise ValueError('Perfil de ganancias invalido')
            if not 16<=g['P']<=32 or g['D']!=32 or g['I'] not in (0,1):raise ValueError('Fuera de perfiles historicos P16..32 D32 I0..1')
            sid=ids[name]
            if bus.r1(sid,55)!=1:raise RuntimeError('Bloqueo distinto de 1; no escribo')
            for key,reg in REG.items():
                value=bus.r1(sid,reg)
                if value is None:raise RuntimeError('Ganancia original ilegible')
                self.original[sid,reg]=value

    def apply(self):
        try:
            for name,g in self.profile.items():
                sid=self.ids[name]
                for key,reg in REG.items():
                    self.bus.w1(sid,reg,g[key])
                    if self.bus.r1(sid,reg)!=g[key]:raise RuntimeError(f'Ganancia no aplicada: {name} {key}')
        except BaseException:
            self.restore()
            raise

    def restore(self):
        errors=[]
        for (sid,reg),value in self.original.items():
            try:
                self.bus.w1(sid,reg,value)
                if self.bus.r1(sid,reg)!=value:raise RuntimeError('lectura no coincide')
            except Exception as error:errors.append(f'ID{sid} registro{reg}: {error}')
        if errors:raise RuntimeError('No pude restaurar ganancias: '+'; '.join(errors))
