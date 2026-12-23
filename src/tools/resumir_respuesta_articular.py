"""Resumen offline de pulsos. Pose PnP relativa de marca, sin asumir TCP validado."""
import argparse,json
from pathlib import Path
import numpy as np

def summarize(folder):
    rows=json.loads((folder/'muestras.json').read_text());result={}
    for joint in ('shoulder_lift','elbow_flex'):
        stages=list(dict.fromkeys(r['stage'] for r in rows if r['stage'].startswith(joint+'_')))
        if not stages:continue
        baseline=None;camera_baseline=None;values={}
        for stage in stages:
            group=[r for r in rows if r['stage']==stage]
            tail=[r for r in group if r['t']>=group[-1]['t']-1.]
            raw=float(np.median([r['raw'][joint] for r in tail]))
            camera=[r['camera']['marca_en_camara_mm'] for r in tail if r.get('camera') and 'marca_en_camara_mm' in r['camera']]
            if baseline is None:
                baseline=raw
                if camera:camera_baseline=np.median(camera,axis=0)
            delta=raw-baseline
            t50=next((r['t']-group[0]['t'] for r in group if abs(delta)>=1 and (r['raw'][joint]-baseline)*np.sign(delta)>=abs(delta)*.5),None)
            values[stage]=dict(raw_mediana=raw,delta_raw=delta,delta_deg=delta*360/4096,t50_observado_s=t50,
                camera_validas=len(camera),marca_delta_camara_mm=(np.median(camera,axis=0)-camera_baseline).tolist() if camera and camera_baseline is not None else None,
                marca_rango_camara_mm=np.ptp(camera,axis=0).tolist() if camera else None)
        result[joint]=values
    repetition={}
    for joint,stages in result.items():
        trials=[]
        for i in range(3):
            pre=stages.get(f'{joint}_pre_{i}');end=stages.get(f'{joint}_fin_{i}')
            if pre is None or end is None:continue
            signed_change=end['raw_mediana']-pre['raw_mediana']
            expected=-1 if joint=='shoulder_lift' else 1
            trials.append(dict(trial=i,pre_raw=pre['raw_mediana'],end_raw=end['raw_mediana'],change_raw=signed_change,moved_in_expected_direction=bool(expected*signed_change>=2)))
        if trials:
            spread=float(np.ptp([v['end_raw'] for v in trials]))
            repetition[joint]=dict(trials=trials,endpoint_spread_raw=spread,endpoint_spread_deg=spread*360/4096,
                valid_excursions=bool(len(trials)==3 and all(v['moved_in_expected_direction'] for v in trials)))
    (folder/'resumen.json').write_text(json.dumps(result,indent=2))
    if repetition:(folder/'repetibilidad.json').write_text(json.dumps(repetition,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);args=parser.parse_args()
    for joint,stages in summarize(args.folder).items():
        for stage,r in stages.items():print(stage,'delta raw:',r['delta_raw'],'delta deg:',round(r['delta_deg'],3),'t50:',r['t50_observado_s'],'muestras camara:',r['camera_validas'])
