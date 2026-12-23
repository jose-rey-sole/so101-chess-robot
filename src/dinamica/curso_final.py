#!/usr/bin/env python3
"""Reajusta con mas plantas y castigo del peor caso, y compara TODO (curso completo y controladores previos) en las mismas plantas. NO toca el robot."""
import json
from multiprocessing import Pool

import numpy as np

import curso as K
import curso_sim as S


def main():
    S.iniciar()
    R = json.loads((K.AQUI / "curso_sim.json").read_text())
    G = R["ganancias"]
    prev = json.loads((K.AQUI / "controladores_sim.json").read_text())["ganancias"]
    ajuste = [S.planta(s, c) for s, c in ((1, 0.0), (2, 0.14), (3, 0.0), (4, 0.17), (5, 0.07), (6, 0.12))]
    rng = np.random.default_rng(11)
    N = 56
    with Pool(28, initializer=S.iniciar) as pool:
        for tipo in ("tc", "slotine", "smc_sgn", "smc_sat", "rid", "imp"):
            esp = S.ESPACIOS[tipo]
            # el mejor anterior y vecinos suyos, mas candidatos nuevos
            base = G[f"{tipo}|hibrido"]
            cand = [base] + [{k: float(np.clip(v * np.exp(rng.normal(0, 0.35)), *esp[k])) for k, v in base.items()} for _ in range(N // 2)]
            cand += [{k: float(rng.uniform(*lim)) for k, lim in esp.items()} for _ in range(N - len(cand))]
            res = pool.map(S.simular, [(tipo, "hibrido", c, p) for c in cand for p in ajuste], chunksize=1)
            notas = []
            for i in range(len(cand)):
                par = res[i * len(ajuste):(i + 1) * len(ajuste)]
                ll = np.concatenate([S.metricas(e)[0] for e, _ in par]); mv = np.concatenate([S.metricas(e)[1] for e, _ in par])
                notas.append(np.percentile(ll, 98) + 0.4 * np.percentile(mv, 98) + 0.25 * ll.max() + 0.15 * mv.max() + 8 * max(h for _, h in par))
            G[f"{tipo}|hibrido"] = cand[int(np.argmin(notas))]
            print(f"  reajustado {tipo:8s} " + " ".join(f"{k}={v:.3g}" for k, v in G[f"{tipo}|hibrido"].items()), flush=True)
        filas = [("Cinematica inversa sola", "ik", "anterior", {}), ("ANTERIOR din. inversa precalculada+PID", "dinv", "anterior", prev["dinv"]),
                 ("ANTERIOR suave A (en el robot)", "suaveA", "anterior", prev["suaveA"]), ("ANTERIOR adaptativo reducido", "adapt", "anterior", prev["adapt"])]
        filas += [(S.NOMBRES[t], t, "hibrido", G[f"{t}|hibrido"]) for t in ("pdg", "tc", "slotine", "smc_sgn", "smc_sat", "rid", "imp")]
        salida = {}
        for etiqueta, cargas in (("SIN carga", [0.0] * 24), ("CON 106 a 173 g desconocidos", list(np.linspace(0.106, 0.173, 24)))):
            pruebas = [S.planta(500 + i, c) for i, c in enumerate(cargas)]
            print(f"\n{etiqueta}: las MISMAS 24 plantas nuevas para todos (mm)")
            print(f"{'controlador':42s} {'LLEGAR media':>12s} {'max':>6s} | {'MOVIENDOSE p95':>14s} {'max':>6s} | inestables")
            for nombre, tipo, modo, g in filas:
                res = pool.map(S.simular, [(tipo, modo, g, p) for p in pruebas], chunksize=1)
                ll = np.concatenate([S.metricas(e)[0] for e, _ in res]); mv = np.concatenate([S.metricas(e)[1] for e, _ in res])
                inest = sum(1 for e, _ in res if S.metricas(e)[1].max() > 20 and tipo != "ik")
                salida[f"{etiqueta}|{nombre}"] = dict(llegada_media=float(ll.mean()), llegada_max=float(ll.max()), mov_p95=float(np.percentile(mv, 95)), mov_max=float(mv.max()), inestables=inest)
                print(f"{nombre:42s} {ll.mean():12.2f} {ll.max():6.1f} | {np.percentile(mv, 95):14.2f} {mv.max():6.1f} | {inest}/24", flush=True)
    (K.AQUI / "curso_final.json").write_text(json.dumps(dict(ganancias=G, resultados=salida), indent=1))


if __name__ == "__main__":
    main()
