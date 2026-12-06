import random
from itertools import product
from math import ceil

from instancias import K

N0 = 2
SEMILLA_DESEMPATE = 0

def construir_configuraciones(cobertura):
    configs = []
    for combo in product(*[range(k) for k in K]):
        mascara = 0
        for cat, opcion in enumerate(combo):
            mascara |= cobertura[cat][opcion]
        configs.append((combo, mascara))
    return configs

def plan_rondas(c_total, n, n0=N0):
    rondas = []
    candidatos, r = c_total, 0
    while candidatos > 1:
        rondas.append((r, candidatos, min(n0 * 2 ** r, n)))
        candidatos = ceil(candidatos / 2)
        r += 1
    return rondas

def costo_teorico(c_total, n, n0=N0):
    return sum(c * q for _, c, q in plan_rondas(c_total, n, n0))

def successive_halving(ev, configs, n, n0=N0, semilla=SEMILLA_DESEMPATE):
    rng = random.Random(semilla)
    vivos = list(range(len(configs)))
    trazas = []
    acc_ganadora = None

    for r, candidatos, preguntas in plan_rondas(len(configs), n, n0):
        assert len(vivos) == candidatos
        puntajes = []
        for idx in vivos:
            mascara = configs[idx][1]
            aciertos = sum(ev.f(mascara, i) for i in range(preguntas))
            puntajes.append(aciertos / preguntas)

        desempate = [rng.random() for _ in vivos]
        orden = sorted(range(len(vivos)),
                       key=lambda j: (-puntajes[j], desempate[j]))
        quedan = ceil(candidatos / 2)
        trazas.append({"r": r, "candidatos": candidatos,
                       "preguntas": preguntas,
                       "costo": candidatos * preguntas,
                       "mejor_acc": puntajes[orden[0]]})
        acc_ganadora = puntajes[orden[0]]
        vivos = [vivos[j] for j in orden[:quedan]]

    return {"config": configs[vivos[0]][0], "acc": acc_ganadora,
            "rondas": trazas}
