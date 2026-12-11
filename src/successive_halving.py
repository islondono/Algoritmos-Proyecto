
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

def eliminar(ev, configs, n, n0, semilla):
    rng = random.Random(semilla)
    vivos = list(range(len(configs)))
    trazas = []
    finalistas = []

    for r, candidatos, preguntas in plan_rondas(len(configs), n, n0):
        puntajes = []
        for idx in vivos:
            mascara = configs[idx][1]
            aciertos = sum(ev.f(mascara, i) for i in range(preguntas))
            puntajes.append(aciertos / preguntas)

        desempate = [rng.random() for _ in vivos]
        orden = sorted(range(len(vivos)),
                       key=lambda j: (-puntajes[j], desempate[j]))

        quedan = 2 if candidatos == 2 else ceil(candidatos / 2)

        trazas.append({"r": r, "candidatos": candidatos,
                       "preguntas": preguntas,
                       "costo": candidatos * preguntas,
                       "mejor_acc": puntajes[orden[0]]})

        if candidatos == 2:
            finalistas = [
                (configs[vivos[j]][0], configs[vivos[j]][1],
                 puntajes[orden[j]])
                for j in orden[:2]
            ]

        vivos = [vivos[j] for j in orden[:quedan]]

    return finalistas, trazas

def mejorar(ev, config, cobertura):
    config = list(config)
    mejoras = 0

    while True:
        mascara = 0
        for cat, opcion in enumerate(config):
            mascara |= cobertura[cat][opcion]

        acc = sum(ev.f(mascara, i) for i in range(100)) / 100
        mejor = config[:]
        mejor_acc = acc

        for cat in range(len(K)):
            for opcion in range(K[cat]):
                if opcion == config[cat]:
                    continue

                prueba = config[:]
                prueba[cat] = opcion

                nueva_mascara = 0
                for c, op in enumerate(prueba):
                    nueva_mascara |= cobertura[c][op]

                nueva_acc = sum(
                    ev.f(nueva_mascara, i) for i in range(100)
                ) / 100

                if nueva_acc > mejor_acc:
                    mejor = prueba
                    mejor_acc = nueva_acc

        if mejor_acc == acc:
            break

        config = mejor
        mejoras += 1

    mascara = 0
    for cat, opcion in enumerate(config):
        mascara |= cobertura[cat][opcion]

    return tuple(config), mascara, mejor_acc, mejoras

def successive_halving(ev, configs, n, cobertura,
                       n0=N0, semilla=SEMILLA_DESEMPATE):

    mitad = len(configs) // 2

    f1, r1 = eliminar(ev, configs[:mitad], n, n0, semilla)
    f2, r2 = eliminar(ev, configs[mitad:], n, n0, semilla + 1)

    ganador1 = max(f1, key=lambda x: x[2])
    ganador2 = max(f2, key=lambda x: x[2])

    if ganador1[2] >= ganador2[2]:
        ganador = ganador1
        grupo = 1
    else:
        ganador = ganador2
        grupo = 2

    config, mascara, acc, mejoras = mejorar(
        ev, ganador[0], cobertura
    )

    return {
        "config": config,
        "mascara": mascara,
        "acc": acc,
        "grupo_ganador": grupo,
        "iteraciones_mejora": mejoras,
        "rondas": r1 + r2,
        "rondas_lista_1": r1,
        "rondas_lista_2": r2,
        "finalistas_lista_1": f1,
        "finalistas_lista_2": f2
    }
