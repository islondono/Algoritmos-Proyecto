import random
from itertools import product
from math import ceil

from instancias import K

N0 = 2
SEMILLA_DESEMPATE = 0
N_INSTANCIAS_MEJORA = 100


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


def evaluar(mascara, ev, cantidad=N_INSTANCIAS_MEJORA, cache=None):
    if cache is not None and mascara in cache:
        return cache[mascara]

    aciertos = sum(ev.f(mascara, i) for i in range(cantidad))
    acc = aciertos / cantidad

    if cache is not None:
        cache[mascara] = acc

    return acc


def eliminar_lista(ev, configs, n, n0=N0, semilla=SEMILLA_DESEMPATE):
    rng = random.Random(semilla)

    vivos = list(range(len(configs)))
    trazas = []
    finalistas = []

    for r, candidatos, preguntas in plan_rondas(len(configs), n, n0):

        assert len(vivos) == candidatos

        puntajes = []

        for idx in vivos:
            mascara = configs[idx][1]
            aciertos = sum(ev.f(mascara, i) for i in range(preguntas))
            puntajes.append(aciertos / preguntas)

        desempate = [rng.random() for _ in vivos]

        orden = sorted(
            range(len(vivos)),
            key=lambda j: (-puntajes[j], desempate[j])
        )

        quedan = 2 if candidatos == 2 else ceil(candidatos / 2)

        trazas.append({
            "r": r,
            "candidatos": candidatos,
            "preguntas": preguntas,
            "costo": candidatos * preguntas,
            "mejor_acc": puntajes[orden[0]],
            "conservadas": quedan
        })

        vivos = [vivos[j] for j in orden[:quedan]]

        if candidatos == 2:
            for j in range(2):
                idx = vivos[j]

                finalistas.append({
                    "config": configs[idx][0],
                    "mascara": configs[idx][1],
                    "acc": puntajes[orden[j]]
                })

    ganador = max(finalistas, key=lambda x: x["acc"])

    return {
        "config": ganador["config"],
        "mascara": ganador["mascara"],
        "acc": ganador["acc"],
        "finalistas": finalistas,
        "rondas": trazas
    }


def mejorar_configuracion(ev, config, cobertura, cantidad=N_INSTANCIAS_MEJORA):

    actual = tuple(config)
    cache = {}

    mascara_actual = 0

    for cat, opcion in enumerate(actual):
        mascara_actual |= cobertura[cat][opcion]

    acc_actual = evaluar(mascara_actual, ev, cantidad, cache)

    mejoras = []

    while True:
        mejor_config = None
        mejor_mascara = None
        mejor_acc = acc_actual

        for cat in range(len(K)):

            for opcion in range(K[cat]):

                if opcion == actual[cat]:
                    continue

                candidato = list(actual)
                candidato[cat] = opcion
                candidato = tuple(candidato)

                mascara = 0

                for c, op in enumerate(candidato):
                    mascara |= cobertura[c][op]

                acc = evaluar(mascara, ev, cantidad, cache)

                if acc > mejor_acc:
                    mejor_acc = acc
                    mejor_config = candidato
                    mejor_mascara = mascara

        if mejor_config is None:
            break

        mejoras.append({
            "config_anterior": actual,
            "config_nueva": mejor_config,
            "acc_anterior": acc_actual,
            "acc_nueva": mejor_acc
        })

        actual = mejor_config
        mascara_actual = mejor_mascara
        acc_actual = mejor_acc

    return {
        "config": actual,
        "mascara": mascara_actual,
        "acc": acc_actual,
        "mejoras": mejoras,
        "iteraciones": len(mejoras)
    }


def successive_halving(ev, configs, n, cobertura, n0=N0, semilla=SEMILLA_DESEMPATE):

    mitad = len(configs) // 2

    lista_1 = configs[:mitad]
    lista_2 = configs[mitad:]

    resultado_1 = eliminar_lista(
        ev, lista_1, n, n0, semilla
    )

    resultado_2 = eliminar_lista(
        ev, lista_2, n, n0, semilla + 1
    )

    cache = {}

    acc_1 = evaluar(
        resultado_1["mascara"], ev,
        N_INSTANCIAS_MEJORA, cache
    )

    acc_2 = evaluar(
        resultado_2["mascara"], ev,
        N_INSTANCIAS_MEJORA, cache
    )

    if acc_1 >= acc_2:
        ganador = resultado_1
        acc_inicial = acc_1
        grupo_ganador = 1
    else:
        ganador = resultado_2
        acc_inicial = acc_2
        grupo_ganador = 2

    resultado_mejora = mejorar_configuracion(
        ev,
        ganador["config"],
        cobertura,
        N_INSTANCIAS_MEJORA
    )

    return {
        "config": resultado_mejora["config"],
        "acc": resultado_mejora["acc"],
        "acc_antes_mejora": acc_inicial,
        "grupo_ganador": grupo_ganador,

        "rondas_lista_1": resultado_1["rondas"],
        "rondas_lista_2": resultado_2["rondas"],

        "finalistas_lista_1": resultado_1["finalistas"],
        "finalistas_lista_2": resultado_2["finalistas"],

        "mejoras": resultado_mejora["mejoras"],
        "iteraciones_mejora": resultado_mejora["iteraciones"]
    }
