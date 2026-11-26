"""
Proyecto ADA 2026-2 - Algoritmo 2: Divide y Venceras por rondas (Successive Halving).

Parametros fijados con el equipo:
  |C| = 32768 = 2**15, n0 = 2, redondeo hacia arriba al reducir candidatos,
  preguntas en la ronda r: n_r = min(n0 * 2**r, n),
  rondas hasta quedar una unica configuracion ganadora.

Candidatos en la ronda r: c_r = ceil(|C| / 2**r)   (32768, 16384, ..., 4, 2)
Como |C| es potencia de 2, el redondeo no cambia nada (c_r = |C| / 2**r exacto).
Costo teorico exacto, en consultas:
    T(|C|, n0, n) = sum_{r=0}^{R-1} c_r * n_r,   R = ceil(log2 |C|) = 15
Complejidad: O(|C| log |C|) con n0 constante.

Detalles de implementacion (el documento no los fija):
  - En la ronda r cada sobreviviente se evalua sobre las primeras n_r
    instancias, SIN reutilizar resultados de rondas anteriores; asi el costo
    medido coincide con la formula T de arriba.
  - Los empates en el corte se resuelven al azar con una semilla fija
    (reproducible), para no favorecer a las configuraciones de indice bajo.
"""
import random
from itertools import product
from math import ceil

from instancias import K

N0 = 2
SEMILLA_DESEMPATE = 0


def construir_configuraciones(cobertura):
    """Las |C| configuraciones como (tupla de opciones, mascara de cobertura)."""
    configs = []
    for combo in product(*[range(k) for k in K]):
        mascara = 0
        for cat, opcion in enumerate(combo):
            mascara |= cobertura[cat][opcion]
        configs.append((combo, mascara))
    return configs


def plan_rondas(c_total, n, n0=N0):
    """Lista de (r, candidatos_r, preguntas_r) hasta quedar 1 candidato."""
    rondas = []
    candidatos, r = c_total, 0
    while candidatos > 1:
        rondas.append((r, candidatos, min(n0 * 2 ** r, n)))
        candidatos = ceil(candidatos / 2)
        r += 1
    return rondas


def costo_teorico(c_total, n, n0=N0):
    """T(|C|, n0, n) = suma de candidatos_r * preguntas_r."""
    return sum(c * q for _, c, q in plan_rondas(c_total, n, n0))


def successive_halving(ev, configs, n, n0=N0, semilla=SEMILLA_DESEMPATE):
    """
    Devuelve un diccionario con:
      config      tupla de opciones de la configuracion ganadora
      acc         precision estimada de la ganadora en la ultima ronda
                  (la ultima ronda usa n preguntas, asi que es la exacta)
      rondas      lista por ronda: r, candidatos, preguntas, costo, mejor_acc
    """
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

        # Mejores primero; los empates se rompen al azar (semilla fija).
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
