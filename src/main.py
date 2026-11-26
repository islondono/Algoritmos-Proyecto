"""
Proyecto ADA 2026-2 - Ejecucion del experimento (Algoritmos 1, 2 y 3).
Uso: python main.py

Algoritmo 1: compara el peor caso (cota 1.0, no poda) con la cota optimista.
  consultas = evaluaciones f(c, i) (costo en GPU en el escenario del documento)
  chequeos  = comprobaciones de la cota (n por cada nodo evaluado); se
              reportan aparte, no son consultas al modelo.
Algoritmo 2: Successive Halving; se compara su costo medido con la formula
  teorica y su resultado con el optimo encontrado por el Algoritmo 1.
Algoritmo 3: busqueda local por coordenadas; ademas de una ejecucion desde la
  configuracion inicial fijada, se lanza desde las 32768 configuraciones
  posibles para medir el riesgo de quedar atrapado en optimos locales.
"""
import time
from itertools import product
from math import ceil, log2

from instancias import C_TOTAL, K, TAMANOS_N, Evaluador, generar_modelo
from backtracking import CotaOptimista, backtracking, cota_trivial
from successive_halving import (N0, construir_configuraciones, costo_teorico,
                                successive_halving)
from ucb1 import reparto_uniforme, ucb1
from coordinate_search import (EVALS_POR_PASADA, N0 as N0_LOCAL,
                               SEMILLA_INICIAL, configuracion_inicial,
                               coordinate_search, precision_exacta)

B = 535252   # presupuesto: costo exacto de Successive Halving con |C| = 32768, n = 150


def correr_alg1(nombre, n, cobertura, instancias):
    ev = Evaluador(instancias)
    if nombre == "1.0":
        cota = cota_trivial
        chequeos = lambda: 0  # noqa: E731
    else:
        c = CotaOptimista(cobertura, instancias, n)
        cota = c
        chequeos = lambda: c.chequeos  # noqa: E731
    t0 = time.perf_counter()
    r = backtracking(ev, cobertura, n, cota)
    t = time.perf_counter() - t0

    # Control: toda hoja se evalua o se poda, y cada hoja evaluada cuesta n.
    assert r["hojas"] + r["hojas_podadas"] == C_TOTAL
    assert ev.consultas == r["hojas"] * n
    return r, t, ev.consultas, chequeos()


def experimento_alg1(cobertura, instancias):
    """Imprime la tabla del Algoritmo 1 y devuelve {n: Acc optimo}."""
    print("Algoritmo 1: Backtracking con poda")
    print(f"{'n':>4} {'cota':>9} {'tiempo (s)':>11} {'consultas':>10} "
          f"{'|C|*n':>8} {'ahorro':>7} {'nodos':>6} {'hojas':>6} "
          f"{'podas':>6} {'% evaluado':>11} {'chequeos':>9} {'mejor Acc':>10}")
    optimos = {}
    for n in TAMANOS_N:
        resultados = {}
        for nombre in ("1.0", "optimista"):
            r, t, consultas, chequeos = correr_alg1(nombre, n, cobertura,
                                                    instancias)
            resultados[nombre] = r
            ahorro = 100 * (1 - consultas / (C_TOTAL * n))
            pct = 100 * r["hojas"] / C_TOTAL
            print(f"{n:>4} {nombre:>9} {t:>11.4f} {consultas:>10} "
                  f"{C_TOTAL * n:>8} {ahorro:>6.1f}% {r['nodos']:>6} "
                  f"{r['hojas']:>6} {r['podas']:>6} {pct:>10.1f}% "
                  f"{chequeos:>9} {r['acc']:>10.4f}")
        # La poda no debe cambiar el resultado del algoritmo exacto.
        assert resultados["1.0"]["config"] == resultados["optimista"]["config"]
        assert resultados["1.0"]["acc"] == resultados["optimista"]["acc"]
        optimos[n] = resultados["optimista"]["acc"]
    return optimos


def experimento_alg2(cobertura, instancias, optimos):
    """Imprime la tabla del Algoritmo 2 (Successive Halving)."""
    R = ceil(log2(C_TOTAL))
    cota_teorica = C_TOTAL * N0 * R
    configs = construir_configuraciones(cobertura)

    print(f"\nAlgoritmo 2: Successive Halving "
          f"(n0 = {N0}, R = {R}, |C|*n0*R = {cota_teorica}, B = {B})")
    print(f"{'n':>4} {'tiempo (s)':>11} {'consultas':>10} {'T teorico':>10} "
          f"{'consultas/B':>12} {'rondas':>7} {'Acc hallado':>12} "
          f"{'Acc optimo':>11} {'optimo?':>8}  config")
    for n in TAMANOS_N:
        ev = Evaluador(instancias)
        t0 = time.perf_counter()
        r = successive_halving(ev, configs, n)
        t = time.perf_counter() - t0

        teorico = costo_teorico(C_TOTAL, n)
        # Controles: el costo medido es exactamente la formula, cabe en B y
        # no supera |C|*n0*R.
        assert ev.consultas == teorico
        assert sum(x["costo"] for x in r["rondas"]) == teorico
        assert ev.consultas <= B
        assert ev.consultas <= cota_teorica
        assert len(r["rondas"]) == R

        es_optimo = r["acc"] == optimos[n]
        print(f"{n:>4} {t:>11.4f} {ev.consultas:>10} {teorico:>10} "
              f"{ev.consultas / B:>11.1%} {len(r['rondas']):>7} "
              f"{r['acc']:>12.4f} {optimos[n]:>11.4f} "
              f"{'si' if es_optimo else 'no':>8}  {r['config']}")


def experimento_alg3(cobertura, instancias, optimos):
    """Tabla del Algoritmo 3 desde la configuracion inicial fijada."""
    inicial = configuracion_inicial()
    cota_max = (N0_LOCAL + 1) * EVALS_POR_PASADA * N0_LOCAL   # 31*40*30
    assert cota_max <= B

    print(f"\nAlgoritmo 3: Busqueda local por coordenadas (n0 = {N0_LOCAL}, "
          f"muestra fija, {EVALS_POR_PASADA} evaluaciones/pasada, "
          f"maximo {cota_max} consultas, B = {B})")
    print(f"configuracion inicial (semilla {SEMILLA_INICIAL}): {inicial}")
    print(f"{'n':>4} {'tiempo (s)':>11} {'consultas':>10} {'pasadas':>8} "
          f"{'consultas/B':>12} {'Acc muestra':>12} {'Acc exacta':>11} "
          f"{'Acc optimo':>11} {'optimo?':>8}  config")
    for n in TAMANOS_N:
        ev = Evaluador(instancias)
        t0 = time.perf_counter()
        r = coordinate_search(ev, cobertura, inicial)
        t = time.perf_counter() - t0

        # Controles: costo = I * sum(k_i) * n0, I <= n0 + 1, cabe en B.
        assert ev.consultas == r["pasadas"] * EVALS_POR_PASADA * N0_LOCAL
        assert r["pasadas"] <= N0_LOCAL + 1
        assert ev.consultas <= cota_max

        acc_n = precision_exacta(r["config"], cobertura, instancias, n)
        es_optimo = acc_n == optimos[n]
        print(f"{n:>4} {t:>11.4f} {ev.consultas:>10} {r['pasadas']:>8} "
              f"{ev.consultas / B:>11.1%} {r['acc_muestra']:>12.4f} "
              f"{acc_n:>11.4f} {optimos[n]:>11.4f} "
              f"{'si' if es_optimo else 'no':>8}  {r['config']}")


def analisis_arranques(cobertura, instancias, optimos):
    """
    Riesgo de optimos locales: la busqueda local desde TODAS las
    configuraciones iniciales posibles (exhaustivo, sin azar en el arranque).
    """
    print(f"\nArranques multiples: busqueda local desde las {C_TOTAL} "
          f"configuraciones iniciales")
    finales = []
    consultas, pasadas = [], []
    for inicial in product(*[range(k) for k in K]):
        ev = Evaluador(instancias)
        r = coordinate_search(ev, cobertura, inicial)
        assert r["pasadas"] <= N0_LOCAL + 1
        finales.append(r["config"])
        consultas.append(ev.consultas)
        pasadas.append(r["pasadas"])

    print(f"consultas por ejecucion: media {sum(consultas) / C_TOTAL:.0f}, "
          f"maximo {max(consultas)}; pasadas: maximo {max(pasadas)} "
          f"(no dependen de n: la muestra es fija)")
    print(f"{'n':>4} {'% llegan al optimo':>19} {'Acc exacta media':>17} "
          f"{'Acc exacta minima':>18}")
    for n in TAMANOS_N:
        cache = {}
        accs = []
        for c in finales:
            if c not in cache:
                cache[c] = precision_exacta(c, cobertura, instancias, n)
            accs.append(cache[c])
        pct = 100 * sum(1 for a in accs if a == optimos[n]) / C_TOTAL
        print(f"{n:>4} {pct:>18.1f}% {sum(accs) / C_TOTAL:>17.4f} "
              f"{min(accs):>18.4f}")


def experimento_reparto(cobertura, instancias):
    """Algoritmo 4: una corrida de cada reparto con B (la comparacion completa
    con varios presupuestos y repeticiones esta en comparacion_reparto.py)."""
    configs = construir_configuraciones(cobertura)
    n = max(TAMANOS_N)
    print(f"\nReparto del presupuesto B = {B} (n = {n}): uniforme frente a UCB1")
    for nombre, algoritmo in (("uniforme", reparto_uniforme), ("UCB1", ucb1)):
        ev = Evaluador(instancias)
        r = algoritmo(ev, configs, n, B)
        assert ev.consultas <= B
        acc = precision_exacta(r["config"], cobertura, instancias, n)
        print(f"{nombre:>9}: consultas={ev.consultas:>7}  config={r['config']}  "
              f"Acc exacta={acc:.4f}")


def main():
    cobertura, instancias = generar_modelo()
    optimos = experimento_alg1(cobertura, instancias)
    experimento_alg2(cobertura, instancias, optimos)
    experimento_alg3(cobertura, instancias, optimos)
    analisis_arranques(cobertura, instancias, optimos)
    experimento_reparto(cobertura, instancias)


if __name__ == "__main__":
    main()
    