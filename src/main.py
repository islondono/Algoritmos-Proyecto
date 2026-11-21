"""
Proyecto ADA 2026-2 - Ejecucion del experimento (por ahora, solo Algoritmo 1).
Uso: python main.py

Compara el peor caso (cota 1.0, no poda) con la cota optimista del modelo.
  consultas = evaluaciones f(c, i) (costo en GPU en el escenario del documento)
  chequeos  = comprobaciones de la cota (n por cada nodo evaluado); se
              reportan aparte, no son consultas al modelo.
"""
import time

from instancias import C_TOTAL, TAMANOS_N, Evaluador, generar_modelo
from backtraking import CotaOptimista, backtracking, cota_trivial


def correr(nombre, n, cobertura, instancias):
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


def main():
    cobertura, instancias = generar_modelo()

    print("Algoritmo 1: Backtracking con poda")
    print(f"{'n':>4} {'cota':>9} {'tiempo (s)':>11} {'consultas':>10} "
          f"{'3840*n':>8} {'ahorro':>7} {'nodos':>6} {'hojas':>6} "
          f"{'podas':>6} {'% evaluado':>11} {'chequeos':>9} {'mejor Acc':>10}")
    for n in TAMANOS_N:
        resultados = {}
        for nombre in ("1.0", "optimista"):
            r, t, consultas, chequeos = correr(nombre, n, cobertura, instancias)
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


if __name__ == "__main__":
    main()