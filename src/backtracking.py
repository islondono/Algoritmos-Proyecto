"""
Proyecto ADA 2026-2 - Algoritmo 1: Backtracking con poda por cota superior.

Arbol de 5 niveles (una categoria por nivel). Cada hoja es una configuracion
completa y se evalua sobre las n instancias (costo n consultas).
Peor caso (la poda no descarta ramas): T(|C|, n) = |C|*n = 32768*n.

Medicion de poda: ademas de las consultas, se cuenta cuantas ramas se podan y
cuantas hojas (configuraciones) se dejan de evaluar. Invariante de control:
    hojas evaluadas + hojas podadas = |C|

Una cota es una funcion cota(mascara, profundidad) -> float, donde `mascara`
son las reglas ya cubiertas por las categorias elegidas hasta ese nodo.
"""
from math import prod

from instancias import K, Evaluador  # noqa: F401  (Evaluador se usa desde main)

N_CATEGORIAS = len(K)

# HOJAS_BAJO[d] = cuantas hojas cuelgan de un nodo de profundidad d.
HOJAS_BAJO = [prod(K[d:]) for d in range(N_CATEGORIAS + 1)]


def cota_trivial(mascara, profundidad):
    """
    Cota 1.0: valida (ninguna precision la supera) y gratuita. Como la poda
    exige cota < mejor_acc y mejor_acc <= 1, con ella nunca se poda:
    reproduce el peor caso del documento.
    """
    return 1.0


class CotaOptimista:
    """
    Cota superior optimista para el modelo de satisfaccion de reglas.

    En un nodo con reglas ya cubiertas M, la mejor cobertura que cualquier
    hoja de ese subarbol puede alcanzar es
        M  |  (union de TODAS las opciones de las categorias restantes).
    La cota es la fraccion de las n instancias que esa cobertura optimista
    satisface. Es valida porque satisfacer una instancia es monotono en la
    cobertura (mas reglas cubiertas nunca deja de satisfacer una instancia).

    Costo: n comprobaciones de contencion de conjuntos por nodo evaluado.
    NO son consultas al modelo (f); se cuentan aparte en `chequeos`.
    """

    def __init__(self, cobertura, instancias, n):
        self.n = n
        self.instancias = instancias[:n]
        # resto[d] = reglas que podrian aportar las categorias d..4
        self.resto = [0] * (N_CATEGORIAS + 1)
        for d in range(N_CATEGORIAS - 1, -1, -1):
            union = 0
            for mascara in cobertura[d]:
                union |= mascara
            self.resto[d] = self.resto[d + 1] | union
        self.chequeos = 0

    def __call__(self, mascara, profundidad):
        optimista = mascara | self.resto[profundidad]
        self.chequeos += self.n
        satisfechas = sum(1 for req in self.instancias
                          if (optimista & req) == req)
        return satisfechas / self.n


def backtracking(ev, cobertura, n, cota=cota_trivial):
    """
    Devuelve un diccionario con:
      config         tupla de indices de opcion elegidos en cada categoria
      acc            mejor precision encontrada (sobre las n instancias)
      nodos          nodos visitados del arbol
      hojas          configuraciones evaluadas (cada una cuesta n consultas)
      podas          ramas descartadas por la cota
      hojas_podadas  configuraciones que dejaron de evaluarse por esas podas
    """
    estado = {"acc": -1.0, "config": None, "nodos": 0, "hojas": 0,
              "podas": 0, "hojas_podadas": 0}

    def rec(nivel, parcial, mascara):
        estado["nodos"] += 1
        if nivel == N_CATEGORIAS:
            acc = sum(ev.f(mascara, i) for i in range(n)) / n
            estado["hojas"] += 1
            if acc > estado["acc"]:
                estado["acc"] = acc
                estado["config"] = parcial
            return
        for opcion in range(K[nivel]):
            hijo = parcial + (opcion,)
            mascara_hijo = mascara | cobertura[nivel][opcion]
            # Poda: se descarta la rama si su cota no puede superar la mejor.
            if (nivel + 1 < N_CATEGORIAS
                    and cota(mascara_hijo, nivel + 1) < estado["acc"]):
                estado["podas"] += 1
                estado["hojas_podadas"] += HOJAS_BAJO[nivel + 1]
                continue
            rec(nivel + 1, hijo, mascara_hijo)

    rec(0, (), 0)
    return {"config": estado["config"], "acc": estado["acc"],
            "nodos": estado["nodos"], "hojas": estado["hojas"],
            "podas": estado["podas"], "hojas_podadas": estado["hojas_podadas"]}
