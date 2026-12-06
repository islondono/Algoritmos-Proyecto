from math import prod

from instancias import K, Evaluador

N_CATEGORIAS = len(K)

HOJAS_BAJO = [prod(K[d:]) for d in range(N_CATEGORIAS + 1)]

def cota_trivial(mascara, profundidad):
    return 1.0

class CotaOptimista:

    def __init__(self, cobertura, instancias, n):
        self.n = n
        self.instancias = instancias[:n]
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
