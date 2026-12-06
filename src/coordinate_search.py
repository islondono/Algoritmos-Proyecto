import random

from instancias import K

N0 = 30
EVALS_POR_PASADA = sum(K)
SEMILLA_INICIAL = 0
SEMILLA_DESEMPATE = 0

#Configuracion inicial aleatoria.
def configuracion_inicial(semilla=SEMILLA_INICIAL):
    rng = random.Random(semilla)
    return tuple(rng.randrange(k) for k in K)

def mascara_de(config, cobertura):
    mascara = 0
    for cat, opcion in enumerate(config):
        mascara |= cobertura[cat][opcion]
    return mascara

def precision_exacta(config, cobertura, instancias, n):
    mascara = mascara_de(config, cobertura)
    return sum(1 for req in instancias[:n] if (mascara & req) == req) / n

def coordinate_search(ev, cobertura, inicial, n0=N0, semilla=SEMILLA_DESEMPATE):
    rng = random.Random(semilla)
    config = list(inicial)
    traza = []
    acc_muestra = None

    while True:
        cambios = 0
        for cat in range(len(K)):
            actual = config[cat]
            puntajes = []
            for opcion in range(K[cat]):
                config[cat] = opcion
                mascara = mascara_de(config, cobertura)
                aciertos = sum(ev.f(mascara, i) for i in range(n0))
                puntajes.append(aciertos / n0)

            mejor = max(puntajes)
            if mejor > puntajes[actual]:
                mejores = [o for o, p in enumerate(puntajes) if p == mejor]
                config[cat] = rng.choice(mejores)
                cambios += 1
            else:
                config[cat] = actual
            acc_muestra = mejor

        traza.append({"pasada": len(traza) + 1,
                      "evaluaciones": EVALS_POR_PASADA,
                      "cambios": cambios,
                      "acc_muestra": acc_muestra})
        if cambios == 0:
            break

    return {"config": tuple(config), "acc_muestra": acc_muestra,
            "pasadas": len(traza), "traza": traza}
