"""
Proyecto ADA 2026-2 - Algoritmo 3: Busqueda local por descenso de coordenadas.

Parametros fijados con el equipo:
  n0 = 30 con MUESTRA FIJA: en toda la ejecucion se usan las mismas 30
  primeras instancias. Estructura de C = {8, 8, 8, 8, 8}, k_max = 8, asi que
  una pasada = 8 + 8 + 8 + 8 + 8 = 40 evaluaciones = 40 * n0 = 1200 consultas.
  Termina SOLO por convergencia (una pasada completa sin cambios), sin limite
  de iteraciones.

Mecanica (seccion 4.3): se fijan 4 categorias, se evalua exhaustivamente cada
opcion de la quinta, se pasa a la siguiente categoria con la configuracion ya
actualizada, y se repite hasta que una pasada completa no cambie nada.

Terminacion garantizada: solo se cambia de opcion si la mejora es ESTRICTA.
Con muestra fija, la precision estimada toma n0 + 1 = 31 valores, asi que hay
a lo sumo 30 pasadas con cambios + 1 pasada final de confirmacion:
    I <= n0 + 1 = 31   ->   T <= 31 * 40 * 30 = 37 200 consultas.

Decisiones de implementacion (el documento no las fija):
  - Configuracion inicial: aleatoria uniforme con semilla fija (reproducible),
    sin usar informacion de los otros algoritmos.
  - Si varias opciones superan estrictamente a la actual con el mismo puntaje,
    se elige una al azar (semilla fija).
  - Las evaluaciones no se reutilizan entre pasadas, de modo que el costo
    medido coincide con la formula T = I * (sum k_i) * n0.
"""
import random

from instancias import K

N0 = 30
EVALS_POR_PASADA = sum(K)          # 40
SEMILLA_INICIAL = 0
SEMILLA_DESEMPATE = 0


def configuracion_inicial(semilla=SEMILLA_INICIAL):
    """Configuracion inicial aleatoria (uniforme en cada categoria)."""
    rng = random.Random(semilla)
    return tuple(rng.randrange(k) for k in K)


def mascara_de(config, cobertura):
    """Reglas que cubre una configuracion: union de sus 5 opciones."""
    mascara = 0
    for cat, opcion in enumerate(config):
        mascara |= cobertura[cat][opcion]
    return mascara


def precision_exacta(config, cobertura, instancias, n):
    """
    Acc exacta sobre las n instancias. Solo sirve para REPORTAR la calidad:
    no pasa por el Evaluador, asi que no consume consultas.
    """
    mascara = mascara_de(config, cobertura)
    return sum(1 for req in instancias[:n] if (mascara & req) == req) / n


def coordinate_search(ev, cobertura, inicial, n0=N0, semilla=SEMILLA_DESEMPATE):
    """
    Devuelve un diccionario con:
      config        tupla de opciones de la configuracion final
      acc_muestra   precision de la configuracion final sobre la muestra (n0)
      pasadas       numero de pasadas I (incluye la pasada final sin cambios)
      traza         por pasada: pasada, evaluaciones, cambios, acc_muestra
    """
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
            if mejor > puntajes[actual]:               # mejora estricta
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
        if cambios == 0:                               # convergencia
            break

    return {"config": tuple(config), "acc_muestra": acc_muestra,
            "pasadas": len(traza), "traza": traza}
