"""
Proyecto ADA 2026-2 - Algoritmo 4 / variante UCB1: comparacion del reparto del
presupuesto B entre las |C| configuraciones.

  - Reparto uniforme:  m = B // |C| consultas por configuracion,
                       T(|C|, m) = |C| * m  (<= B).
  - Reparto adaptativo (UCB1, Auer, Cesa-Bianchi y Fischer, 2002): cada
    configuracion es un brazo; una "tirada" del brazo c es una consulta f(c, i).
      1) se tira cada brazo una vez (|C| consultas);
      2) mientras queden consultas, se tira el brazo con mayor indice
             I_j = media_j + sqrt(2 ln t / N_j)
         con N_j tiradas del brazo j y t tiradas totales.
    Usa exactamente B consultas (salvo que todos los brazos agoten las n
    instancias).

Decisiones de implementacion (el documento no las fija):
  - f es determinista, asi que repetir una instancia no aporta informacion:
    las tiradas de un brazo recorren las instancias SIN reemplazo, en el orden
    de una permutacion aleatoria (semilla fija) comun a todos los brazos. La
    tirada k+1 de cualquier brazo usa la instancia perm[k].
  - Un brazo con n tiradas ya conoce su precision exacta y deja de tirarse.
  - Los empates en el indice se resuelven al azar dentro de un mismo grupo de
    brazos con igual (N, exitos); entre grupos con indice igual gana el de
    menor N.
  - Al terminar se devuelve el brazo con mayor media empirica; empates: el de
    mas tiradas y luego al azar.
  - Eficiencia del codigo: brazos con igual N e igual numero de exitos tienen
    el mismo indice, y para un N dado el mejor es el de mas exitos. Por eso en
    cada paso basta comparar a lo sumo n candidatos (uno por valor de N), no
    |C|; el resultado es identico a calcular el indice de los |C| brazos.
"""
import random
from math import log, sqrt

import numpy as np


def _permutacion(n, semilla):
    perm = list(range(n))
    random.Random(semilla).shuffle(perm)
    return perm


def reparto_uniforme(ev, configs, n, B, semilla=0):
    """m = B // |C| consultas por configuracion (primeras m de la permutacion)."""
    rng = random.Random(semilla + 1)
    perm = _permutacion(n, semilla)
    m = min(B // len(configs), n)
    if m < 1:
        raise ValueError("B < |C|: no alcanza ni una consulta por configuracion")
    mejor, mejor_media, desempate = None, -1.0, 0.0
    for combo, mascara in configs:
        exitos = sum(ev.f(mascara, perm[k]) for k in range(m))
        media = exitos / m
        azar = rng.random()
        if (media, azar) > (mejor_media, desempate):
            mejor, mejor_media, desempate = combo, media, azar
    return {"config": mejor, "media": mejor_media, "m": m}


def ucb1(ev, configs, n, B, semilla=0, traza=None):
    """Asignacion adaptativa UCB1 con presupuesto B de consultas."""
    total = len(configs)
    if B < total:
        raise ValueError("B < |C|: UCB1 necesita tirar cada brazo una vez")
    rng = random.Random(semilla + 1)
    perm = _permutacion(n, semilla)

    # grupos[(N, exitos)] = lista de brazos con ese estado
    grupos = {}
    for j, (_, mascara) in enumerate(configs):
        exitos = ev.f(mascara, perm[0])
        grupos.setdefault((1, exitos), []).append(j)
    t = total

    # mejor_s[N] = mayor numero de exitos entre brazos con N tiradas (-1 si no hay)
    mejor_s = [-1] * (n + 2)
    for (N, s) in grupos:
        mejor_s[N] = max(mejor_s[N], s)

    Ns = np.arange(n + 2, dtype=float)
    Ns[0] = 1.0
    inv_raiz = 1.0 / np.sqrt(Ns)
    media = np.full(n + 2, -np.inf)       # media del mejor grupo de cada N
    for N in range(1, n):                 # N = n: brazo agotado, no se tira
        if mejor_s[N] >= 0:
            media[N] = mejor_s[N] / N

    while ev.consultas < B:
        indice = media + sqrt(2.0 * log(t)) * inv_raiz
        N = int(np.argmax(indice))
        if media[N] == -np.inf:           # todos los brazos agotaron sus n instancias
            break
        s = mejor_s[N]
        lista = grupos[(N, s)]
        k = rng.randrange(len(lista))
        lista[k], lista[-1] = lista[-1], lista[k]
        j = lista.pop()
        if not lista:
            del grupos[(N, s)]
            mejor_s[N] = -1               # buscar el siguiente mejor para este N
            for s2 in range(s - 1, -1, -1):
                if (N, s2) in grupos:
                    mejor_s[N] = s2
                    break
            media[N] = mejor_s[N] / N if mejor_s[N] >= 0 else -np.inf

        s_nuevo = s + ev.f(configs[j][1], perm[N])
        if traza is not None:
            traza.append((j, N, s, t))
        grupos.setdefault((N + 1, s_nuevo), []).append(j)
        t += 1
        if N + 1 < n and s_nuevo > mejor_s[N + 1]:
            mejor_s[N + 1] = s_nuevo
            media[N + 1] = s_nuevo / (N + 1)
        elif N + 1 >= n:
            mejor_s[N + 1] = max(mejor_s[N + 1], s_nuevo)

    # Seleccion final: mayor media; empates, mas tiradas; luego al azar.
    mejor_clave, candidatos = None, []
    for (N, s), lista in grupos.items():
        clave = (s / N, N)
        if mejor_clave is None or clave > mejor_clave:
            mejor_clave, candidatos = clave, lista
        elif clave == mejor_clave:
            candidatos = candidatos + lista
    j = candidatos[rng.randrange(len(candidatos))]
    return {"config": configs[j][0], "media": mejor_clave[0],
            "tiradas": mejor_clave[1], "consultas": ev.consultas}
