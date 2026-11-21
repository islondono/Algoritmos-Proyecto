"""
Proyecto ADA 2026-2 - Modelo sintetico de satisfaccion de reglas.

Sigue la correspondencia con Cobertura Maxima (seccion 4.4 del documento):
  - Universo: 12 reglas comunes a todas las instancias (R0..R11).
  - Cada opcion de cada categoria satisface cada regla con prob. 0.20;
    las coberturas se generan una vez y quedan fijas (semilla).
  - Cada instancia exige un subconjunto aleatorio de 1 a 12 reglas.
  - Una configuracion satisface la UNION de las reglas de sus 5 opciones.
  - f(c, i) = 1 si esa union cubre todas las reglas que exige la instancia i.

Los conjuntos de reglas se guardan como mascaras de bits (bit r = regla Rr).
Unidad de costo: una consulta = una llamada a Evaluador.f.
"""
import random

# Estructura de C: opciones por categoria; producto = 3840, k_max = 8.
# Que categoria tiene cuantas opciones es una asignacion arbitraria (permutable).
K = (5, 6, 8, 4, 4)
CATEGORIAS = ("Rol", "Estrategia", "Formato", "Verificacion", "Recordatorio")

N_REGLAS = 12            # universo comun R0..R11
P_COBERTURA = 0.20       # prob. de que una opcion satisfaga una regla
TAMANOS_N = (30, 60, 90, 120, 150)
N_MAX = max(TAMANOS_N)
SEMILLA = 0


def total_configuraciones():
    total = 1
    for k in K:
        total *= k
    return total


C_TOTAL = total_configuraciones()   # 3840


def reglas_de(mascara):
    """Mascara de bits -> lista de reglas, p. ej. [0, 2, 5]."""
    return [r for r in range(N_REGLAS) if mascara >> r & 1]


def generar_modelo(semilla=SEMILLA):
    """
    Devuelve (cobertura, instancias):
      cobertura[cat][opcion] = mascara de reglas que satisface esa opcion.
      instancias[i]          = mascara de reglas que exige la instancia i.
    Se generan N_MAX instancias; para un tamano n se usan las primeras n.
    """
    rng = random.Random(semilla)

    cobertura = []
    for k in K:
        opciones = []
        for _ in range(k):
            mascara = 0
            for r in range(N_REGLAS):
                if rng.random() < P_COBERTURA:
                    mascara |= 1 << r
            opciones.append(mascara)
        cobertura.append(opciones)

    instancias = []
    for _ in range(N_MAX):
        cantidad = rng.randint(1, N_REGLAS)
        mascara = 0
        for r in rng.sample(range(N_REGLAS), cantidad):
            mascara |= 1 << r
        instancias.append(mascara)

    return cobertura, instancias


class Evaluador:
    """f(c, i) con contador de consultas: cada llamada consume 1."""

    def __init__(self, instancias):
        self.instancias = instancias
        self.consultas = 0

    def f(self, cobertura_config, i):
        self.consultas += 1
        exigidas = self.instancias[i]
        return 1 if (cobertura_config & exigidas) == exigidas else 0