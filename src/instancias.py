"""
Proyecto ADA 2026-2 - Modelo sintetico de satisfaccion de reglas.

Sigue la correspondencia con Cobertura Maxima (seccion 4.4 del documento):
  - Universo: 12 reglas comunes a todas las instancias (R0..R11).
  - Cada opcion de cada categoria satisface cada regla con prob. 0.20;
    las coberturas se generan una vez y quedan fijas (semilla).
  - Cada instancia exige un subconjunto aleatorio de 1 a MAX_REGLAS_INSTANCIA
    reglas (5, como en el cuaderno del Oraculo: "hasta 5 restricciones").
  - Una configuracion satisface la UNION de las reglas de sus 5 opciones.
  - f(c, i) = 1 si esa union cubre todas las reglas que exige la instancia i.

Los conjuntos de reglas se guardan como mascaras de bits (bit r = regla Rr).
Unidad de costo: una consulta = una llamada a Evaluador.f.
"""
import random

# Estructura de C segun el cuaderno del Oraculo: 5 ranuras con 8 opciones cada
# una, producto = 8**5 = 32768, k_max = 8.
K = (8, 8, 8, 8, 8)
CATEGORIAS = ("Rol", "Estrategia", "Formato", "Estilo", "Cierre")

N_REGLAS = 12            # universo comun R0..R11
MAX_REGLAS_INSTANCIA = 5 # cada instancia exige de 1 a 5 reglas (cambiar a 12 = version anterior)
P_COBERTURA = 0.20       # prob. de que una opcion satisfaga una regla
TAMANOS_N = (30, 60, 90, 120, 150)
N_MAX = max(TAMANOS_N)
SEMILLA = 0


def total_configuraciones():
    total = 1
    for k in K:
        total *= k
    return total


C_TOTAL = total_configuraciones()   # 32768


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
        cantidad = rng.randint(1, MAX_REGLAS_INSTANCIA)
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