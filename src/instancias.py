import random

#Estructura: 5 ranuras con 8 opciones cada una, producto = 8**5 = 32768, k_max = 8.
K = (8, 8, 8, 8, 8)
CATEGORIAS = ("Rol", "Estrategia", "Formato", "Estilo", "Cierre")

N_REGLAS = 12
MAX_REGLAS_INSTANCIA = 5
P_COBERTURA = 0.20
TAMANOS_N = (30, 60, 90, 120, 150)
N_MAX = max(TAMANOS_N)
SEMILLA = 0

def total_configuraciones():
    total = 1
    for k in K:
        total *= k
    return total

C_TOTAL = total_configuraciones()

def reglas_de(mascara):
    return [r for r in range(N_REGLAS) if mascara >> r & 1]

def generar_modelo(semilla=SEMILLA):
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
    def __init__(self, instancias):
        self.instancias = instancias
        self.consultas = 0

    def f(self, cobertura_config, i):
        self.consultas += 1
        exigidas = self.instancias[i]
        return 1 if (cobertura_config & exigidas) == exigidas else 0