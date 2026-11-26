"""
Proyecto ADA 2026-2 - Algoritmo 4 / variante UCB1:
comparacion del reparto uniforme y del reparto adaptativo (UCB1) con el MISMO
presupuesto B de consultas.

Uso: python comparacion_reparto.py [repeticiones]     (por defecto 50)

Para cada presupuesto B se repite cada esquema con REPS semillas (cambia el
orden aleatorio de las instancias y los empates). Como f es determinista, la
variacion entre repeticiones viene solo de ese orden. Se reporta la calidad de
la configuracion elegida, medida con la precision exacta sobre las n = 150
instancias (esa medicion NO consume consultas):
  - % de repeticiones en que se elige una configuracion con Acc = 1,0 (optimo)
  - Acc exacta media, y minima, de la configuracion elegida

Salida (carpeta resultados/): reparto_presupuesto.csv y reparto_presupuesto.png
"""
import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402

from instancias import C_TOTAL, N_MAX, Evaluador, generar_modelo       # noqa: E402
from successive_halving import construir_configuraciones                # noqa: E402
from coordinate_search import precision_exacta                          # noqa: E402
from ucb1 import reparto_uniforme, ucb1                                 # noqa: E402

N = N_MAX                                   # n = 150
B_PROYECTO = 535252                         # presupuesto fijado para el proyecto
PRESUPUESTOS = (C_TOTAL, 2 * C_TOTAL, 4 * C_TOTAL, 8 * C_TOTAL, B_PROYECTO)
CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")

UNIFORME, UCB = "uniforme", "ucb1"
NOMBRE = {UNIFORME: "Reparto uniforme", UCB: "Reparto adaptativo (UCB1)"}
COLOR = {UNIFORME: "#2a78d6", UCB: "#eb6834"}
SUPERFICIE, TINTA, TINTA_2, REJILLA, EJE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def espaciado(x):
    return f"{int(round(x)):,}".replace(",", " ")


def correr(cobertura, instancias, configs, reps):
    filas = []
    for B in PRESUPUESTOS:
        for nombre, algoritmo in ((UNIFORME, reparto_uniforme), (UCB, ucb1)):
            accs, gastadas = [], []
            for semilla in range(reps):
                ev = Evaluador(instancias)
                r = algoritmo(ev, configs, N, B, semilla)
                assert ev.consultas <= B          # nunca se excede el presupuesto
                accs.append(precision_exacta(r["config"], cobertura, instancias, N))
                gastadas.append(ev.consultas)
            filas.append({
                "B": B, "B_sobre_C": B / C_TOTAL, "esquema": nombre,
                "consultas_usadas": gastadas[0], "repeticiones": reps,
                "pct_optimo": 100 * sum(a == 1.0 for a in accs) / reps,
                "acc_media": sum(accs) / reps, "acc_minima": min(accs),
            })
            f = filas[-1]
            print(f"B={espaciado(B):>8} ({f['B_sobre_C']:5.2f}|C|) {NOMBRE[nombre]:<27} "
                  f"consultas={espaciado(f['consultas_usadas']):>8}  "
                  f"optimo={f['pct_optimo']:5.1f}%  Acc media={f['acc_media']:.3f}  "
                  f"Acc minima={f['acc_minima']:.3f}", flush=True)
    return filas


def escribir_csv(filas, ruta):
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def grafica(filas, ruta):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE, "text.color": TINTA,
        "axes.labelcolor": TINTA_2, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    })
    reps = filas[0]["repeticiones"]
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle("Mismo presupuesto B, dos formas de repartirlo", x=0.06, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.06, 0.885, f"Configuración elegida en cada repetición (n = {N}, "
             f"{reps} repeticiones por punto, |C| = {espaciado(C_TOTAL)})",
             fontsize=10, color=TINTA_2)
    paneles = (("pct_optimo", "Repeticiones que eligen una configuración óptima (%)", (-3, 103)),
               ("acc_media", "Precisión exacta media de la configuración elegida", (0, 1.04)))
    for ax, (campo, titulo, lim) in zip(ejes, paneles):
        for nombre in (UNIFORME, UCB):
            serie = [f for f in filas if f["esquema"] == nombre]
            xs = [f["B_sobre_C"] for f in serie]
            ys = [f[campo] for f in serie]
            ax.plot(xs, ys, color=COLOR[nombre], linewidth=2, solid_capstyle="round",
                    marker="o", markersize=8, markerfacecolor=COLOR[nombre],
                    markeredgecolor=SUPERFICIE, markeredgewidth=2, label=NOMBRE[nombre])
        ax.set_xscale("log", base=2)
        xs = [f["B_sobre_C"] for f in filas if f["esquema"] == UCB]
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:.1f}".replace(".", ",") if x != int(x) else f"{int(x)}" for x in xs])
        ax.minorticks_off()
        ax.set_ylim(*lim)
        ax.set_xlabel("Presupuesto B, en múltiplos de |C|  (el último, 16,3, es B = 535 252)",
                      fontsize=9)
        ax.set_title(titulo, fontsize=10, loc="left", color=TINTA, pad=8)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(EJE)
        ax.grid(axis="y", color=REJILLA, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9)
    ejes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(rect=(0.02, 0.0, 1, 0.86))
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    os.makedirs(CARPETA, exist_ok=True)
    cobertura, instancias = generar_modelo()
    configs = construir_configuraciones(cobertura)
    t0 = time.time()
    filas = correr(cobertura, instancias, configs, reps)
    escribir_csv(filas, os.path.join(CARPETA, "reparto_presupuesto.csv"))
    grafica(filas, os.path.join(CARPETA, "reparto_presupuesto.png"))
    print(f"\nListo en {time.time() - t0:.0f} s. Archivos en {CARPETA}")


if __name__ == "__main__":
    main()
