"""
Proyecto ADA 2026-2 - Validacion experimental.

Mide el tiempo real de ejecucion de los 3 algoritmos para n en
{30, 60, 90, 120, 150} y lo contrasta con el crecimiento que predice la T(n)
teorica de cada uno.

Metodo de medicion:
  - Cada medicion repite el algoritmo (minimo 15 veces y al menos 1 s en total)
    tras una ejecucion de calentamiento, con el recolector de basura apagado, y
    se reporta la MEDIANA, con el rango intercuartilico (p25-p75) como dispersion;
    el minimo y el maximo quedan en el CSV.
  - Se mide solo la ejecucion del algoritmo. Quedan fuera la generacion del
    modelo sintetico y, en Successive Halving, la construccion de la lista de
    las |C| configuraciones (es O(|C|) y no depende de n).

Contraste con la teoria:
  T(n) esta en consultas y el tiempo en segundos, asi que se ajusta
        tiempo = a + b * T(n)
  por minimos cuadrados (a = trabajo que no depende de las consultas, b =
  segundos por consulta). Si el crecimiento medido sigue a T(n), los puntos
  caen sobre esa recta. Tambien se compara t(150)/t(30) con T(150)/T(30).

Salida (carpeta resultados/ junto a este archivo):
  mediciones.csv       tabla completa (es tambien la vista de tabla de las graficas)
  ajuste.csv           resumen del contraste con T(n): razones, a, b y R2 por algoritmo
  tiempo_vs_n.png      tiempo medido vs n y modelo teorico ajustado
  consultas_vs_n.png   consultas medidas de cada algoritmo frente a B

Requiere: matplotlib  (pip install matplotlib)
Uso: python experimentos.py
"""
import csv
import gc
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.ticker import FuncFormatter          # noqa: E402

from instancias import C_TOTAL, K, TAMANOS_N, Evaluador, generar_modelo  # noqa: E402
from backtracking import CotaOptimista, backtracking, cota_trivial    # noqa: E402
from successive_halving import (construir_configuraciones,            # noqa: E402
                                costo_teorico, successive_halving)
from coordinate_search import (EVALS_POR_PASADA, N0 as N0_LOCAL,      # noqa: E402
                               configuracion_inicial, coordinate_search)

B = 535252   # costo exacto de Successive Halving con |C| = 32768, n = 150
CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")

# Identificadores (CSV) y nombres (graficas) de cada serie.
BT_PEOR, BT_PODA, SH, LS = "bt_peor_caso", "bt_cota_optimista", "successive_halving", "busqueda_local"
NOMBRE = {
    BT_PEOR: "Backtracking, peor caso (cota 1,0)",
    BT_PODA: "Backtracking, cota optimista",
    SH: "Successive Halving",
    LS: "Búsqueda local por coordenadas",
}

# Paleta categorica de referencia (validada: 4 primeras ranuras, pares adyacentes,
# superficie clara). El color sigue a la entidad en todas las graficas.
COLOR = {BT_PEOR: "#2a78d6", BT_PODA: "#eb6834", SH: "#1baf7a", LS: "#eda100"}
SUPERFICIE, TINTA, TINTA_2, REJILLA, EJE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


# ---------------------------------------------------------------------------
# Medicion
# ---------------------------------------------------------------------------
def medir(fn, min_reps=15, min_tiempo=1.0, max_reps=3000):
    """Repite fn() y devuelve (estadisticas del tiempo en segundos, ultima salida)."""
    fn()                                              # calentamiento, no se mide
    tiempos, total = [], 0.0
    gc.collect()
    gc.disable()
    try:
        while len(tiempos) < min_reps or (total < min_tiempo and len(tiempos) < max_reps):
            t0 = time.perf_counter()
            salida = fn()
            dt = time.perf_counter() - t0
            tiempos.append(dt)
            total += dt
    finally:
        gc.enable()
    q1, _, q3 = statistics.quantiles(tiempos, n=4, method="inclusive")
    return ({"mediana": statistics.median(tiempos), "q1": q1, "q3": q3,
             "min": min(tiempos), "max": max(tiempos), "reps": len(tiempos)}, salida)


def medir_algoritmos(cobertura, instancias):
    """Una fila por (algoritmo, n) con tiempo, consultas y T(n) teorica."""
    configs = construir_configuraciones(cobertura)
    inicial = configuracion_inicial()
    filas = []

    for n in TAMANOS_N:
        def bt_peor():
            ev = Evaluador(instancias)
            backtracking(ev, cobertura, n, cota_trivial)
            return ev.consultas, None

        def bt_poda():
            ev = Evaluador(instancias)
            backtracking(ev, cobertura, n, CotaOptimista(cobertura, instancias, n))
            return ev.consultas, None

        def sh():
            ev = Evaluador(instancias)
            successive_halving(ev, configs, n)
            return ev.consultas, None

        def ls():
            ev = Evaluador(instancias)
            r = coordinate_search(ev, cobertura, inicial)
            return ev.consultas, r["pasadas"]

        casos = [
            (BT_PEOR, bt_peor, lambda extra: C_TOTAL * n, "exacta"),
            (BT_PODA, bt_poda, lambda extra: C_TOTAL * n, "cota_superior"),
            (SH, sh, lambda extra: costo_teorico(C_TOTAL, n), "exacta"),
            (LS, ls, lambda extra: extra * EVALS_POR_PASADA * N0_LOCAL, "exacta"),
        ]
        for clave, fn, teorica, tipo in casos:
            est, (consultas, extra) = medir(fn)
            T = teorica(extra)
            # Control: la T(n) exacta debe coincidir con lo medido; la cota, no superarse.
            assert consultas == T if tipo == "exacta" else consultas <= T
            filas.append({"algoritmo": clave, "n": n, "tiempo_mediana_s": est["mediana"],
                          "tiempo_q1_s": est["q1"], "tiempo_q3_s": est["q3"],
                          "tiempo_min_s": est["min"], "tiempo_max_s": est["max"],
                          "repeticiones": est["reps"], "consultas": consultas,
                          "T_teorico": T, "tipo_T": tipo})
    return filas


# ---------------------------------------------------------------------------
# Ajuste contra la T(n) teorica
# ---------------------------------------------------------------------------
def ajustar(xs, ys):
    """Minimos cuadrados y = a + b*x. Devuelve (a, b, r2)."""
    m = len(xs)
    mx, my = sum(xs) / m, sum(ys) / m
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, (1 - ss_res / ss_tot) if ss_tot else float("nan")


def ajustes(filas):
    """Por algoritmo: modelo tiempo = a + b*T(n) y comparacion de razones."""
    por_alg = {c: [f for f in filas if f["algoritmo"] == c] for c in NOMBRE}
    res = {}
    for clave in (BT_PEOR, SH, LS):
        fs = por_alg[clave]
        Ts = [f["T_teorico"] for f in fs]
        ts = [f["tiempo_mediana_s"] for f in fs]
        a, b, r2 = ajustar(Ts, ts)
        if clave == LS:                      # T constante: el modelo es "tiempo constante"
            modelo = [statistics.mean(ts)] * len(ts)
        else:
            modelo = [a + b * T for T in Ts]
        res[clave] = {"a": a, "b": b, "r2": r2, "modelo": modelo,
                      "razon_tiempo": ts[-1] / ts[0], "razon_T": Ts[-1] / Ts[0]}
    # La poda se compara con el peor caso: es la cota superior de su T(n).
    a, b = res[BT_PEOR]["a"], res[BT_PEOR]["b"]
    res[BT_PODA] = {"modelo": [a + b * f["T_teorico"] for f in por_alg[BT_PODA]],
                    "razon_tiempo": por_alg[BT_PODA][-1]["tiempo_mediana_s"]
                    / por_alg[BT_PODA][0]["tiempo_mediana_s"]}
    return res, por_alg


def escribir_csv(filas, res, ruta):
    campos = ["algoritmo", "n", "tiempo_mediana_s", "tiempo_q1_s", "tiempo_q3_s",
              "tiempo_min_s", "tiempo_max_s",
              "repeticiones", "consultas", "T_teorico", "tipo_T", "tiempo_modelo_s"]
    visto = {c: 0 for c in NOMBRE}
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for f in filas:
            c = f["algoritmo"]
            fila = dict(f, tiempo_modelo_s=res[c]["modelo"][visto[c]])
            visto[c] += 1
            w.writerow(fila)


def escribir_ajuste(res, ruta):
    """Resumen del contraste con T(n); a, b y R2 quedan vacios donde no aplican."""
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["algoritmo", "razon_tiempo_150_30", "razon_T_150_30",
                    "a_ms", "b_us_por_consulta", "R2"])
        for c in (BT_PEOR, SH, LS, BT_PODA):
            r = res[c]
            tiene_ajuste = c in (BT_PEOR, SH)
            w.writerow([c, f"{r['razon_tiempo']:.3f}",
                        f"{r['razon_T']:.3f}" if "razon_T" in r else "cota_superior",
                        f"{r['a'] * 1e3:.3f}" if tiene_ajuste else "",
                        f"{r['b'] * 1e6:.4f}" if tiene_ajuste else "",
                        f"{r['r2']:.4f}" if tiene_ajuste else ""])


def imprimir_resumen(res):
    print("\nContraste con la T(n) teorica (modelo: tiempo = a + b * T(n))")
    print(f"{'algoritmo':36} {'t(150)/t(30)':>13} {'T(150)/T(30)':>13} "
          f"{'a (ms)':>8} {'b (us/consulta)':>16} {'R2':>7}")
    for c in (BT_PEOR, SH, LS):
        r = res[c]
        if c == LS:          # T constante: el ajuste lineal no tiene sentido
            ajuste = f"{'-':>8} {'-':>16} {'-':>7}"
        else:
            ajuste = f"{r['a'] * 1e3:>8.2f} {r['b'] * 1e6:>16.3f} {r['r2']:>7.3f}"
        print(f"{NOMBRE[c]:36} {r['razon_tiempo']:>13.2f} {r['razon_T']:>13.2f} {ajuste}")
    print(f"{NOMBRE[BT_PODA]:36} {res[BT_PODA]['razon_tiempo']:>13.2f} "
          f"{'cota':>13} {'-':>8} {'-':>16} {'-':>7}")


# ---------------------------------------------------------------------------
# Graficas
# ---------------------------------------------------------------------------
def espaciado(x):
    """Miles con espacio: 535252 -> '535 252'."""
    return f"{int(round(x)):,}".replace(",", " ")


def compacto(x, _pos=None):
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def estilo():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE, "text.color": TINTA,
        "axes.labelcolor": TINTA_2, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    })


def limpiar_ejes(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
        ax.spines[lado].set_linewidth(1)
    ax.grid(axis="y", color=REJILLA, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9)


def marcas(ax, ns, ys_ms, lo_ms, hi_ms, color):
    """Puntos de la mediana con rango min-max (marcador >= 8 pt, anillo de superficie)."""
    ax.errorbar(ns, ys_ms, yerr=[[y - l for y, l in zip(ys_ms, lo_ms)],
                                 [h - y for y, h in zip(ys_ms, hi_ms)]],
                fmt="none", ecolor=color, elinewidth=1.2, capsize=0, zorder=3)
    ax.plot(ns, ys_ms, linestyle="none", marker="o", markersize=9, color=color,
            markeredgecolor=SUPERFICIE, markeredgewidth=1.8, zorder=4)


def grafica_tiempos(por_alg, res, ruta):
    estilo()
    ns = list(TAMANOS_N)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.25, wspace=0.28)

    def ms(clave, campo):
        return [f[campo] * 1e3 for f in por_alg[clave]]

    paneles = [
        (BT_PEOR, "Backtracking con poda",
         f"Peor caso: T(n) = {C_TOTAL:,}·n".replace(",", " ")
         + f"   ·   R² = {res[BT_PEOR]['r2']:.3f}"),
        (SH, "Successive Halving",
         f"T(n) = Σ ceil({espaciado(C_TOTAL)}/2^r)·mín(2·2^r, n)   ·   " f"R² = {res[SH]['r2']:.3f}"),
        (LS, "Búsqueda local por coordenadas",
         f"T = I·{sum(K)}·{N0_LOCAL} = {espaciado(por_alg[LS][0]['T_teorico'])}, constante en n"),
    ]
    for ax, (clave, titulo, formula) in zip(axes, paneles):
        limpiar_ejes(ax)
        series = [clave] + ([BT_PODA] if clave == BT_PEOR else [])
        tope = 0
        for s in series:
            marcas(ax, ns, ms(s, "tiempo_mediana_s"), ms(s, "tiempo_q1_s"),
                   ms(s, "tiempo_q3_s"), COLOR[s])
            tope = max(tope, max(ms(s, "tiempo_q3_s")))
        ax.plot(ns, [m * 1e3 for m in res[clave]["modelo"]], color=TINTA_2,
                linewidth=1.6, solid_capstyle="round", zorder=2)
        if clave == BT_PEOR:       # etiquetas directas: dos series de color en un panel
            ax.annotate("peor caso", (ns[-1], ms(BT_PEOR, "tiempo_mediana_s")[-1]),
                        xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TINTA_2)
            ax.annotate("con poda", (ns[-1], ms(BT_PODA, "tiempo_mediana_s")[-1]),
                        xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TINTA_2)
        ax.set_xlim(20, 178 if clave == BT_PEOR else 160)
        ax.set_ylim(0, tope * 1.2)
        ax.set_xticks(ns)
        ax.set_xlabel("n (instancias)", fontsize=9.5)
        ax.set_ylabel("Tiempo (ms)", fontsize=9.5)
        ax.set_title(titulo, loc="left", fontsize=11.5, fontweight="semibold",
                     color=TINTA, pad=26)
        ax.text(0, 1.035, formula, transform=ax.transAxes, fontsize=8.8,
                color=TINTA_2, va="bottom")

    fig.text(0.06, 0.93, "Tiempo de ejecución medido frente a la T(n) teórica",
             fontsize=14.5, fontweight="semibold", color=TINTA)
    fig.text(0.06, 0.885, "Cada panel tiene su propia escala de tiempo y parte de cero. "
             "La línea es el modelo tiempo = a + b·T(n) ajustado a las mediciones.",
             fontsize=9.5, color=TINTA_2)

    asas = [Line2D([], [], linestyle="none", marker="o", markersize=9,
                   markerfacecolor=COLOR[c], markeredgecolor=SUPERFICIE, label=NOMBRE[c])
            for c in (BT_PEOR, BT_PODA, SH, LS)]
    asas.append(Line2D([], [], color=TINTA_2, linewidth=1.6, label="Modelo teórico ajustado"))
    fig.legend(handles=asas, loc="lower center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.075), handletextpad=0.4, columnspacing=1.6)
    fig.text(0.06, 0.02, "Puntos: mediana de las repeticiones; barra: rango intercuartílico (percentiles 25 a 75). "
             "En la búsqueda local el modelo es el tiempo medio, porque T no depende de n.",
             fontsize=8.5, color=TINTA_2)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def grafica_consultas(por_alg, ruta):
    estilo()
    ns = list(TAMANOS_N)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.17)
    limpiar_ejes(ax)
    ax.set_yscale("log")

    etiquetas = {BT_PEOR: "Backtracking, peor caso", BT_PODA: "Backtracking, cota optimista",
                 SH: "Successive Halving", LS: "Búsqueda local"}
    for clave in (BT_PEOR, BT_PODA, SH, LS):
        ys = [f["consultas"] for f in por_alg[clave]]
        ax.plot(ns, ys, color=COLOR[clave], linewidth=2, solid_capstyle="round",
                marker="o", markersize=9, markeredgecolor=SUPERFICIE,
                markeredgewidth=1.8, zorder=3)
        ax.annotate(f"{etiquetas[clave]} · {espaciado(ys[-1])}", (ns[-1], ys[-1]),
                    xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TINTA)

    ax.plot([26, ns[-1]], [B, B], color=TINTA_2, linewidth=1.0, zorder=2)  # no cruza las etiquetas
    ax.annotate(f"B = {espaciado(B)}", (ns[0], B), xytext=(26, 6),
                textcoords="offset points", fontsize=9, color=TINTA_2, va="bottom")

    ax.set_xlim(26, 232)
    ax.set_ylim(1000, 1.6e7)
    ax.set_xticks(ns)
    ax.yaxis.set_major_formatter(FuncFormatter(compacto))
    ax.set_xlabel("n (instancias)", fontsize=9.5)
    ax.set_ylabel("Consultas al modelo (escala logarítmica)", fontsize=9.5)
    fig.text(0.09, 0.925, "Consultas consumidas por cada algoritmo", fontsize=14.5,
             fontweight="semibold", color=TINTA)
    fig.text(0.09, 0.895, "Valores medidos. Backtracking sin poda, Successive Halving y búsqueda "
             "local coinciden exactamente con su T(n);\ncon la poda, el backtracking queda "
             f"por debajo de su cota {espaciado(C_TOTAL)}·n.", fontsize=9.5, color=TINTA_2, va="top")
    fig.text(0.09, 0.012, "B es el presupuesto de consultas; con n = 150, Successive Halving consume exactamente B.\n"
             "Backtracking con poda: solo se cuentan las evaluaciones de f, no los "
             "chequeos de la cota.", fontsize=8.5, color=TINTA_2, va="bottom")
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(CARPETA, exist_ok=True)
    cobertura, instancias = generar_modelo()

    print("Midiendo tiempos (unos segundos)...")
    filas = medir_algoritmos(cobertura, instancias)
    res, por_alg = ajustes(filas)

    print(f"\n{'algoritmo':36} {'n':>4} {'mediana (ms)':>13} {'consultas':>10} {'T(n)':>10}")
    for f in filas:
        print(f"{NOMBRE[f['algoritmo']]:36} {f['n']:>4} {f['tiempo_mediana_s'] * 1e3:>13.3f} "
              f"{f['consultas']:>10} {f['T_teorico']:>10}")
    imprimir_resumen(res)

    escribir_csv(filas, res, os.path.join(CARPETA, "mediciones.csv"))
    escribir_ajuste(res, os.path.join(CARPETA, "ajuste.csv"))
    grafica_tiempos(por_alg, res, os.path.join(CARPETA, "tiempo_vs_n.png"))
    grafica_consultas(por_alg, os.path.join(CARPETA, "consultas_vs_n.png"))
    print(f"\nArchivos guardados en: {CARPETA}")


if __name__ == "__main__":
    main()