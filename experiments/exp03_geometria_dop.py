#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento 3: geometria dos servidores, DOP e condicionamento.

O chute inicial é fixo e próximo do alvo (Campinas), para que a diferença de
erro venha só da geometria e não da convergência (tema do Exp01).
"""

import csv
import os
import sys
from typing import Any, Dict, List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RAIZ)

from src.geo import haversine
from src.gauss_newton import gauss_newton
from src.dop import dop_from_geometry
from src.synthetic import (
    generate_synthetic_network,
    simulate_rtt,
    ponto_destino,
    velocidade_gauss_newton,
)

LAT_REAL, LON_REAL = -23.5505, -46.6333
B_REAL_MS = 5.0
V_KM_POR_MS = 100.0
SIGMA_MS = 1.0
N_SERVIDORES = 8
RAIO_KM = 2500.0
SEED = 42

N_RUIDO = 200
CHUTE = np.array([-22.9099, -47.0626, 0.0])

LEQUE_UNILATERAL_DEG = 50.0
DESVIO_COLINEAR_DEG = 3.0
N_REDES_ALEATORIAS = 300

GEOMETRIAS = [
    ("Boa (360°)", "#1b9e77"),
    (f"Unilateral (leque {LEQUE_UNILATERAL_DEG:.0f}°)", "#d95f02"),
    ("Quase colinear", "#7570b3"),
]

DIR_RESULTADOS = os.path.join(RAIZ, "results")


def rede_por_azimutes(azimutes: np.ndarray, distancias: np.ndarray) -> np.ndarray:
    lats, lons = ponto_destino(LAT_REAL, LON_REAL, azimutes % 360.0, distancias)
    return np.column_stack([lats, lons])


def gerar_redes(rng: np.random.Generator) -> List[np.ndarray]:
    boa = generate_synthetic_network(LAT_REAL, LON_REAL, n_servers=N_SERVIDORES,
                                     radius_km=RAIO_KM, geometry="good", seed=SEED)
    boa = np.array([[s[0], s[1]] for s in boa])

    az_uni = rng.uniform(-LEQUE_UNILATERAL_DEG / 2, LEQUE_UNILATERAL_DEG / 2, N_SERVIDORES)
    unilateral = rede_por_azimutes(az_uni, rng.uniform(0.3, 1.0, N_SERVIDORES) * RAIO_KM)

    # Metade para nordeste e metade para sudoeste: os servidores ficam quase numa
    # reta que passa pelo alvo, e a direção perpendicular a ela fica mal observada
    eixo = 45.0
    lados = np.where(np.arange(N_SERVIDORES) % 2 == 0, 0.0, 180.0)
    az_col = eixo + lados + rng.uniform(-DESVIO_COLINEAR_DEG, DESVIO_COLINEAR_DEG, N_SERVIDORES)
    colinear = rede_por_azimutes(az_col, rng.uniform(0.3, 1.0, N_SERVIDORES) * RAIO_KM)

    return [boa, unilateral, colinear]


def erro_de_localizacao(servidores: np.ndarray) -> Dict[str, float]:
    """
    As estatísticas usam todos os casos. O RMS só dos que convergiram fica em
    coluna separada: quando muitos não convergem ele é condicional e não deve
    ser comparado diretamente com σ·PDOP.
    """
    v_gn = velocidade_gauss_newton(V_KM_POR_MS)
    erros, convergiu = [], []
    # Mesmas sementes nas três geometrias (números aleatórios comuns), para que a
    # diferença de erro venha só da geometria; o deslocamento evita a semente da rede
    for k in range(N_RUIDO):
        rtt = simulate_rtt(servidores, LAT_REAL, LON_REAL, target_b_ms=B_REAL_MS,
                           v_km_per_ms=V_KM_POR_MS, noise_std_ms=SIGMA_MS,
                           seed=SEED + 1000 + k)
        res = gauss_newton(servidores, rtt, CHUTE, v=v_gn)
        convergiu.append(res.converged)
        erros.append(haversine(res.lat, res.lon, LAT_REAL, LON_REAL))
    erros, convergiu = np.array(erros), np.array(convergiu)
    e_conv = erros[convergiu]
    return {
        "erro_rms_km": float(np.sqrt(np.mean(erros ** 2))),
        "erro_mediano_km": float(np.median(erros)),
        "erro_max_km": float(erros.max()),
        "erro_rms_convergidos_km": float(np.sqrt(np.mean(e_conv ** 2))) if e_conv.size else float("nan"),
        "taxa_convergencia_pct": 100.0 * float(convergiu.mean()),
    }


def redes_aleatorias(rng: np.random.Generator) -> np.ndarray:
    pontos = []
    for _ in range(N_REDES_ALEATORIAS):
        leque = rng.uniform(10.0, 360.0)
        az = rng.uniform(0.0, 360.0) + rng.uniform(0.0, leque, N_SERVIDORES)
        srv = rede_por_azimutes(az, rng.uniform(0.3, 1.0, N_SERVIDORES) * RAIO_KM)
        m = dop_from_geometry(LAT_REAL, LON_REAL, srv)
        if np.isfinite(m["pdop"]):
            pontos.append((leque, m["pdop"], m["cond2"]))
    return np.array(pontos)


def salvar_tabela(linhas: List[Dict[str, Any]], caminho: str) -> None:
    campos = ["geometria", "pdop", "gdop", "tdop", "cond2", "erro_previsto_km",
              "erro_rms_km", "erro_mediano_km", "erro_max_km", "erro_rms_convergidos_km",
              "taxa_convergencia_pct"]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(campos)
        for l in linhas:
            w.writerow([l["geometria"], f"{l['pdop']:.3f}", f"{l['gdop']:.3f}",
                        f"{l['tdop']:.3f}", f"{l['cond2']:.2f}", f"{l['erro_previsto_km']:.1f}",
                        f"{l['erro_rms_km']:.1f}", f"{l['erro_mediano_km']:.1f}",
                        f"{l['erro_max_km']:.1f}", f"{l['erro_rms_convergidos_km']:.1f}",
                        f"{l['taxa_convergencia_pct']:.1f}"])


def grafico_correlacao(linhas: List[Dict[str, Any]], aleatorias: np.ndarray, caminho: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.5))

    sc = ax.scatter(aleatorias[:, 2], aleatorias[:, 1], c=aleatorias[:, 0], cmap="viridis",
                    s=18, alpha=0.6, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Leque angular dos servidores (°)")

    for l, (_, cor) in zip(linhas, GEOMETRIAS):
        ax.scatter(l["cond2"], l["pdop"], s=260, marker="*", color=cor, edgecolors="k",
                   zorder=5, label=f"{l['geometria']}: PDOP {l['pdop']:.1f}, κ {l['cond2']:.1f}")

    r = np.corrcoef(np.log10(aleatorias[:, 2]), np.log10(aleatorias[:, 1]))[0, 1]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Número de condição $\kappa_2(G)$")
    ax.set_ylabel("PDOP")
    ax.set_title("Exp03: PDOP × κ₂(G) para redes de 8 servidores em volta de São Paulo\n"
                 f"{len(aleatorias)} redes aleatórias; correlação entre os logs: r = {r:.3f}",
                 fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_mapas(redes: List[np.ndarray], linhas: List[Dict[str, Any]], caminho: str) -> None:
    fig, eixos = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, srv, l, (_, cor) in zip(eixos, redes, linhas, GEOMETRIAS):
        for lat, lon in srv:
            ax.plot([LON_REAL, lon], [LAT_REAL, lat], color=cor, lw=0.8, alpha=0.5)
        ax.scatter(srv[:, 1], srv[:, 0], marker="^", s=70, color=cor, edgecolors="k", zorder=3)
        ax.scatter(LON_REAL, LAT_REAL, marker="*", s=250, c="gold", edgecolors="k", zorder=4)
        ax.set_title(f"{l['geometria']}\nPDOP = {l['pdop']:.2f} | erro mediano = "
                     f"{l['erro_mediano_km']:.0f} km | convergiu {l['taxa_convergencia_pct']:.0f}%",
                     fontsize=10)
        ax.set_xlabel("Longitude (°)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
    eixos[0].set_ylabel("Latitude (°)")
    fig.suptitle("Exp03: as três geometrias (estrela = alvo em São Paulo)", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    rng = np.random.default_rng(SEED)

    sigma_km = velocidade_gauss_newton(V_KM_POR_MS) * SIGMA_MS
    redes = gerar_redes(rng)
    linhas = []
    for (nome, _), srv in zip(GEOMETRIAS, redes):
        linha = {"geometria": nome}
        linha.update(dop_from_geometry(LAT_REAL, LON_REAL, srv))
        linha["erro_previsto_km"] = sigma_km * linha["pdop"]
        linha.update(erro_de_localizacao(srv))
        linhas.append(linha)

    aleatorias = redes_aleatorias(rng)

    arquivos = {
        "tabela": os.path.join(DIR_RESULTADOS, "exp03_tabela_dop.csv"),
        "correlacao": os.path.join(DIR_RESULTADOS, "exp03_correlacao_pdop_cond.png"),
        "mapas": os.path.join(DIR_RESULTADOS, "exp03_geometrias_mapa.png"),
    }
    salvar_tabela(linhas, arquivos["tabela"])
    grafico_correlacao(linhas, aleatorias, arquivos["correlacao"])
    grafico_mapas(redes, linhas, arquivos["mapas"])

    print("=== Exp03: geometria e DOP ===")
    print(f"σ = {SIGMA_MS} ms (≈ {sigma_km:.0f} km de distância) | {N_RUIDO} realizações do ruído\n")
    for l in linhas:
        print(f"- {l['geometria']:<22} PDOP = {l['pdop']:6.2f} | κ2 = {l['cond2']:6.2f} | "
              f"previsto σ·PDOP = {l['erro_previsto_km']:6.0f} km | "
              f"RMS = {l['erro_rms_km']:6.0f} km | mediano = {l['erro_mediano_km']:5.0f} km | "
              f"convergiu {l['taxa_convergencia_pct']:.0f}%")
    print("\nArquivos gerados:")
    for caminho in arquivos.values():
        print(f"  {os.path.relpath(caminho, RAIZ)}")


if __name__ == "__main__":
    main()
