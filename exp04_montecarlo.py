#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento 4: validação de Monte Carlo de Erro_RMS ≈ σ_km · PDOP.

σ_km = (v/2) · σ_ms é o ruído convertido em distância (convenção de
src/synthetic.py). A previsão vem do modelo linearizado, por isso deixa de
valer quando o erro fica grande perto da distância aos servidores.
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
from src.dop import dop_metrics, jacobian_tangent_km
from src.synthetic import (
    generate_synthetic_network,
    simulate_rtt,
    ponto_destino,
    servers_to_array,
    velocidade_gauss_newton,
)

LAT_REAL, LON_REAL = -23.5505, -46.6333
B_REAL_MS = 5.0
V_KM_POR_MS = 100.0
N_SERVIDORES = 8
RAIO_KM = 2500.0
SEED = 42

SIGMAS_MS = [0.5, 1.0, 2.0, 5.0, 10.0]
N_SIMULACOES = 1000
# Brasília com b = 5 ms; β está em km, por isso β0 = v_gn · b
CHUTE = np.array([-15.7975, -47.8919, velocidade_gauss_newton(V_KM_POR_MS) * B_REAL_MS])

GEOMETRIAS = [("Boa (360°)", 360.0, "#1b9e77"),
              ("Leque 180°", 180.0, "#7570b3"),
              ("Leque 90°", 90.0, "#d95f02")]

DIR_RESULTADOS = os.path.join(RAIZ, "results")


def gerar_rede(leque_deg: float, rng: np.random.Generator) -> np.ndarray:
    if leque_deg >= 360.0:
        return servers_to_array(generate_synthetic_network(
            LAT_REAL, LON_REAL, n_servers=N_SERVIDORES, radius_km=RAIO_KM,
            geometry="good", seed=SEED))
    azimutes = np.linspace(0.0, leque_deg, N_SERVIDORES) + rng.uniform(-3.0, 3.0, N_SERVIDORES)
    distancias = rng.uniform(0.6, 1.0, N_SERVIDORES) * RAIO_KM
    lats, lons = ponto_destino(LAT_REAL, LON_REAL, azimutes % 360.0, distancias)
    return np.column_stack([lats, lons])


def simular(servidores: np.ndarray, sigma_ms: float, semente_base: int) -> Dict[str, Any]:
    v_gn = velocidade_gauss_newton(V_KM_POR_MS)
    erros = np.empty(N_SIMULACOES)
    convergiu = np.zeros(N_SIMULACOES, dtype=bool)
    for k in range(N_SIMULACOES):
        rtt = simulate_rtt(servidores, LAT_REAL, LON_REAL, target_b_ms=B_REAL_MS,
                           v_km_per_ms=V_KM_POR_MS, noise_std_ms=sigma_ms,
                           seed=semente_base + k)
        res = gauss_newton(servidores, rtt, CHUTE, v=v_gn)
        convergiu[k] = res.converged
        erros[k] = haversine(res.lat, res.lon, LAT_REAL, LON_REAL)
    return {"erros": erros, "convergiu": convergiu}


def estatisticas(r: Dict[str, Any]) -> Dict[str, float]:
    """
    Só os casos que convergiram. Erro padrão do RMS pelo método delta:
    EP(RMS) ≈ desvio(e²) / (2 · RMS · sqrt(n)).
    """
    e = r["erros"][r["convergiu"]]
    taxa = 100.0 * float(r["convergiu"].mean())
    if e.size == 0:
        nan = float("nan")
        return {"rms": nan, "rms_ep": nan, "medio": nan, "mediano": nan, "p95": nan, "taxa": taxa}
    rms = float(np.sqrt(np.mean(e ** 2)))
    return {
        "rms": rms,
        "rms_ep": float(np.std(e ** 2, ddof=1) / (2.0 * rms * np.sqrt(e.size))) if e.size > 1 else float("nan"),
        "medio": float(np.mean(e)),
        "mediano": float(np.median(e)),
        "p95": float(np.percentile(e, 95)),
        "taxa": taxa,
    }


def erros_modelo_linear(servidores: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Erro horizontal do modelo linearizado com σ_km = 1: δ = (G^T G)^-1 G^T ε."""
    G = jacobian_tangent_km(LAT_REAL, LON_REAL, servidores)
    pseudo_inversa = np.linalg.solve(G.T @ G, G.T)
    ruido = rng.standard_normal((len(servidores), n))
    delta = pseudo_inversa @ ruido
    return np.hypot(delta[0], delta[1])


def salvar_csv(linhas: List[Dict[str, Any]], caminho: str) -> None:
    campos = ["geometria", "sigma_ms", "sigma_km", "pdop", "erro_teorico_km", "erro_rms_km",
              "erro_medio_km", "p50_km", "p95_km", "taxa_convergencia", "erro_rms_ep_km"]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(campos)
        for l in linhas:
            w.writerow([l["geometria"], l["sigma_ms"], f"{l['sigma_km']:.1f}", f"{l['pdop']:.4f}",
                        f"{l['previsto']:.1f}", f"{l['rms']:.1f}", f"{l['medio']:.1f}",
                        f"{l['mediano']:.1f}", f"{l['p95']:.1f}", f"{l['taxa']:.1f}",
                        f"{l['rms_ep']:.1f}"])


def grafico_teoria_vs_empirico(linhas: List[Dict[str, Any]], caminho: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    todos = np.array([[l["previsto"], l["rms"]] for l in linhas])
    lim = [todos.min() / 1.6, todos.max() * 1.6]

    ax.plot(lim, lim, "--", color="0.5", lw=1.2, label="y = x (teoria linearizada)")
    ax.fill_between(lim, [lim[0] / 1.1, lim[1] / 1.1], [lim[0] * 1.1, lim[1] * 1.1],
                    color="0.85", alpha=0.6, label="±10%")

    for nome, _, cor in GEOMETRIAS:
        pts = [l for l in linhas if l["geometria"] == nome]
        x = [l["previsto"] for l in pts]
        y = [l["rms"] for l in pts]
        ep = [1.96 * l["rms_ep"] for l in pts]
        ax.errorbar(x, y, yerr=ep, fmt="-o", color=cor, ms=7, lw=1.5, capsize=3,
                    label=f"{nome} (PDOP = {pts[0]['pdop']:.2f})")
        for l in pts:
            ax.annotate(f"σ={l['sigma_ms']:g}", (l["previsto"], l["rms"]), textcoords="offset points",
                        xytext=(7, -11), fontsize=7, color=cor)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Erro previsto  $\sigma_{km} \cdot$ PDOP  (km)")
    ax.set_ylabel(r"Erro RMS empírico do Gauss-Newton (km)")
    ax.set_title(f"Exp04: Monte Carlo ({N_SIMULACOES} simulações por ponto)\n"
                 "σ em ms; σ_km = 50 km por ms de ruído; barras = IC de 95% do RMS", fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_distribuicao(resultados: Dict[str, Dict[float, Dict[str, Any]]],
                         lineares: Dict[str, np.ndarray], pdops: Dict[str, float],
                         caminho: str) -> None:
    escolhidas = [GEOMETRIAS[0], GEOMETRIAS[2]]
    sigma_km = {s: velocidade_gauss_newton(V_KM_POR_MS) * s for s in SIGMAS_MS}
    cores_sigma = plt.cm.plasma(np.linspace(0.0, 0.85, len(SIGMAS_MS)))

    fig, eixos = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    bins = np.linspace(0, 6, 41)
    for ax, (nome, _, _) in zip(eixos, escolhidas):
        # Erro dividido por σ_km·PDOP: no modelo linear a distribuição não depende de σ
        ax.hist(lineares[nome] / pdops[nome], bins=bins, density=True, histtype="stepfilled",
                color="0.85", label="Modelo linearizado (referência)")
        for sigma, cor in zip(SIGMAS_MS, cores_sigma):
            r = resultados[nome][sigma]
            e = r["erros"][r["convergiu"]] / (sigma_km[sigma] * pdops[nome])
            ax.hist(np.clip(e, 0, bins[-1]), bins=bins, density=True, histtype="step", lw=1.6,
                    color=cor, label=f"σ = {sigma:g} ms")
        ax.set_yscale("log")
        ax.set_xlabel(r"Erro / ($\sigma_{km} \cdot$ PDOP)   (última barra = 6 ou mais)")
        ax.set_title(f"{nome} (PDOP = {pdops[nome]:.2f})", fontsize=11)
        ax.grid(True, alpha=0.3)
    eixos[0].legend(fontsize=9, loc="upper right")
    eixos[0].set_ylabel("Densidade (escala log)")
    fig.suptitle("Exp04: distribuição dos erros de localização normalizados", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    rng = np.random.default_rng(SEED)

    linhas, resultados, lineares, pdops = [], {}, {}, {}
    for i_geo, (nome, leque, _) in enumerate(GEOMETRIAS):
        srv = gerar_rede(leque, rng)
        pdop = dop_metrics(jacobian_tangent_km(LAT_REAL, LON_REAL, srv))["pdop"]
        pdops[nome] = pdop
        lineares[nome] = erros_modelo_linear(srv, 200_000, rng)
        resultados[nome] = {}
        for i_sigma, sigma in enumerate(SIGMAS_MS):
            # Ruído independente para cada (geometria, σ): com as mesmas sementes os
            # pontos de σ diferentes seriam a mesma amostra reescalada
            bloco = i_geo * len(SIGMAS_MS) + i_sigma
            r = simular(srv, sigma, semente_base=SEED + 1000 + bloco * N_SIMULACOES)
            resultados[nome][sigma] = r
            sigma_km = velocidade_gauss_newton(V_KM_POR_MS) * sigma
            linhas.append({"geometria": nome, "pdop": pdop, "sigma_ms": sigma,
                           "sigma_km": sigma_km, "previsto": sigma_km * pdop,
                           **estatisticas(r)})

    arquivos = {
        "tabela": os.path.join(DIR_RESULTADOS, "exp04_resumo_montecarlo.csv"),
        "teoria": os.path.join(DIR_RESULTADOS, "exp04_montecarlo_teoria_vs_empirico.png"),
        "distribuicao": os.path.join(DIR_RESULTADOS, "exp04_distribuicao_erros.png"),
    }
    salvar_csv(linhas, arquivos["tabela"])
    grafico_teoria_vs_empirico(linhas, arquivos["teoria"])
    grafico_distribuicao(resultados, lineares, pdops, arquivos["distribuicao"])

    print(f"=== Exp04: Monte Carlo ({N_SIMULACOES} simulações por ponto) ===\n")
    for l in linhas:
        print(f"- {l['geometria']:<11} PDOP = {l['pdop']:5.2f} | σ = {l['sigma_ms']:4.1f} ms | "
              f"previsto = {l['previsto']:7.1f} km | RMS = {l['rms']:7.1f} km | "
              f"razão = {l['rms'] / l['previsto']:.3f} ± {1.96 * l['rms_ep'] / l['previsto']:.3f} | "
              f"convergiu {l['taxa']:.1f}%")
    print("\nArquivos gerados:")
    for caminho in arquivos.values():
        print(f"  {os.path.relpath(caminho, RAIZ)}")


if __name__ == "__main__":
    main()
