#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento 5: geolocalização com os pings reais (data/historico_pings.csv).

Usa-se o RTT mínimo de cada servidor, a medida menos afetada por fila e
congestionamento. A posição verdadeira é aproximada pelo Marco Zero de São Paulo.

A varredura de v usa o resíduo final, que não depende de saber a resposta,
para escolher a velocidade só com os dados. Menor resíduo não é o mesmo que
menor distância ao Marco Zero; os dois aparecem no gráfico.

No cenário A (v = 100) o Gauss-Newton não converge. O CSV traz também o mínimo
de referência do SciPy: para v alto ele cai exatamente sobre os servidores de
São Paulo, onde d_i não é diferenciável e o Gauss-Newton não tem como convergir.

Os RTTs têm resolução de 1 ms (≈ 50 km com v = 50), o que limita a precisão.
"""

import csv
import os
import sys
from typing import Any, Dict, List

import numpy as np
import matplotlib
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RAIZ)

from src.geo import haversine
from src.gauss_newton import gauss_newton
from src.dop import dop_from_geometry
from src.synthetic import ponto_destino

ARQUIVO_PINGS = os.path.join(RAIZ, "data", "historico_pings.csv")
ARQUIVO_SERVIDORES = os.path.join(RAIZ, "data", "servers.csv")
DIR_RESULTADOS = os.path.join(RAIZ, "results")

LAT_SP, LON_SP = -23.5505, -46.6333

# Servidores em outros continentes ficam de fora: o caminho por cabo submarino
# não segue a distância de círculo máximo
PAISES_AMERICA_DO_SUL = {"BR", "AR", "UY", "PY", "CL", "BO", "PE", "EC", "CO", "VE"}

CENARIO_CALIBRADO = "B (calibrado)"
TESTES = [("A (nominal)", 100.0, "#d95f02"), (CENARIO_CALIBRADO, 50.0, "#1f5fbf")]
CHUTE_LAT, CHUTE_LON, CHUTE_B_MS = -15.7975, -47.8919, 5.0
VARREDURA_V = np.arange(30.0, 100.5, 1.0)


def carregar_servidores(caminho_servidores: str, caminho_pings: str) -> List[Dict[str, Any]]:
    """Coordenadas, cidade e país vêm de servers.csv; o RTT mínimo, do histórico de pings."""
    servidores: Dict[str, Dict[str, Any]] = {}
    with open(caminho_servidores, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha["status"] != "Confirmado":
                continue
            cidade, pais = linha["city"].rsplit(" - ", 1)
            servidores[linha["name"]] = {
                "nome": linha["name"], "lat": float(linha["lat"]), "lon": float(linha["lon"]),
                "cidade": cidade, "pais": pais, "rtt_min": float("inf"), "n_rodadas": 0}

    with open(caminho_pings, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            s = servidores.get(linha["server_name"])
            if s is None or not linha["min_rtt_ms"] or int(linha["received"]) == 0:
                continue
            s["rtt_min"] = min(s["rtt_min"], float(linha["min_rtt_ms"]))
            s["n_rodadas"] += 1

    return [s for s in servidores.values() if s["n_rodadas"] > 0]


def localizar(coords: np.ndarray, rtt: np.ndarray, v: float) -> Dict[str, Any]:
    # β está em km no modelo: β0 = v · b0
    chute = np.array([CHUTE_LAT, CHUTE_LON, v * CHUTE_B_MS])
    res = gauss_newton(coords, rtt, chute, v=v)
    return {
        "res": res,
        "erro_km": float(haversine(res.lat, res.lon, LAT_SP, LON_SP)),
        "residuo_km": float(np.linalg.norm(res.final_residuals)),
        "residuo_rms_km": float(np.sqrt(np.mean(res.final_residuals ** 2))),
        "chute": chute,
    }


def minimo_global_referencia(coords: np.ndarray, rtt: np.ndarray, v: float) -> Dict[str, float]:
    """
    Referência para a varredura, independente do Gauss-Newton do projeto: mínimo de
    ‖r‖ pelo least_squares do SciPy, partindo de Brasília e de cada servidor
    (pontos de partida que não usam a resposta).
    """
    def residuos(x: np.ndarray) -> np.ndarray:
        return haversine(x[0], x[1], coords[:, 0], coords[:, 1]) + x[2] - v * rtt

    partidas = [(CHUTE_LAT, CHUTE_LON)] + [(lat + 0.5, lon + 0.5) for lat, lon in coords]
    melhor = min((least_squares(residuos, [lat, lon, v * CHUTE_B_MS]) for lat, lon in partidas),
                 key=lambda sol: sol.cost)
    return {"lat": float(melhor.x[0]), "lon": float(melhor.x[1]), "b_ms": float(melhor.x[2] / v),
            "residuo_km": float(np.linalg.norm(melhor.fun)),
            "erro_km": float(haversine(melhor.x[0], melhor.x[1], LAT_SP, LON_SP))}


def salvar_resumo(testes: List[Dict[str, Any]], n_servidores: int, pdop: float, caminho: str) -> None:
    campos = ["cenario", "v_km_ms", "lat_estimada", "lon_estimada", "bias_estimado_ms",
              "erro_marco_zero_km", "iteracoes", "residuo_final", "convergiu",
              "n_servidores", "pdop_rede", "ref_lat", "ref_lon", "ref_bias_ms",
              "ref_erro_marco_zero_km", "ref_residuo_final"]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(campos)
        for t in testes:
            r = t["res"]
            w.writerow([t["nome"], t["v"], f"{r.lat:.4f}", f"{r.lon:.4f}",
                        f"{r.beta_km / t['v']:.2f}", f"{t['erro_km']:.1f}", r.n_iter,
                        f"{t['residuo_km']:.1f}", r.converged, n_servidores, f"{pdop:.3f}",
                        f"{t['ref']['lat']:.4f}", f"{t['ref']['lon']:.4f}", f"{t['ref']['b_ms']:.2f}",
                        f"{t['ref']['erro_km']:.1f}", f"{t['ref']['residuo_km']:.1f}"])


def salvar_residuos(servidores: List[Dict[str, Any]], testes: List[Dict[str, Any]], caminho: str) -> None:
    campos = ["servidor", "lat", "lon", "n_rodadas", "rtt_min_ms", "distancia_real_km"]
    campos += [f"residuo_v{t['v']:.0f}_km" for t in testes]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(campos)
        for i, s in enumerate(servidores):
            linha = [s["nome"], s["lat"], s["lon"], s["n_rodadas"], s["rtt_min"],
                     f"{haversine(LAT_SP, LON_SP, s['lat'], s['lon']):.1f}"]
            linha += [f"{t['res'].final_residuals[i]:.1f}" for t in testes]
            w.writerow(linha)


def circulo(lat: float, lon: float, raio_km: float) -> np.ndarray:
    az = np.linspace(0.0, 360.0, 181)
    lats, lons = ponto_destino(lat, lon, az, np.full_like(az, raio_km))
    return np.column_stack([lats, lons])


def grafico_mapa(servidores: List[Dict[str, Any]], excluidos: List[Dict[str, Any]],
                 testes: List[Dict[str, Any]], caminho: str) -> None:
    calibrado = next(t for t in testes if t["nome"] == CENARIO_CALIBRADO)
    v, beta = calibrado["v"], calibrado["res"].beta_km

    fig, (ax_g, ax_z) = plt.subplots(1, 2, figsize=(15, 7))
    for ax in (ax_g, ax_z):
        # Círculo de alcance: distância implícita pelo RTT, d_i = v·t_i - β
        for s in servidores:
            raio = v * s["rtt_min"] - beta
            if raio > 0:
                c = circulo(s["lat"], s["lon"], raio)
                ax.plot(c[:, 1], c[:, 0], color="#1f5fbf", lw=0.8, alpha=0.35)
        lats = [s["lat"] for s in servidores]
        lons = [s["lon"] for s in servidores]
        ax.scatter(lons, lats, marker="^", s=80, color="0.35", edgecolors="k", zorder=3,
                   label=f"Servidores usados ({len(servidores)})")
        ax.scatter(LON_SP, LAT_SP, marker="*", s=380, c="#d62728", edgecolors="k", zorder=6,
                   label="Marco Zero de São Paulo")
        for t, (nome, _, cor) in zip(testes, TESTES):
            r = t["res"]
            ax.scatter(r.lon, r.lat, marker="X", s=180, color=cor, edgecolors="k", zorder=7,
                       label=(f"Cenário {nome}, v = {t['v']:.0f}: erro {t['erro_km']:.0f} km"
                              if r.converged else
                              f"Cenário {nome}, v = {t['v']:.0f}: não convergiu (parou aqui)"))
        ax.scatter(testes[0]["chute"][1], testes[0]["chute"][0], marker="s", s=70,
                   facecolors="none", edgecolors="k", zorder=5, label="Chute inicial (Brasília)")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(True, alpha=0.3)

    for s in servidores:
        if haversine(LAT_SP, LON_SP, s["lat"], s["lon"]) < 150.0:
            continue  # amontoados em cima do alvo; aparecem no zoom
        ax_g.annotate(s["cidade"], (s["lon"], s["lat"]),
                      textcoords="offset points", xytext=(5, 5), fontsize=7)
    ax_g.set_xlim(-66, -34)
    ax_g.set_ylim(-40, 0)
    ax_g.set_aspect("equal")
    ax_g.set_title("Servidores e círculos de alcance (v = 50)", fontsize=11)
    ax_g.legend(fontsize=8, loc="upper left")

    ax_z.set_xlim(LON_SP - 2.5, LON_SP + 2.5)
    ax_z.set_ylim(LAT_SP - 2.0, LAT_SP + 2.0)
    ax_z.set_aspect("equal")
    ax_z.set_title("Zoom em São Paulo", fontsize=11)

    nota = f"Excluídos (fora da América do Sul): {', '.join(s['nome'] for s in excluidos)}" if excluidos else ""
    fig.suptitle(f"Exp05: localização com pings reais (RTT mínimo por servidor)\n{nota}", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_residuos(servidores: List[Dict[str, Any]], calibrado: Dict[str, Any], caminho: str) -> None:
    """
    Com r_i = d_i + β - v·t_i, um desvio de rota aumenta t_i e deixa r_i negativo:
    o RTT é maior do que a distância em linha reta explicaria.
    """
    r = calibrado["res"].final_residuals
    ordem = np.argsort(r)
    nomes = [servidores[i]["nome"] for i in ordem]
    valores = r[ordem]
    cores = np.where(valores < 0, "#d95f02", "#1f5fbf")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(nomes, valores, color=cores, edgecolor="k", lw=0.5)
    ax.axvline(0, color="k", lw=1)
    for y, val in enumerate(valores):
        ax.text(val + (6 if val >= 0 else -6), y, f"{val:+.0f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=8)
    margem = max(abs(valores.min()), abs(valores.max())) * 1.25
    ax.set_xlim(-margem, margem)
    ax.set_xlabel(r"Resíduo final $r_i = d_i + \beta - v\,t_i$  (km)")
    ax.set_title(f"Exp05: resíduo por servidor no cenário {calibrado['nome']} (v = {calibrado['v']:.0f})\n"
                 "laranja: RTT maior que o esperado (rota mais longa)  |  "
                 "azul: RTT menor que o esperado", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_calibracao(varredura: List[Dict[str, Any]], caminho: str) -> None:
    """
    Do Gauss-Newton só entram os pontos em que ele convergiu. Nos outros ele entra
    em ciclo entre dois pontos (o limite de passo de 15° alterna o sinal do passo)
    ou para por divergência, às vezes a centenas de km de SP. A curva tracejada
    (SciPy) mostra o mínimo nessa faixa; para v alto ele cai sobre os servidores de
    São Paulo, onde d_i não é diferenciável.
    """
    conv = np.array([p["convergiu"] for p in varredura])
    v = np.array([p["v"] for p in varredura])
    residuo = np.array([p["residuo_km"] for p in varredura])
    erro = np.array([p["erro_km"] for p in varredura])
    residuo_ref = np.array([p["residuo_ref_km"] for p in varredura])
    erro_ref = np.array([p["erro_ref_km"] for p in varredura])
    v_otimo = v[np.argmin(residuo_ref)]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(v, residuo_ref, "--", color="#7570b3", lw=1.2, alpha=0.7,
             label="‖r‖ mínimo (referência SciPy)")
    ax1.plot(v[conv], residuo[conv], "-o", color="#7570b3", ms=4,
             label="‖r‖ final do Gauss-Newton (não usa a resposta)")
    ax1.set_xlabel("Velocidade efetiva v (km por ms de RTT)")
    ax1.set_ylabel("‖r‖ final (km)", color="#7570b3")
    ax1.axvline(v_otimo, color="#7570b3", ls="--", lw=1)
    ax1.text(v_otimo + 0.8, residuo_ref.min() * 0.97, f"mínimo do resíduo: v = {v_otimo:.1f}",
             color="#7570b3", fontsize=9, va="top")

    ax2 = ax1.twinx()
    ax2.plot(v, erro_ref, "--", color="#d95f02", lw=1.2, alpha=0.7,
             label="Distância ao Marco Zero (referência SciPy)")
    ax2.plot(v[conv], erro[conv], "-s", color="#d95f02", ms=4,
             label="Distância ao Marco Zero (Gauss-Newton)")
    ax2.set_ylabel("Distância ao Marco Zero (km)", color="#d95f02")

    if (~conv).any():
        meio_passo = (v[1] - v[0]) / 2
        ax1.axvspan(v[~conv].min() - meio_passo, v.max() + meio_passo, color="0.9", zorder=0,
                    label="Gauss-Newton não convergiu")

    linhas = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    rotulos = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(linhas, rotulos, fontsize=8, loc="upper center")
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Exp05: calibração da velocidade efetiva com os dados reais", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(DIR_RESULTADOS, exist_ok=True)

    todos = carregar_servidores(ARQUIVO_SERVIDORES, ARQUIVO_PINGS)
    servidores = [s for s in todos if s["pais"] in PAISES_AMERICA_DO_SUL]
    excluidos = [s for s in todos if s["pais"] not in PAISES_AMERICA_DO_SUL]
    coords = np.array([[s["lat"], s["lon"]] for s in servidores])
    rtt = np.array([s["rtt_min"] for s in servidores])
    pdop = dop_from_geometry(LAT_SP, LON_SP, coords)["pdop"]

    testes = []
    for nome, v, _ in TESTES:
        t = localizar(coords, rtt, v)
        t.update({"nome": nome, "v": v, "ref": minimo_global_referencia(coords, rtt, v)})
        testes.append(t)

    varredura = []
    for v in VARREDURA_V:
        t = localizar(coords, rtt, v)
        ref = minimo_global_referencia(coords, rtt, v)
        varredura.append({"v": float(v), "residuo_km": t["residuo_km"], "erro_km": t["erro_km"],
                          "convergiu": t["res"].converged, "residuo_ref_km": ref["residuo_km"],
                          "erro_ref_km": ref["erro_km"]})

    arquivos = {
        "resumo": os.path.join(DIR_RESULTADOS, "exp05_resumo_real.csv"),
        "residuos": os.path.join(DIR_RESULTADOS, "exp05_residuos_por_servidor.csv"),
        "mapa": os.path.join(DIR_RESULTADOS, "exp05_mapa_final.png"),
        "grafico_residuos": os.path.join(DIR_RESULTADOS, "exp05_residuos_servidores.png"),
        "calibracao": os.path.join(DIR_RESULTADOS, "exp05_calibracao_v.png"),
    }
    salvar_resumo(testes, len(servidores), pdop, arquivos["resumo"])
    salvar_residuos(servidores, testes, arquivos["residuos"])
    grafico_mapa(servidores, excluidos, testes, arquivos["mapa"])
    grafico_residuos(servidores, next(t for t in testes if t["nome"] == CENARIO_CALIBRADO),
                     arquivos["grafico_residuos"])
    grafico_calibracao(varredura, arquivos["calibracao"])

    n_rodadas = max(s["n_rodadas"] for s in todos)
    print("=== Exp05: dados reais ===")
    print(f"{len(todos)} servidores, até {n_rodadas} rodadas válidas por servidor | "
          f"{len(servidores)} usados (América do Sul) | PDOP da rede em SP = {pdop:.2f}\n")
    for t in testes:
        r = t["res"]
        print(f"- {t['nome']:<9} v = {t['v']:5.1f} | ({r.lat:8.3f}, {r.lon:8.3f}) | "
              f"{'convergiu' if r.converged else 'NAO convergiu'} em {r.n_iter} it. | "
              f"b = {r.beta_km / t['v']:6.2f} ms | ‖r‖ = {t['residuo_km']:7.1f} km | "
              f"distância ao Marco Zero = {t['erro_km']:7.1f} km")
        ref = t["ref"]
        print(f"    referência SciPy: ({ref['lat']:8.3f}, {ref['lon']:8.3f}) | b = {ref['b_ms']:6.2f} ms | "
              f"‖r‖ = {ref['residuo_km']:7.1f} km | distância ao Marco Zero = {ref['erro_km']:7.1f} km")
    melhor = min(varredura, key=lambda p: p["residuo_ref_km"])
    sem_convergir = [p["v"] for p in varredura if not p["convergiu"]]
    print(f"\nVarredura: menor resíduo em v = {melhor['v']:.1f} "
          f"(‖r‖ = {melhor['residuo_ref_km']:.1f} km, distância ao Marco Zero = "
          f"{melhor['erro_ref_km']:.1f} km)")
    if sem_convergir:
        print(f"Gauss-Newton não convergiu para v de {min(sem_convergir):g} a {max(sem_convergir):g} "
              f"({len(sem_convergir)} de {len(varredura)} valores)")
    print("\nArquivos gerados:")
    for caminho in arquivos.values():
        print(f"  {os.path.relpath(caminho, RAIZ)}")


if __name__ == "__main__":
    main()
