#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento 2: equações normais vs. QR, em float32 e float64.

Teoria: erro relativo ≈ ε κ no QR e ≈ ε κ² nas equações normais, então as
normais em float32 quebram perto de κ ≈ 1/sqrt(ε_32) ≈ 10^3.5.
"""

import csv
import os
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RAIZ)

from src.solvers import solve_normal, solve_qr, cond2

M, N = 8, 3
KAPPAS = np.logspace(0, 10, 41)
N_REPETICOES = 20
SEED = 42

EPS32 = float(np.finfo(np.float32).eps)
EPS64 = float(np.finfo(np.float64).eps)
KAPPA_CRITICO_32 = 1.0 / np.sqrt(EPS32)

METODOS: List[Tuple[str, Callable, type, str, str]] = [
    ("Normais float32", solve_normal, np.float32, "#d95f02", "o"),
    ("QR float32", solve_qr, np.float32, "#1b9e77", "s"),
    ("Normais float64", solve_normal, np.float64, "#d95f02", "o"),
    ("QR float64", solve_qr, np.float64, "#1b9e77", "s"),
]

DIR_RESULTADOS = os.path.join(RAIZ, "results")


def matriz_com_condicionamento(kappa: float, rng: np.random.Generator) -> np.ndarray:
    """G = U Σ V^T com valores singulares de 1 até 1/κ, logo κ_2(G) = κ."""
    U, _ = np.linalg.qr(rng.standard_normal((M, N)))
    V, _ = np.linalg.qr(rng.standard_normal((N, N)))
    sigma = np.logspace(0, -np.log10(kappa), N)
    return U @ np.diag(sigma) @ V.T


def erro_relativo(metodo: Callable, dtype: type, G: np.ndarray, r: np.ndarray,
                  delta_exato: np.ndarray) -> float:
    try:
        with np.errstate(all="ignore"):
            delta = np.asarray(metodo(G, r, dtype=dtype), dtype=np.float64)
    except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
        return float("nan")
    if not np.all(np.isfinite(delta)):
        return float("nan")
    return float(np.linalg.norm(delta - delta_exato) / np.linalg.norm(delta_exato))


def rodar() -> Dict[str, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    erros = {nome: np.full((len(KAPPAS), N_REPETICOES), np.nan) for nome, *_ in METODOS}
    kappa_medido = np.zeros((len(KAPPAS), N_REPETICOES))

    for i, kappa in enumerate(KAPPAS):
        for j in range(N_REPETICOES):
            G = matriz_com_condicionamento(kappa, rng)
            delta_exato = rng.standard_normal(N)
            r = -G @ delta_exato
            kappa_medido[i, j] = cond2(G)
            for nome, metodo, dtype, *_ in METODOS:
                erros[nome][i, j] = erro_relativo(metodo, dtype, G, r, delta_exato)

    resumo = {}
    for nome in erros:
        e = erros[nome]
        falhas = ~np.isfinite(e)
        # Falha conta como erro infinito: se metade ou mais falhou, a mediana vira inf
        mediana = np.median(np.where(falhas, np.inf, e), axis=1)
        resumo[nome] = {"mediana": mediana, "falhas": falhas.sum(axis=1)}
    resumo["_kappa_medido"] = {"mediana": np.median(kappa_medido, axis=1)}
    return resumo


def salvar_csv(resumo: Dict[str, Dict[str, np.ndarray]], caminho: str) -> None:
    nomes = [nome for nome, *_ in METODOS]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cab = ["kappa_alvo", "kappa_medido"]
        for nome in nomes:
            chave = nome.lower().replace(" ", "_")
            cab += [f"erro_{chave}", f"falhas_{chave}"]
        w.writerow(cab)
        for i, kappa in enumerate(KAPPAS):
            linha = [f"{kappa:.4e}", f"{resumo['_kappa_medido']['mediana'][i]:.4e}"]
            for nome in nomes:
                linha += [f"{resumo[nome]['mediana'][i]:.4e}", int(resumo[nome]["falhas"][i])]
            w.writerow(linha)


def grafico(resumo: Dict[str, Dict[str, np.ndarray]], caminho: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.5))

    for nome, _, dtype, cor, marcador in METODOS:
        cheio = dtype == np.float64
        e = resumo[nome]["mediana"]
        ax.loglog(KAPPAS, np.where(np.isfinite(e), e, np.nan), "-" if cheio else "--",
                  marker=marcador, ms=5, lw=2, color=cor,
                  markerfacecolor=cor if cheio else "white", label=nome)
        falhou = ~np.isfinite(e)
        if falhou.any():
            marca, altura = ("x", 25.0) if dtype == np.float32 else ("+", 4.0)
            ax.scatter(KAPPAS[falhou], np.full(falhou.sum(), altura), marker=marca,
                       color=cor, s=55, lw=2, zorder=5,
                       label=f"{nome}: Cholesky falhou")

    k = KAPPAS
    for eps in (EPS32, EPS64):
        ax.loglog(k, eps * k, ":", color="0.45", lw=1)
        ax.loglog(k, eps * k ** 2, ":", color="0.75", lw=1)
    rotulos = [(10 ** 5.6, EPS32 * 10 ** 5.6, "ε₃₂·κ", "0.35"),
               (10 ** 9.3, EPS64 * 10 ** 9.3, "ε₆₄·κ", "0.35"),
               (10 ** 0.4, EPS32 * 10 ** 0.8 * 6, "ε₃₂·κ²", "0.55"),
               (10 ** 2.2, EPS64 * 10 ** 4.4, "ε₆₄·κ²", "0.55")]
    for x, y, txt, cor in rotulos:
        ax.text(x, y * 2.5, txt, fontsize=8, color=cor)

    ax.axvline(KAPPA_CRITICO_32, color="#d95f02", ls="-.", lw=1.2, alpha=0.8)
    ax.text(KAPPA_CRITICO_32 / 1.25, 1.5e-9,
            rf"$\kappa = 1/\sqrt{{\varepsilon_{{32}}}} \approx 10^{{{np.log10(KAPPA_CRITICO_32):.1f}}}$",
            color="#d95f02", fontsize=9, rotation=90, va="bottom", ha="right")

    ax.set_ylim(1e-17, 1e2)
    ax.set_xlabel(r"Número de condição $\kappa_2(G)$")
    ax.set_ylabel(r"Erro relativo $\|\delta - \delta^*\| \,/\, \|\delta^*\|$")
    ax.set_title("Exp02: equações normais vs. QR (Householder), float32 e float64\n"
                 f"G com {M}×{N}, mediana de {N_REPETICOES} matrizes por κ; "
                 "marcas no topo = Cholesky falhou em metade ou mais das matrizes",
                 fontsize=11)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def kappa_de_quebra(resumo: Dict[str, Dict[str, np.ndarray]], nome: str, limiar: float = 1e-2) -> float:
    e = resumo[nome]["mediana"]
    ruim = ~np.isfinite(e) | (e > limiar)
    return float(KAPPAS[np.argmax(ruim)]) if ruim.any() else float("inf")


def main() -> None:
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    resumo = rodar()

    caminho_png = os.path.join(DIR_RESULTADOS, "exp02_normais_vs_qr.png")
    caminho_csv = os.path.join(DIR_RESULTADOS, "exp02_normais_vs_qr.csv")
    grafico(resumo, caminho_png)
    salvar_csv(resumo, caminho_csv)

    print("=== Exp02: equações normais vs. QR ===")
    print(f"ε32 = {EPS32:.2e} | ε64 = {EPS64:.2e} | 1/sqrt(ε32) = {KAPPA_CRITICO_32:.0f}\n")
    print("κ a partir do qual o erro mediano passa de 1% (ou o método falha):")
    for nome, *_ in METODOS:
        k = kappa_de_quebra(resumo, nome)
        txt = "não quebrou até 1e10" if np.isinf(k) else f"κ ≈ 1e{np.log10(k):.2f}"
        print(f"  {nome:<16} {txt}")
    print(f"\nArquivos gerados:\n  {os.path.relpath(caminho_png, RAIZ)}\n  {os.path.relpath(caminho_csv, RAIZ)}")


if __name__ == "__main__":
    main()
