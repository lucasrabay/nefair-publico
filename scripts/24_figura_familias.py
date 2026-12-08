#!/usr/bin/env python
"""Figura do TCC: razão NE/SE por desfecho e sistema de ASR (gráfico de floresta).

Uso:
    uv run --with matplotlib==3.9.2 scripts/24_figura_familias.py

Lê `outputs/cross_system_v1.json` (script 22) e escreve
`outputs/figuras/familias_asr_razao.pdf` (para o LaTeX) e `.png` (para Markdown).
O matplotlib entra só na execução (`--with`), como o modal no script 19, para não
mexer no `uv.lock`. Os metadados de data e de software são removidos, então duas
execuções dão arquivos idênticos byte a byte.
"""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
ENTRADA = _ROOT / "outputs" / "cross_system_v1.json"
SAIDA = _ROOT / "outputs" / "figuras" / "familias_asr_razao"

SISTEMAS = (
    ("large_v3", "Whisper large-v3"),
    ("bp400_xlsr", "CTC bp400-xlsr"),
    ("azure", "Azure (lote)"),
)
# (chave em cross_system_v1.json, rótulo, desfecho primário do pré-registro?)
DESFECHOS = (
    ("S", "Substituição", True),
    ("chaves", "Chaves de busca", True),
    ("WER", "WER total", False),
    ("WER_sem_insercao", "WER sem inserções", False),
)
AZUL, CINZA = "#2563eb", "#9ca3af"


def fmt(v: float) -> str:
    return f"{v:.2f}".replace(".", ",")


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    from matplotlib.transforms import blended_transform_factory

    dados = json.loads(ENTRADA.read_text("utf-8"))
    cabecalhos, linhas, y = [], [], 0.0
    for chave_d, nome_d, primario in DESFECHOS:
        cabecalhos.append((y, f"{nome_d} · {'primário' if primario else 'secundário'}", primario))
        y -= 1.0
        for chave_s, nome_s in SISTEMAS:
            m = dados["sistemas"][chave_s]["medidas"][chave_d]
            lo, hi = m["ic_razao"]
            linhas.append((y, nome_s, m["razao"], lo, hi, primario))
            y -= 1.0
        y -= 0.6

    esq, dir_ = 0.40, 0.76  # margens da área do gráfico, em fração da figura
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    fig.subplots_adjust(left=esq, right=dir_, top=0.97, bottom=0.12)

    def x_eixo(x_fig: float) -> float:
        """Posição na figura -> coordenada x do eixo (para rótulos à esquerda)."""
        return (x_fig - esq) / (dir_ - esq)

    ax.set_xscale("log")
    ax.set_xlim(0.9, 1.85)
    ax.set_ylim(y + 0.9, 0.7)
    ax.axvline(1.0, color="0.45", linestyle="--", linewidth=0.8)

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for yy, texto, primario in cabecalhos:
        ax.text(
            x_eixo(0.02),
            yy,
            texto,
            transform=trans,
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="black" if primario else "0.35",
        )
    for yy, nome, razao, lo, hi, primario in linhas:
        cor = AZUL if primario else CINZA
        ax.plot([lo, hi], [yy, yy], color=cor, linewidth=1.8, solid_capstyle="butt")
        ax.plot([razao], [yy], marker="o", markersize=6, color=cor)
        ax.text(x_eixo(0.05), yy, nome, transform=trans, ha="left", va="center", fontsize=9)
        ax.text(
            1.03,
            yy,
            f"{fmt(razao)}× [{fmt(lo)}; {fmt(hi)}]",
            transform=trans,
            ha="left",
            va="center",
            fontsize=9,
            color="black" if primario else "0.35",
        )

    ticks = [1.0, 1.25, 1.5, 1.75]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}".replace(".", ",") for t in ticks], fontsize=9)
    ax.set_xlabel("razão NE/SE da taxa de erro (escala log); 1 = sem disparidade", fontsize=9)
    ax.set_yticks([])
    for lado in ("left", "right", "top"):
        ax.spines[lado].set_visible(False)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        SAIDA.with_suffix(".pdf"),
        metadata={"CreationDate": None, "Creator": None, "Producer": None},
    )
    fig.savefig(SAIDA.with_suffix(".png"), dpi=200, metadata={"Software": None})
    for ext in (".pdf", ".png"):
        print(f"-> {SAIDA.with_suffix(ext).relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
