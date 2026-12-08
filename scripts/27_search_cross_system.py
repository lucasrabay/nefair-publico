#!/usr/bin/env python
"""Experimento de busca, passo 3: os três sistemas lado a lado.

Uso:
    uv run scripts/27_search_cross_system.py --config configs/analysis.yaml

Lê o que o `scripts/26` gravou para cada sistema e monta a tabela de
`docs/preregistro_busca.md`:

- **Primários**, por sistema: P1 (a janela relevante fora dos 10 primeiros) e P2 (o
  mesmo com a escolaridade controlada), em pontos percentuais e na razão NE/SE, com
  o nível de replicação do pré-registro (§7).
- **Secundários**, por sistema, como o `scripts/26` os calculou.
- **Pareado contra o `large_v3`:** diferença da lacuna de P1 e razão das razões, com
  a mesma reamostra b nos dois sistemas.

**Conferências que falham alto.** A impressão digital das consultas e a das chaves
têm de ser as mesmas nos três sistemas. E P1 recalculado aqui, a partir das
contagens por falante, tem de ser IGUAL ao que o `scripts/26` gravou.

P2 entra como o `scripts/26` o calcula, por sistema e sem pareamento, porque
`standardize_gap` não expõe as reamostras (a mesma limitação do `scripts/22`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.search import carregar_config, medir, quantis  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.sistemas import SISTEMAS  # noqa: E402

ORDEM = ("large_v3", "bp400_xlsr", "azure")
REFERENCIA = "large_v3"
# Desfechos com numerador e denominador por falante no CSV do scripts/26.
PAREAVEIS = {
    "P1": ("p1_falhas", "p1_pares"),
    "S2_top1": ("s2_falhas_top1", "s2_consultas"),
    "S2_top10": ("s2_falhas_top10", "s2_consultas"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--search-config", type=Path, default=Path("configs/search.yaml"))
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def _secundarios_em_linhas(sec: dict) -> dict[str, dict]:
    """Os secundários que têm lacuna e razão, com um nome por linha."""
    linhas = {f"S1_{k}": v for k, v in sec["S1"].items()}
    linhas |= {f"S2_{k}": v for k, v in sec["S2"].items() if k != "mrr"}
    linhas |= {"S3": sec["S3"], "S4": sec["S4"], "S7": sec["S7"]}
    return linhas


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    boot = config.wer_bootstrap
    busca = carregar_config(args.search_config)
    v = busca.versao

    presentes = [k for k in ORDEM if (SISTEMAS[k].saidas / f"busca_{v}.json").is_file()]
    print(f"sistemas com resultado de busca: {presentes}")
    if REFERENCIA not in presentes:
        raise FileNotFoundError(f"falta o resultado do {REFERENCIA}; rodar o scripts/26.")

    gravado: dict[str, dict] = {}
    replicas: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    medidas: dict[str, dict[str, object]] = {}
    for chave in presentes:
        pasta = SISTEMAS[chave].saidas
        gravado[chave] = json.loads((pasta / f"busca_{v}.json").read_text(encoding="utf-8"))
        tabela = pd.read_csv(pasta / f"busca_por_falante_{v}.csv")
        reamostras = make_speaker_resamples(
            tabela[["speaker_code", "region"]],
            n_resamples=boot.n_resamples,
            seed=boot.seed,
            stratify_by=boot.stratify_by,
        )
        replicas[chave], medidas[chave] = {}, {}
        for nome, (num, den) in PAREAVEIS.items():
            m = medir(
                dict(zip(tabela["speaker_code"], tabela[num], strict=True)),
                dict(zip(tabela["speaker_code"], tabela[den], strict=True)),
                reamostras,
                ci_level=boot.ci_level,
            )
            replicas[chave][nome] = (m.rep_ne, m.rep_se)
            medidas[chave][nome] = m
        p1, g = medidas[chave]["P1"].linha(), gravado[chave]["primario"]["P1"]
        if (p1["lacuna"], *p1["lacuna_ic"], p1["razao"]) != (
            g["lacuna"],
            *g["lacuna_ic"],
            g["razao"],
        ):
            raise AssertionError(f"{chave}: P1 recalculado difere do gravado pelo scripts/26.")

    for campo in ("consultas_sha256", "key_set_sha256"):
        valores = {gravado[k][campo] for k in presentes}
        if len(valores) != 1:
            raise AssertionError(f"{campo} difere entre sistemas: {valores}")

    pareado: dict[str, dict] = {}
    for chave in presentes:
        if chave == REFERENCIA:
            continue
        pareado[chave] = {}
        for nome in PAREAVEIS:
            ne_a, se_a = replicas[chave][nome]
            ne_b, se_b = replicas[REFERENCIA][nome]
            dif_pp = 100 * ((ne_a - se_a) - (ne_b - se_b))
            com_razao = (se_a > 0) & (se_b > 0) & (ne_a > 0) & (ne_b > 0)
            dif_log = np.log(ne_a[com_razao] / se_a[com_razao]) - np.log(
                ne_b[com_razao] / se_b[com_razao]
            )
            lo, hi = quantis(dif_log, boot.ci_level)
            a, b = medidas[chave][nome], medidas[REFERENCIA][nome]
            pareado[chave][nome] = {
                "diferenca_pp": 100 * (a.lacuna - b.lacuna),
                "ic_pp": list(quantis(dif_pp, boot.ci_level)),
                "razao_das_razoes": a.razao / b.razao,
                "ic_razao_das_razoes": [float(np.exp(lo)), float(np.exp(hi))],
                "n_reamostras_sem_razao": int((~com_razao).sum()),
            }

    saida = {
        "preregistro": "docs/preregistro_busca.md",
        "versao": v,
        "bootstrap": {
            "n_resamples": boot.n_resamples,
            "seed": boot.seed,
            "ci_level": boot.ci_level,
        },
        "consultas_sha256": gravado[REFERENCIA]["consultas_sha256"],
        "key_set_sha256": gravado[REFERENCIA]["key_set_sha256"],
        "sistemas": {
            k: {
                "primario": gravado[k]["primario"],
                "secundarios": gravado[k]["secundarios"],
                "no_piso": gravado[k]["no_piso"],
            }
            for k in presentes
        },
        "pareado_contra_large_v3": pareado,
    }
    (args.outputs / f"busca_cross_system_{v}.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    linhas = []
    for chave in presentes:
        prim = gravado[chave]["primario"]
        p2 = prim["P2"]
        desfechos = {
            "P1": prim["P1"],
            "P2": {
                "ne": p2["standardized_ne_pct"],
                "se": p2["standardized_se_pct"],
                "lacuna": p2["standardized_pp"],
                "lacuna_ic": [p2["ci_lo_pp"], p2["ci_hi_pp"]],
                "nivel_lacuna": p2["nivel_lacuna"],
                "razao": p2["ratio"],
                "razao_ic": [p2["ratio_ci_lo"], p2["ratio_ci_hi"]],
                "nivel_razao": p2["nivel_razao"],
            },
            **_secundarios_em_linhas(gravado[chave]["secundarios"]),
        }
        for nome, d in desfechos.items():
            linhas.append(
                {
                    "sistema": chave,
                    "desfecho": nome,
                    "ne_pct": d["ne"],
                    "se_pct": d["se"],
                    "lacuna_pp": d["lacuna"],
                    "ic_lo_pp": d["lacuna_ic"][0],
                    "ic_hi_pp": d["lacuna_ic"][1],
                    "nivel_pp": d["nivel_lacuna"],
                    "razao": d["razao"],
                    "ic_lo_razao": d["razao_ic"][0],
                    "ic_hi_razao": d["razao_ic"][1],
                    "nivel_razao": d["nivel_razao"],
                    "no_piso": gravado[chave]["no_piso"].get(nome, False),
                }
            )
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(args.outputs / f"busca_cross_system_{v}.csv", index=False)

    print(
        f"\n{'desfecho':<10}{'sistema':<12}{'NE':>8}{'SE':>8}{'lacuna pp':>11}{'IC 95%':>19}"
        f"{'razão':>8}{'IC 95%':>15}  nível (pp / razão)"
    )
    for nome in tabela["desfecho"].drop_duplicates():
        for linha in tabela[tabela["desfecho"] == nome].itertuples(index=False):
            print(
                f"{nome:<10}{linha.sistema:<12}{linha.ne_pct:>7.2f}%{linha.se_pct:>7.2f}%"
                f"{linha.lacuna_pp:>+10.2f} [{linha.ic_lo_pp:+6.2f}; {linha.ic_hi_pp:+6.2f}]"
                f"{linha.razao:>7.2f}x [{linha.ic_lo_razao:.2f}; {linha.ic_hi_razao:.2f}]  "
                f"{linha.nivel_pp} / {linha.nivel_razao}{'  (no piso)' if linha.no_piso else ''}"
            )
    for chave, p in pareado.items():
        print(f"\npareado {chave} − {REFERENCIA}:")
        for nome, d in p.items():
            print(
                f"  {nome:<10}{d['diferenca_pp']:+7.2f} pp [{d['ic_pp'][0]:+.2f}; "
                f"{d['ic_pp'][1]:+.2f}]   razão das razões {d['razao_das_razoes']:.2f} "
                f"[{d['ic_razao_das_razoes'][0]:.2f}; {d['ic_razao_das_razoes'][1]:.2f}]"
            )
    print(
        f"\n-> {args.outputs / f'busca_cross_system_{v}.json'}"
        f"\n-> {args.outputs / f'busca_cross_system_{v}.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
