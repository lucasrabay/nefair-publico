#!/usr/bin/env python
"""Experimento de busca, passo 1: as consultas, congeladas a partir da REFERÊNCIA.

Uso:
    uv run scripts/25_search_queries.py --config configs/analysis.yaml

Este script não lê nenhuma transcrição de ASR. Ele constrói, só com a referência
normalizada, tudo o que o `scripts/26_search_eval.py` vai buscar — o desfecho
primário P1 e os secundários S2, S3 e S4 de `docs/preregistro_busca.md` — e grava
a impressão digital do conjunto. O `scripts/26` refaz a construção e para se a
impressão digital diferir da que está commitada.

Reproduz também, em artefato versionado, as medidas do lado da referência que o
pré-registro (§2) cita a partir de sondas exploratórias.

Saídas, em `outputs/`:

- `busca_consultas_v1.meta.json`: impressão digital, contagens por região e as
  medidas da referência. **Versionado. Não contém texto do MuPe.**
- `busca_consultas_v1.parquet`: a lista de consultas, com as palavras. Fica fora do
  git (`/outputs/*.parquet`): é derivada do MuPe e regenerável por este script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.search import (  # noqa: E402
    REGIOES,
    avaliar_compostas,
    avaliar_pares,
    carregar_config,
    carregar_referencia,
    chaves_conferidas,
    impressao_digital,
    montar_consultas,
)
from nefair.config import load_analysis_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--search-config", type=Path, default=Path("configs/search.yaml"))
    p.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    return p.parse_args(argv)


def _por_regiao(contagem: Counter) -> dict[str, int]:
    return {r: int(contagem.get(r, 0)) for r in REGIOES}


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - relatório linear
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    versao = config.wer.normalizer_version
    busca = carregar_config(args.search_config)

    referencia = carregar_referencia(args.windows, versao)
    janelas, tokens = referencia.janelas, referencia.tokens
    falante_de, regiao_de_falante = referencia.falante_de, referencia.regiao_de_falante
    regiao_de = referencia.regiao_de
    chaves = chaves_conferidas(tokens, busca)
    consultas = montar_consultas(tokens, falante_de, chaves, busca)
    ref = consultas.indice_ref

    # ------------------------------------------- medidas da referência (§2)
    n_janelas = Counter(regiao_de.values())
    n_falantes = Counter(regiao_de_falante.values())
    pares_todos: Counter[str] = Counter()
    pares_tf1: Counter[str] = Counter()
    pares_df1: Counter[str] = Counter()
    for w, lista in tokens.items():
        for termo, tf in Counter(t for t in lista if t in chaves).items():
            r = regiao_de[w]
            pares_todos[r] += 1
            pares_tf1[r] += tf == 1
            pares_df1[r] += ref.df(termo) == 1
    p1_por_regiao = Counter(regiao_de[p.documento] for p in consultas.p1)
    termos_por_janela = Counter(p.documento for p in consultas.p1)
    sem_termo = Counter(regiao_de[w] for w in tokens if termos_por_janela[w] == 0)
    poucos_termos = Counter(regiao_de[w] for w in tokens if termos_por_janela[w] < 3)
    s2_candidatas = Counter()
    for w, n in consultas.s2_candidatas_por_janela.items():
        s2_candidatas[regiao_de[w]] += n
    s2_por_regiao = Counter(regiao_de[c.documento] for c in consultas.s2)
    s2_sem_candidata = Counter(
        regiao_de[w] for w in tokens if w not in consultas.s2_candidatas_por_janela
    )
    s3_por_regiao = Counter(regiao_de_falante[p.documento] for p in consultas.s3)
    s4_por_regiao = Counter(regiao_de[p.documento] for p in consultas.s4)

    intervalos: list[float] = []
    sobrepostas = 0
    for _, grupo in janelas.sort_values("start_time").groupby("speaker_code", sort=True):
        inicio, fim = grupo["start_time"].to_numpy(), grupo["end_time"].to_numpy()
        for i in range(1, len(grupo)):
            intervalos.append(float(inicio[i] - fim[i - 1]))
            sobrepostas += inicio[i] < fim[i - 1]
    audio = janelas.groupby("speaker_code")["duration_s"].sum()
    palavras_janela = {
        r: float(np.mean([len(tokens[w]) for w in tokens if regiao_de[w] == r])) for r in REGIOES
    }
    por_falante = {s: ref_len for s, ref_len in consultas.indice_ref_falante.comprimento.items()}
    palavras_falante = {
        r: {
            "media": float(
                np.mean([n for s, n in por_falante.items() if regiao_de_falante[s] == r])
            ),
            "minimo": int(min(n for s, n in por_falante.items() if regiao_de_falante[s] == r)),
        }
        for r in REGIOES
    }

    # ------------------------------- conferências no índice da REFERÊNCIA
    # P1 não pode falhar aqui (df ≤ top_k), e toda consulta de S2 tem a origem em 1º.
    na_ref = avaliar_pares(
        ref,
        consultas.p1,
        k1=busca.k1,
        b=busca.b,
        cortes=(busca.top_k,),
        tolerancia=busca.tolerancia_de_empate,
    )
    falhas_na_ref = sum(na_ref.falhas(busca.top_k))
    if falhas_na_ref:
        raise AssertionError(f"P1 falha {falhas_na_ref} vez(es) no índice da referência.")
    if set(avaliar_compostas(ref, consultas.s2, k1=busca.k1, b=busca.b)) - {1}:
        raise AssertionError("Consulta de S2 sem a janela de origem em 1º na referência.")
    primeiro_na_ref = Counter(
        regiao_de[p.documento]
        for p, pos in zip(consultas.p1, na_ref.posicoes, strict=True)
        if pos == 1
    )

    # ------------------------------------------------------------ relatório
    def pct(a: int, b: int) -> str:
        return f"{100 * a / b:.1f}%" if b else "—"

    print(f"- normalizador {versao} | chaves {len(chaves)} tipos | sha {busca.chaves_sha256[:16]}…")
    print(f"- consultas montadas só da referência: {args.windows}")
    print(f"\n{'medida (referência)':<58}{'NE':>14}{'SE':>14}")
    linhas = [
        ("janelas", n_janelas["NE"], n_janelas["SE"]),
        ("falantes", n_falantes["NE"], n_falantes["SE"]),
        ("pares (janela, termo-chave)", pares_todos["NE"], pares_todos["SE"]),
        (
            "… termo aparece 1 vez na janela",
            pct(pares_tf1["NE"], pares_todos["NE"]),
            pct(pares_tf1["SE"], pares_todos["SE"]),
        ),
        ("… termo só existe nesta janela (df = 1)", pares_df1["NE"], pares_df1["SE"]),
        (f"… df ≤ {busca.df_max} = pares de P1", p1_por_regiao["NE"], p1_por_regiao["SE"]),
        ("janelas sem nenhum termo de P1", sem_termo["NE"], sem_termo["SE"]),
        ("janelas com menos de 3 termos de P1", poucos_termos["NE"], poucos_termos["SE"]),
        (
            "P1: janela em 1º no índice da referência",
            pct(primeiro_na_ref["NE"], p1_por_regiao["NE"]),
            pct(primeiro_na_ref["SE"], p1_por_regiao["SE"]),
        ),
        ("S2: consultas candidatas", s2_candidatas["NE"], s2_candidatas["SE"]),
        (
            "S2: … origem em 1º sem empate (elegíveis)",
            f"{s2_por_regiao['NE']} ({pct(s2_por_regiao['NE'], s2_candidatas['NE'])})",
            f"{s2_por_regiao['SE']} ({pct(s2_por_regiao['SE'], s2_candidatas['SE'])})",
        ),
        ("S2: janelas sem candidata", s2_sem_candidata["NE"], s2_sem_candidata["SE"]),
        ("S3: pares (termo, falante)", s3_por_regiao["NE"], s3_por_regiao["SE"]),
        ("S4: pares (termo tolerante, janela)", s4_por_regiao["NE"], s4_por_regiao["SE"]),
        (
            "palavras por janela (média)",
            f"{palavras_janela['NE']:.1f}",
            f"{palavras_janela['SE']:.1f}",
        ),
        (
            "palavras por falante (média; mínimo)",
            f"{palavras_falante['NE']['media']:.0f}; {palavras_falante['NE']['minimo']}",
            f"{palavras_falante['SE']['media']:.0f}; {palavras_falante['SE']['minimo']}",
        ),
    ]
    for rotulo, ne, se in linhas:
        print(f"{rotulo:<58}{ne!s:>14}{se!s:>14}")
    print(
        f"\n- janelas consecutivas do mesmo falante: {len(intervalos)} pares | "
        f"sobrepostas: {int(sobrepostas)} | encostadas (≤ 2 s): "
        f"{sum(1 for d in intervalos if d <= 2.0)} | intervalo mediano: "
        f"{float(np.median(intervalos)):.1f} s"
        f"\n- áudio transcrito por falante: mediana {float(audio.median()):.1f} s "
        f"(de {float(audio.min()):.1f} a {float(audio.max()):.1f})"
    )
    print("\n".join(consultas.s2_trilha.to_markdown()))

    # ------------------------------------------------------------ artefatos
    digital = impressao_digital(consultas.linhas())
    registros = (
        [("P1", p.termo, p.documento, p.df, regiao_de[p.documento]) for p in consultas.p1]
        + [
            ("S2", " ".join(c.termos), c.documento, -1, regiao_de[c.documento])
            for c in consultas.s2
        ]
        + [("S3", p.termo, p.documento, p.df, regiao_de_falante[p.documento]) for p in consultas.s3]
        + [("S4", p.termo, p.documento, p.df, regiao_de[p.documento]) for p in consultas.s4]
    )
    tabela = pd.DataFrame(registros, columns=["conjunto", "termos", "documento", "df", "region"])
    args.outputs.mkdir(parents=True, exist_ok=True)
    tabela.to_parquet(args.outputs / f"busca_consultas_{busca.versao}.parquet", index=False)

    meta = {
        "preregistro": "docs/preregistro_busca.md",
        "versao": busca.versao,
        "normalizer_version": versao,
        "fonte": "só a referência (`reference_text` de outputs/windows.parquet); nenhum ASR lido",
        "janelas_sha256": hashlib.sha256(
            "\n".join(
                f"{w}\t{c}"
                for w, c in zip(janelas["window_id"], janelas["content_sha"], strict=True)
            ).encode("utf-8")
        ).hexdigest(),
        "key_set_sha256": busca.chaves_sha256,
        "n_key_types": len(chaves),
        "consultas_sha256": digital,
        "parametros": {
            "k1": busca.k1,
            "b": busca.b,
            "df_max": busca.df_max,
            "top_k": busca.top_k,
            "dois_termos": [busca.dois_termos_n, busca.dois_termos_max_por_janela],
        },
        "conjuntos": {
            "P1": {
                "unidade": "par (termo, janela relevante)",
                "n": len(consultas.p1),
                "n_termos": len({p.termo for p in consultas.p1}),
                "por_regiao": _por_regiao(p1_por_regiao),
                "df_igual_a_1": _por_regiao(pares_df1),
                "janelas_sem_termo": _por_regiao(sem_termo),
                "janelas_com_menos_de_3_termos": _por_regiao(poucos_termos),
                "falhas_no_indice_da_referencia": int(falhas_na_ref),
                "janela_em_primeiro_no_indice_da_referencia": _por_regiao(primeiro_na_ref),
            },
            "S2": {
                "unidade": "consulta de 2 termos com a janela de origem",
                "n": len(consultas.s2),
                "candidatas": _por_regiao(s2_candidatas),
                "por_regiao": _por_regiao(s2_por_regiao),
                "janelas_sem_candidata": _por_regiao(s2_sem_candidata),
                "trilha": {
                    "entradas": consultas.s2_trilha.total_in,
                    "retidas": consultas.s2_trilha.kept,
                    "descartadas": dict(sorted(consultas.s2_trilha.dropped.items())),
                },
            },
            "S3": {
                "unidade": "par (termo, falante relevante)",
                "n": len(consultas.s3),
                "n_termos": len({p.termo for p in consultas.s3}),
                "por_regiao": _por_regiao(s3_por_regiao),
            },
            "S4": {
                "unidade": "par (termo sem acento e sem s final, janela relevante)",
                "n": len(consultas.s4),
                "n_termos": len({p.termo for p in consultas.s4}),
                "por_regiao": _por_regiao(s4_por_regiao),
            },
        },
        "referencia": {
            "janelas": _por_regiao(n_janelas),
            "falantes": _por_regiao(n_falantes),
            "pares_janela_termo_chave": _por_regiao(pares_todos),
            "pares_com_tf_1": _por_regiao(pares_tf1),
            "palavras_por_janela_media": palavras_janela,
            "palavras_por_falante": palavras_falante,
            "janelas_consecutivas": {
                "pares": len(intervalos),
                "sobrepostas": int(sobrepostas),
                "encostadas_ate_2s": sum(1 for d in intervalos if d <= 2.0),
                "intervalo_mediano_s": float(np.median(intervalos)),
            },
            "audio_por_falante_s": {
                "mediana": float(audio.median()),
                "minimo": float(audio.min()),
                "maximo": float(audio.max()),
            },
        },
    }
    destino = args.outputs / f"busca_consultas_{busca.versao}.meta.json"
    destino.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"\n# consultas: {len(tabela)} linhas | impressão digital {digital}"
        f"\n# escritos em {args.outputs}:"
        f"\n  - {destino.name}"
        f"\n  - busca_consultas_{busca.versao}.parquet  (fora do git)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
