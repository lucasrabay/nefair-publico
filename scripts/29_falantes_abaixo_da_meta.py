#!/usr/bin/env python
"""Perfil dos falantes que não comportam as dez janelas da meta (descritivo).

Uso:
    uv run scripts/29_falantes_abaixo_da_meta.py

Os falantes abaixo da meta de dez janelas são sobretudo do Nordeste, embora o
janelamento seja o mesmo nas duas regiões. Este script descreve os oito com as
variáveis que o corpus já tem (idade e volume de fala) e os põe ao lado dos
demais falantes elegíveis.

É DESCRITIVO. São oito falantes, cinco do Nordeste, e nada aqui tem intervalo de
confiança nem teste. A saída serve para dizer se uma hipótese de composição
(falantes mais jovens, entrevistas com menos fala) é compatível com os dados, e
não para atribuir a assimetria a uma causa.

O volume de fala de um falante é o dos seus segmentos de informante
(`speaker_type == "R"`) no cache de metadados, que é o corpus inteiro, e não só
as janelas sorteadas. As faixas etárias são as do `08_wer_regional.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

META_DE_JANELAS = 10
# Mesmas fronteiras do `08_wer_regional.py`, fechadas à esquerda.
AGE_BANDS: tuple[tuple[int, int, str], ...] = (
    (0, 40, "20-39"),
    (40, 60, "40-59"),
    (60, 200, "60-69"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Perfil descritivo dos falantes abaixo da meta de dez janelas."
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument("--metadata", type=Path, default=Path("outputs/asr/metadados.parquet"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    return parser.parse_args(argv)


def _faixa(idade: int) -> str:
    for inicio, fim, nome in AGE_BANDS:
        if inicio <= idade < fim:
            return nome
    raise ValueError(f"idade fora das faixas: {idade}")


def _resumo(grupo: pd.DataFrame) -> dict[str, object]:
    return {
        "n_speakers": len(grupo),
        "age_median": float(grupo["age"].median()),
        "n_segments_median": float(grupo["n_segments"].median()),
        "speech_total_s_median": float(grupo["speech_total_s"].median()),
        "segment_mean_s_median": float(grupo["segment_mean_s"].median()),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])]
    por_falante = (
        janelas.groupby("speaker_code")
        .agg(
            region=("region", "first"),
            age=("age", "first"),
            n_windows=("window_id", "size"),
            n_candidates=("n_candidates_for_speaker", "first"),
        )
        .sort_index()
    )

    meta = pd.read_parquet(args.metadata, columns=["speaker_code", "speaker_type", "duration"])
    fala = (
        meta[(meta["speaker_type"] == "R") & meta["speaker_code"].isin(por_falante.index)]
        .groupby("speaker_code")["duration"]
        .agg(n_segments="size", speech_total_s="sum", segment_mean_s="mean")
    )
    faltando = set(por_falante.index) - set(fala.index)
    if faltando:
        raise AssertionError(f"Falantes elegíveis sem segmento no cache: {sorted(faltando)}")
    tabela = por_falante.join(fala)
    tabela["age_band"] = tabela["age"].map(_faixa)
    tabela["below_target"] = tabela["n_windows"] < META_DE_JANELAS

    abaixo = tabela[tabela["below_target"]].sort_values(["region", "n_windows", "speech_total_s"])
    print(f"- falantes elegíveis: {len(tabela)} | abaixo da meta: {len(abaixo)}")
    print("\n=== Falantes abaixo da meta ===")
    print(
        abaixo[
            [
                "region",
                "age",
                "age_band",
                "n_windows",
                "n_candidates",
                "n_segments",
                "speech_total_s",
                "segment_mean_s",
            ]
        ].to_string(float_format=lambda v: f"{v:.2f}")
    )

    # ------------------------------------------------ comparação com os elegíveis
    grupos: dict[str, dict[str, object]] = {}
    for regiao in ("NE", "SE"):
        da_regiao = tabela[tabela["region"] == regiao]
        grupos[regiao] = {
            "all": _resumo(da_regiao),
            "below_target": _resumo(da_regiao[da_regiao["below_target"]]),
            "at_target": _resumo(da_regiao[~da_regiao["below_target"]]),
        }
    grupos["NE+SE"] = {
        "all": _resumo(tabela),
        "below_target": _resumo(abaixo),
        "at_target": _resumo(tabela[~tabela["below_target"]]),
    }

    por_faixa = []
    for _, _, nome in AGE_BANDS:
        da_faixa = tabela[tabela["age_band"] == nome]
        linha: dict[str, object] = {"age_band": nome}
        for regiao in ("NE", "SE"):
            sub = da_faixa[da_faixa["region"] == regiao]
            linha[f"{regiao}_n"] = len(sub)
            linha[f"{regiao}_below_target"] = int(sub["below_target"].sum())
            linha[f"{regiao}_speech_total_s_median"] = float(sub["speech_total_s"].median())
        linha["all_n"] = len(da_faixa)
        linha["all_below_target"] = int(da_faixa["below_target"].sum())
        linha["all_speech_total_s_median"] = float(da_faixa["speech_total_s"].median())
        por_faixa.append(linha)

    # Posição dos oito na distribuição de volume de fala dos 165 elegíveis.
    quartis = tabela["speech_total_s"].quantile([0.25, 0.5]).to_dict()
    abaixo_do_q1 = int((abaixo["speech_total_s"] < quartis[0.25]).sum())
    abaixo_da_mediana = int((abaixo["speech_total_s"] < quartis[0.5]).sum())
    abaixo_da_mediana_regional = int(
        sum(
            row.speech_total_s < grupos[row.region]["all"]["speech_total_s_median"]  # type: ignore[index, operator]
            for row in abaixo.itertuples()
        )
    )

    print("\n=== Mediana por grupo (idade | segmentos | fala total s | segmento médio s) ===")
    for nome_grupo, partes in grupos.items():
        for parte, r in partes.items():
            print(
                f"{nome_grupo:<6}{parte:<14}n={r['n_speakers']:>4}  "
                f"{r['age_median']:>5.1f}  {r['n_segments_median']:>7.1f}  "
                f"{r['speech_total_s_median']:>8.1f}  {r['segment_mean_s_median']:>5.2f}"
            )
    print("\n=== Por faixa etária (n | abaixo da meta | mediana de fala total, s) ===")
    for linha in por_faixa:
        print(
            f"{linha['age_band']:<7}"
            f"NE {linha['NE_n']:>3} | {linha['NE_below_target']} | "
            f"{linha['NE_speech_total_s_median']:>7.1f}   "
            f"SE {linha['SE_n']:>3} | {linha['SE_below_target']} | "
            f"{linha['SE_speech_total_s_median']:>7.1f}   "
            f"todos {linha['all_n']:>3} | {linha['all_below_target']} | "
            f"{linha['all_speech_total_s_median']:>7.1f}"
        )
    print(
        f"\n- fala total dos 165 elegíveis: Q1 = {quartis[0.25]:.1f} s | "
        f"mediana = {quartis[0.5]:.1f} s"
        f"\n- dos {len(abaixo)} abaixo da meta: {abaixo_do_q1} abaixo do Q1, "
        f"{abaixo_da_mediana} abaixo da mediana, "
        f"{abaixo_da_mediana_regional} abaixo da mediana da própria região"
    )

    destino = args.outputs
    colunas = [
        "region",
        "age",
        "age_band",
        "n_windows",
        "n_candidates",
        "n_segments",
        "speech_total_s",
        "segment_mean_s",
    ]
    abaixo[colunas].to_csv(
        destino / "falantes_abaixo_da_meta_v1.csv", float_format="%.3f", index=True
    )
    resumo = {
        "target_windows": META_DE_JANELAS,
        "n_eligible_speakers": len(tabela),
        "n_below_target": len(abaixo),
        "note": "descritivo; sem intervalo de confiança nem teste",
        "below_target_by_age_band": {
            nome: int((abaixo["age_band"] == nome).sum()) for _, _, nome in AGE_BANDS
        },
        "speech_total_s_quartiles_all_eligible": {
            "q1": float(quartis[0.25]),
            "median": float(quartis[0.5]),
        },
        "below_target_speech_position": {
            "below_q1_of_all": abaixo_do_q1,
            "below_median_of_all": abaixo_da_mediana,
            "below_median_of_own_region": abaixo_da_mediana_regional,
        },
        "groups": grupos,
        "by_age_band": por_faixa,
    }
    (destino / "falantes_abaixo_da_meta_v1.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"\n# escritos em {destino}:"
        "\n  - falantes_abaixo_da_meta_v1.csv"
        "\n  - falantes_abaixo_da_meta_v1.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
