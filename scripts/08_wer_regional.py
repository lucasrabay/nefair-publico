#!/usr/bin/env python
"""WER por região, por falante e por estado — o desfecho primário.

Uso:
    uv run scripts/08_wer_regional.py --config configs/analysis.yaml
    uv run scripts/08_wer_regional.py --config configs/analysis.yaml --normalizer v2

O bootstrap vem de `make_speaker_resamples` (vetorizado, `numpy` default_rng).
As estimativas pontuais não dependem do gerador; os limites do IC, sim.

Além da lacuna total, o script produz:

- a decomposição por tipo de erro, com IC em cada tipo;
- a distribuição por FALANTE, para ver se a lacuna está espalhada ou concentrada;
- a quebra por ESTADO de nascimento, que é **descritiva** e nada mais: Piauí e
  Sergipe têm 1 falante elegível cada, e Maranhão e Rio Grande do Norte não
  existem no corpus. A tabela sai rotulada, com `n_speakers` em cada linha.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.wer_gap import RATE_FIELDS, gap_with_ci, pooled_rates  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.wer import (  # noqa: E402
    HypothesisRow,
    aggregate_wer,
    compute_wer_records,
    macro_average_wer,
    wer_table,
)
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402

# Limiares da CCDF. O de 0,20 é o que a literatura de fairness em ASR usa como
# "transcrição inutilizável" (Koenecke et al.); os demais existem para mostrar a
# forma da cauda em vez de um ponto só.
CCDF_THRESHOLDS: tuple[float, ...] = (0.10, 0.15, 0.20, 0.30, 0.50)
# Faixas etárias da padronização. Fronteiras fechadas à esquerda.
AGE_BANDS: tuple[tuple[int, int], ...] = ((0, 40), (40, 60), (60, 200))

NOME_DOS_CAMPOS = {
    "WER": "WER total",
    "S": "substituição",
    "I": "inserção",
    "D": "deleção",
    "MER": "MER",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WER por região, falante e estado, com IC de bootstrap."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--system",
        default=None,
        help="Sistema registrado em `nefair.sistemas` (default: large_v3). Fixa "
        "transcrições, pasta de saída e rótulo juntos.",
    )
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=None,
        help="JSONL com {window_id, text} por janela. Default: o do --system.",
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/asr/metadados.parquet"),
        help="Cache de metadados, para a quebra por estado. Ausente: a quebra é omitida.",
    )
    parser.add_argument("--outputs", type=Path, default=None)
    parser.add_argument(
        "--normalizer",
        default=None,
        help="Versão do normalizador. Default: o valor de `wer.normalizer_version` do YAML.",
    )
    parser.add_argument(
        "--model-key",
        default=None,
        help="Rótulo do modelo gravado em cada WerRecord. Default: o do --system.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sistema = resolver(
        args.system,
        transcricoes=args.transcriptions,
        saidas=args.outputs,
        model_key=args.model_key,
    )
    args.transcriptions, args.outputs, args.model_key = (
        sistema.transcricoes,
        sistema.saidas,
        sistema.model_key,
    )
    config = load_analysis_config(args.config)
    version = args.normalizer or config.wer.normalizer_version
    boot = config.wer_bootstrap

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    regiao_de_janela = dict(zip(janelas["window_id"], janelas["region"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))
    idade_de = dict(zip(janelas["window_id"], janelas["age"], strict=True))
    regiao_de_falante = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))

    cache = ler_transcricoes(args.transcriptions)
    ausentes = [w for w in janelas["window_id"] if w not in cache]
    print(
        f"- normalizador: {version} | modelo: {args.model_key}\n"
        f"- janelas elegíveis: {len(janelas)} | com transcrição: {len(cache)} "
        f"| SEM transcrição: {len(ausentes)}"
    )
    for w in ausentes[:10]:
        print(f"    {w}")

    registros, trilha = compute_wer_records(
        [
            HypothesisRow(
                window_id=w,
                speaker_code=falante_de[w],
                model_key=args.model_key,
                hypothesis=cache[w],
            )
            for w in sorted(janelas["window_id"])
            if w in cache
        ],
        referencias,
        version=version,
    )
    if ausentes:
        # Janela elegível sem transcrição entra na trilha, não só no stdout: o
        # `exclusion_ledger` do JSON tem de contar tudo que ficou de fora. Com zero
        # ausentes (o `large_v3`) isto não roda e o JSON fica idêntico.
        trilha.total_in += len(ausentes)
        trilha.drop("janela sem transcrição do ASR", len(ausentes))
        trilha.assert_balanced()
    print("\n".join(trilha.to_markdown()))

    # ------------------------------------------------------------- reamostras
    frame_falantes = pd.DataFrame(
        {
            "speaker_code": [r.speaker_code for r in registros],
            "region": [regiao_de_falante[r.speaker_code] for r in registros],
        }
    )
    reamostras = make_speaker_resamples(
        frame_falantes,
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    print(
        f"\n- bootstrap: {reamostras.n_resamples} reamostras | semente {reamostras.seed} "
        f"| estratificado por {reamostras.stratify_by} "
        f"| {boot.ci_type}, {100 * boot.ci_level:.0f}%"
        f"\n- falantes por estrato: {reamostras.observed_stratum_sizes}"
    )

    # --------------------------------------------------------- WER por região
    print("\n=== WER por região ===")
    agregados = {}
    for regiao in ("NE", "SE"):
        subset = [r for r in registros if regiao_de_janela[r.window_id] == regiao]
        agregado = aggregate_wer(subset)
        agregados[regiao] = agregado
        print(
            f"\n{regiao}: {agregado.n_windows} janelas, {agregado.n_speakers} falantes, "
            f"{agregado.n_reference_words} palavras de referência"
            f"\n  WER pooled = {100 * agregado.wer_pooled:.2f}%   "
            f"(S={agregado.substitutions} I={agregado.insertions} D={agregado.deletions})"
            f"\n  WER macro  = {100 * macro_average_wer(subset):.2f}%"
        )

    print("\n=== Lacuna NE−SE por tipo de erro ===")
    print(f"{'tipo':<16}{'NE':>9}{'SE':>9}{'lacuna':>10}{'IC 95%':>22}  zero?")
    estimativas = {}
    for campo in RATE_FIELDS:
        est = gap_with_ci(
            registros, regiao_de_falante, reamostras, field=campo, ci_level=boot.ci_level
        )
        estimativas[campo] = est
        marca = "cruza" if est.crosses_zero else "NÃO cruza"
        print(
            f"{NOME_DOS_CAMPOS[campo]:<16}{100 * est.ne:>8.2f}%{100 * est.se:>8.2f}%"
            f"{est.gap_pp:>+9.2f} pp  [{est.ci_lo_pp:>+6.2f}, {est.ci_hi_pp:>+6.2f}]"
            f"   {marca}"
        )
    wer_gap = estimativas["WER"]
    print(
        f"\n  relativo: {100 * (wer_gap.ne / wer_gap.se - 1):+.0f}% "
        f"| reamostras com lacuna > 0: {wer_gap.frac_positive:.4f}"
    )

    # ------------------------------------------------------------------- CCDF
    print("\n=== CCDF: fração de janelas acima do limiar de WER ===")
    print(f"{'limiar':>10}{'NE':>9}{'SE':>9}{'razão':>9}")
    ccdf_rows = []
    for limiar in CCDF_THRESHOLDS:
        fracoes = {}
        for regiao in ("NE", "SE"):
            subset = [r for r in registros if regiao_de_janela[r.window_id] == regiao]
            fracoes[regiao] = sum(1 for r in subset if r.wer > limiar) / len(subset)
        razao = fracoes["NE"] / fracoes["SE"] if fracoes["SE"] else float("inf")
        ccdf_rows.append({"threshold": limiar, **fracoes, "ratio": razao})
        print(
            f"{limiar:>10.2f}{100 * fracoes['NE']:>8.1f}%{100 * fracoes['SE']:>8.1f}%{razao:>8.2f}x"
        )

    # ------------------------------------------------- distribuição por falante
    por_falante = wer_table(
        registros, regiao_de_falante, group_by=("region", "speaker_code")
    ).sort_values(["region", "wer_pooled"])
    por_falante["substitution_rate"] = (
        por_falante["substitutions"] / por_falante["n_reference_words"]
    )
    por_falante["insertion_rate"] = por_falante["insertions"] / por_falante["n_reference_words"]
    por_falante["deletion_rate"] = por_falante["deletions"] / por_falante["n_reference_words"]

    print("\n=== Distribuição por falante (WER pooled) ===")
    for regiao in ("NE", "SE"):
        valores = por_falante.loc[por_falante["region"] == regiao, "wer_pooled"]
        q = valores.quantile([0.25, 0.5, 0.75])
        print(
            f"  {regiao} (n={len(valores)}): min {100 * valores.min():.1f}% | "
            f"Q1 {100 * q[0.25]:.1f}% | mediana {100 * q[0.5]:.1f}% | "
            f"Q3 {100 * q[0.75]:.1f}% | max {100 * valores.max():.1f}%"
        )

    # Concentração: a lacuna está espalhada ou vem de poucos falantes?
    #
    # Duas contas, porque elas respondem a perguntas diferentes e misturá-las
    # engana. Remover os k piores falantes SÓ do NE reduz o WER do NE por
    # construção, enquanto o SE mantém o pior falante do conjunto inteiro
    # (25,1%): a lacuna cai mesmo que nada esteja concentrado. Essa conta
    # assimétrica descreve de onde vem o erro do NE; ela NÃO testa se a lacuna
    # sobrevive. O teste é o aparamento SIMÉTRICO, que corta a mesma FRAÇÃO de
    # falantes nas duas regiões.
    def taxa_de(frame: pd.DataFrame) -> float:
        erros = frame[["substitutions", "insertions", "deletions"]].to_numpy().sum()
        return float(erros / frame["n_reference_words"].sum())

    ordenado = {
        regiao: por_falante[por_falante["region"] == regiao].sort_values(
            "wer_pooled", ascending=False
        )
        for regiao in ("NE", "SE")
    }
    print("\n  (a) De onde vem o erro do NE — remove os k piores do NE APENAS.")
    print("      Assimétrico de propósito: descreve, não testa.")
    concentracao = []
    for k in (0, 1, 2, 3, 5):
        restantes = ordenado["NE"].iloc[k:]
        lacuna_k = 100 * (taxa_de(restantes) - agregados["SE"].wer_pooled)
        share = lacuna_k / wer_gap.gap_pp if wer_gap.gap_pp else float("nan")
        concentracao.append(
            {"k": k, "n_ne_restantes": len(restantes), "gap_pp": lacuna_k, "share": share}
        )
        print(
            f"      k={k}: lacuna {lacuna_k:+.2f} pp "
            f"({100 * share:.0f}% da completa, n_NE={len(restantes)})"
        )

    print("\n  (b) A lacuna sobrevive ao aparamento — corta a mesma fração nas DUAS regiões.")
    aparamento = []
    for fracao in (0.0, 0.05, 0.10, 0.15):
        cortados = {
            regiao: ordenado[regiao].iloc[int(round(fracao * len(ordenado[regiao]))) :]
            for regiao in ("NE", "SE")
        }
        lacuna_t = 100 * (taxa_de(cortados["NE"]) - taxa_de(cortados["SE"]))
        aparamento.append(
            {
                "trim_fraction": fracao,
                "n_ne": len(cortados["NE"]),
                "n_se": len(cortados["SE"]),
                "gap_pp": lacuna_t,
            }
        )
        print(
            f"      apara {100 * fracao:>4.0f}%: lacuna {lacuna_t:+.2f} pp "
            f"(n_NE={len(cortados['NE'])}, n_SE={len(cortados['SE'])})"
        )

    # -------------------------------------------------------------- por idade
    print("\n=== Idade como covariável de controle ===")
    idade_de_falante = {}
    for w, falante in falante_de.items():
        idade_de_falante.setdefault(falante, float(idade_de[w]))
    for regiao in ("NE", "SE"):
        idades = [v for k, v in idade_de_falante.items() if regiao_de_falante[k] == regiao]
        serie = pd.Series(idades)
        print(
            f"  {regiao}: idade mediana {serie.median():.0f}, média {serie.mean():.1f}, "
            f"faixa {serie.min():.0f}-{serie.max():.0f}"
        )
    print(f"\n{'faixa':>8}{'NE n':>7}{'NE WER':>9}{'SE n':>7}{'SE WER':>9}{'lacuna':>9}")
    faixas_rows = []
    for baixo, alto in AGE_BANDS:
        rotulo = f"{baixo}-{alto}" if alto < 200 else f"{baixo}-+"
        linha: dict[str, object] = {"band": rotulo}
        for regiao in ("NE", "SE"):
            falantes = {
                k
                for k, v in idade_de_falante.items()
                if regiao_de_falante[k] == regiao and baixo <= v < alto
            }
            subset = [r for r in registros if r.speaker_code in falantes]
            linha[f"{regiao}_n"] = len(falantes)
            linha[f"{regiao}_wer"] = pooled_rates(subset).wer if subset else float("nan")
        linha["gap_pp"] = 100 * (linha["NE_wer"] - linha["SE_wer"])  # type: ignore[operator]
        faixas_rows.append(linha)
        print(
            f"{rotulo:>8}{linha['NE_n']:>7}{100 * linha['NE_wer']:>8.2f}%"  # type: ignore[operator]
            f"{linha['SE_n']:>7}{100 * linha['SE_wer']:>8.2f}%"  # type: ignore[operator]
            f"{linha['gap_pp']:>+8.2f}"
        )

    # ------------------------------------------------------- por estado (desc.)
    por_estado: pd.DataFrame | None = None
    if args.metadata.is_file():
        meta = pd.read_parquet(
            args.metadata, columns=["speaker_code", "speaker_type", "birth_state"]
        )
        estado_de = (
            meta[meta["speaker_type"] == "R"]
            .drop_duplicates("speaker_code")
            .set_index("speaker_code")["birth_state"]
            .to_dict()
        )
        sem_estado = sorted({r.speaker_code for r in registros} - set(estado_de))
        por_estado = wer_table(
            registros,
            {code: estado_de.get(code, "desconhecido") for code in regiao_de_falante},
            group_by=("region", "speaker_code"),
        )
        por_estado = por_estado.rename(columns={"region": "birth_state"})
        por_estado = (
            por_estado.groupby("birth_state", as_index=False)
            .agg(
                n_speakers=("speaker_code", "nunique"),
                n_windows=("n_windows", "sum"),
                substitutions=("substitutions", "sum"),
                insertions=("insertions", "sum"),
                deletions=("deletions", "sum"),
                n_reference_words=("n_reference_words", "sum"),
            )
            .assign(
                wer_pooled=lambda d: (
                    (d["substitutions"] + d["insertions"] + d["deletions"]) / d["n_reference_words"]
                ),
                substitution_rate=lambda d: d["substitutions"] / d["n_reference_words"],
                insertion_rate=lambda d: d["insertions"] / d["n_reference_words"],
            )
            .sort_values("wer_pooled", ascending=False)
        )
        print("\n=== Por estado de nascimento — DESCRITIVO, não inferencial ===")
        print(
            "  Nenhum IC: Piauí e Sergipe têm 1 falante elegível cada, e Maranhão e\n"
            "  Rio Grande do Norte não existem no corpus. Um IC por estado daria\n"
            "  aparência de precisão a células de tamanho 1."
        )
        if sem_estado:
            print(f"  AVISO: {len(sem_estado)} falante(s) sem estado nos metadados: {sem_estado}")
        print(f"\n{'estado':<22}{'n fal.':>7}{'WER':>8}{'subst.':>8}{'inser.':>8}")
        for _, linha in por_estado.iterrows():
            print(
                f"{str(linha['birth_state']):<22}{int(linha['n_speakers']):>7}"
                f"{100 * linha['wer_pooled']:>7.2f}%{100 * linha['substitution_rate']:>7.2f}%"
                f"{100 * linha['insertion_rate']:>7.2f}%"
            )
    else:
        print(
            f"\n=== Por estado: OMITIDO — cache de metadados ausente em {args.metadata} ==="
            "\n  Gere-o antes de reportar a quebra por estado; não há fallback."
        )

    # -------------------------------------------------------------- artefatos
    destino = args.outputs
    sufixo = f"_{version}"
    por_falante.to_csv(destino / f"wer_por_falante{sufixo}.csv", index=False)
    if por_estado is not None:
        por_estado.to_csv(destino / f"wer_por_estado{sufixo}.csv", index=False)
    resumo = {
        "normalizer_version": version,
        "model_key": args.model_key,
        "n_windows": len(registros),
        "bootstrap": {
            "n_resamples": reamostras.n_resamples,
            "seed": reamostras.seed,
            "stratify_by": reamostras.stratify_by,
            "ci_level": boot.ci_level,
            "ci_type": boot.ci_type,
            "aggregation": boot.aggregation,
            "stratum_sizes": reamostras.observed_stratum_sizes,
        },
        "by_region": {
            regiao: {
                "n_windows": agregados[regiao].n_windows,
                "n_speakers": agregados[regiao].n_speakers,
                "n_reference_words": agregados[regiao].n_reference_words,
                "wer_pooled": agregados[regiao].wer_pooled,
                "wer_macro": macro_average_wer(
                    [r for r in registros if regiao_de_janela[r.window_id] == regiao]
                ),
            }
            for regiao in ("NE", "SE")
        },
        "gaps": {campo: estimativas[campo].as_row() for campo in RATE_FIELDS},
        "ccdf": ccdf_rows,
        "age_bands": faixas_rows,
        "ne_concentration_asymmetric": concentracao,
        "symmetric_trim": aparamento,
        "exclusion_ledger": trilha.to_markdown(),
    }
    (destino / f"wer_regional{sufixo}.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - wer_regional{sufixo}.json"
        f"\n  - wer_por_falante{sufixo}.csv"
        + (f"\n  - wer_por_estado{sufixo}.csv" if por_estado is not None else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
