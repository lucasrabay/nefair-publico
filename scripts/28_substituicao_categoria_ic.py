#!/usr/bin/env python
"""IC da lacuna de substituição por categoria de forma.

Uso:
    uv run scripts/28_substituicao_categoria_ic.py --config configs/analysis.yaml

A tabela das categorias de substituição (`09_error_pairs.py`) traz a lacuna
NE−SE de cada categoria sem intervalo de confiança. Este script calcula esse
intervalo.

Este script não classifica nada de novo nem escolhe nada. A classificação é a
função `classificar` do `09_error_pairs.py`, importada de lá, e o bootstrap é o
de falantes do `08_wer_regional.py`, com os mesmos parâmetros de
`wer_bootstrap` e montado da mesma forma, o que dá as MESMAS reamostras. Cada
categoria vira um conjunto de registros em que a contagem de substituições da
janela é só a da categoria, com o mesmo denominador, e passa por `gap_with_ci`.

Duas conferências param o script se falharem:

- em toda janela, as quatro categorias somam as substituições do `WerRecord`;
- a lacuna de substituição total recalculada aqui é a do
  `wer_regional_<versão>.json`, e as contagens por categoria e região são as do
  `error_pairs_<versão>.json`, quando esses arquivos existem.

Como as quatro taxas têm o mesmo denominador, as lacunas pontuais das categorias
somam a lacuna de substituição. Os intervalos não somam.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.wer_gap import GapEstimate, gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.wer import (  # noqa: E402
    HypothesisRow,
    compute_wer_records,
    extract_edit_pairs,
)
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402

# Tolerância das conferências contra os JSON já versionados. Os valores saem do
# mesmo código e das mesmas reamostras, então a diferença esperada é zero; a
# folga cobre só a ida e volta pelo JSON.
TOLERANCIA = 1e-9


def _modulo_error_pairs():
    """Carrega `09_error_pairs.py` como módulo, para reusar `classificar`.

    O nome do arquivo começa por dígito e não é importável com `import`. Copiar a
    função para cá criaria duas classificações que poderiam divergir.
    """
    caminho = Path(__file__).resolve().parent / "09_error_pairs.py"
    spec = importlib.util.spec_from_file_location("error_pairs_09", caminho)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {caminho}.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IC da lacuna de substituição por categoria de forma."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--system",
        default=None,
        help="Sistema registrado em `nefair.sistemas` (default: large_v3).",
    )
    parser.add_argument("--transcriptions", type=Path, default=None)
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument("--outputs", type=Path, default=None)
    parser.add_argument("--normalizer", default=None)
    parser.add_argument("--model-key", default=None)
    return parser.parse_args(argv)


def _linha(nome: str, est: GapEstimate, n_ne: int, n_se: int) -> dict[str, object]:
    return {
        "category": nome,
        "NE_n": n_ne,
        "SE_n": n_se,
        "NE_per100": 100 * est.ne,
        "SE_per100": 100 * est.se,
        "gap_per100": est.gap_pp,
        "ci_lo_per100": est.ci_lo_pp,
        "ci_hi_per100": est.ci_hi_pp,
        "crosses_zero": est.crosses_zero,
        "frac_positive": est.frac_positive,
    }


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
    error_pairs = _modulo_error_pairs()
    categorias: tuple[str, ...] = error_pairs.CATEGORIAS

    # Mesma montagem do `08_wer_regional.py`, na mesma ordem: é o que garante as
    # mesmas reamostras e, portanto, o mesmo IC da substituição total.
    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))
    regiao_de_falante = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))

    cache = ler_transcricoes(args.transcriptions)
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
    print("\n".join(trilha.to_markdown()))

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
        f"| estratificado por {reamostras.stratify_by} | {100 * boot.ci_level:.0f}%"
        f"\n- falantes por estrato: {reamostras.observed_stratum_sizes}"
    )

    # ------------------------------------------- contagem por janela e categoria
    por_janela: dict[str, Counter[str]] = {}
    for registro in registros:
        pares = extract_edit_pairs(
            referencias[registro.window_id], cache[registro.window_id], version=version
        )
        contagem: Counter[str] = Counter(
            error_pairs.classificar(par.reference, par.hypothesis)
            for par in pares
            if par.kind == "substitute"
        )
        if sum(contagem.values()) != registro.substitutions:
            raise AssertionError(
                f"Categorias não somam as substituições em {registro.window_id}: "
                f"{sum(contagem.values())} != {registro.substitutions}"
            )
        desconhecidas = set(contagem) - set(categorias)
        if desconhecidas:
            raise AssertionError(f"Categoria fora de CATEGORIAS: {sorted(desconhecidas)}")
        por_janela[registro.window_id] = contagem

    # ------------------------------------------------------ lacuna por categoria
    total = gap_with_ci(registros, regiao_de_falante, reamostras, field="S", ci_level=boot.ci_level)
    print("\n=== Lacuna NE−SE de substituição por categoria (por 100 palavras) ===")
    print(
        f"{'categoria':<18}{'NE n':>7}{'NE/100':>8}{'SE n':>7}{'SE/100':>8}"
        f"{'lacuna':>8}{'IC 95%':>18}{'> 0':>8}"
    )
    linhas: list[dict[str, object]] = []
    for categoria in categorias:
        registros_cat = [
            replace(
                r,
                substitutions=por_janela[r.window_id][categoria],
                insertions=0,
                deletions=0,
            )
            for r in registros
        ]
        est = gap_with_ci(
            registros_cat, regiao_de_falante, reamostras, field="S", ci_level=boot.ci_level
        )
        n = {
            regiao: sum(
                r.substitutions
                for r in registros_cat
                if regiao_de_falante[r.speaker_code] == regiao
            )
            for regiao in ("NE", "SE")
        }
        linhas.append(_linha(categoria, est, n["NE"], n["SE"]))
    n_total = {
        regiao: sum(
            r.substitutions for r in registros if regiao_de_falante[r.speaker_code] == regiao
        )
        for regiao in ("NE", "SE")
    }
    linha_total = _linha("total", total, n_total["NE"], n_total["SE"])
    for linha in (*linhas, linha_total):
        print(
            f"{linha['category']:<18}{linha['NE_n']:>7}{linha['NE_per100']:>8.2f}"
            f"{linha['SE_n']:>7}{linha['SE_per100']:>8.2f}{linha['gap_per100']:>+8.2f}"
            f"   [{linha['ci_lo_per100']:>+6.2f}, {linha['ci_hi_per100']:>+6.2f}]"
            f"{100 * linha['frac_positive']:>7.2f}%"  # type: ignore[operator]
        )

    # -------------------------------------------------------------- conferências
    soma = sum(float(linha["gap_per100"]) for linha in linhas)  # type: ignore[arg-type]
    if abs(soma - total.gap_pp) > TOLERANCIA:
        raise AssertionError(f"Lacunas das categorias não somam a total: {soma} != {total.gap_pp}")

    conferido: dict[str, bool] = {"wer_regional": False, "error_pairs": False}
    destino = args.outputs
    caminho_wer = destino / f"wer_regional_{version}.json"
    if caminho_wer.is_file():
        publicado = json.loads(caminho_wer.read_text(encoding="utf-8"))["gaps"]["S"]
        for chave, valor in (
            ("gap_pp", total.gap_pp),
            ("ci_lo_pp", total.ci_lo_pp),
            ("ci_hi_pp", total.ci_hi_pp),
        ):
            if abs(publicado[chave] - valor) > TOLERANCIA:
                raise AssertionError(
                    f"Substituição total diverge de {caminho_wer.name} em {chave}: "
                    f"{valor} != {publicado[chave]}"
                )
        conferido["wer_regional"] = True
    caminho_pares = destino / f"error_pairs_{version}.json"
    if caminho_pares.is_file():
        publicado_cat = {
            linha["category"]: linha
            for linha in json.loads(caminho_pares.read_text(encoding="utf-8"))["by_category"]
        }
        for linha in linhas:
            antigo = publicado_cat[str(linha["category"])]
            if (antigo["NE_n"], antigo["SE_n"]) != (linha["NE_n"], linha["SE_n"]) or abs(
                antigo["gap_per100"] - float(linha["gap_per100"])  # type: ignore[arg-type]
            ) > TOLERANCIA:
                raise AssertionError(
                    f"Categoria {linha['category']} diverge de {caminho_pares.name}."
                )
        conferido["error_pairs"] = True
    print(
        f"\n- soma das categorias = substituição total: {soma:+.4f} = {total.gap_pp:+.4f}"
        f"\n- conferido contra {caminho_wer.name}: {conferido['wer_regional']}"
        f"\n- conferido contra {caminho_pares.name}: {conferido['error_pairs']}"
    )

    resumo = {
        "normalizer_version": version,
        "model_key": args.model_key,
        "n_windows": len(registros),
        "unit": "por 100 palavras de referência (igual a pontos percentuais da taxa)",
        "bootstrap": {
            "n_resamples": reamostras.n_resamples,
            "seed": reamostras.seed,
            "stratify_by": reamostras.stratify_by,
            "ci_level": boot.ci_level,
            "ci_type": boot.ci_type,
            "stratum_sizes": reamostras.observed_stratum_sizes,
        },
        "by_category": linhas,
        "total": linha_total,
        "checks": {
            "categories_sum_to_substitutions_in_every_window": True,
            "category_gaps_sum_to_total": True,
            "total_matches_wer_regional": conferido["wer_regional"],
            "counts_match_error_pairs": conferido["error_pairs"],
        },
        "exclusion_ledger": trilha.to_markdown(),
    }
    saida = destino / f"substituicao_categoria_ic_{version}.json"
    saida.write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n# escrito: {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
