#!/usr/bin/env python
"""Comparação entre sistemas de ASR: os desfechos do pré-registro lado a lado.

Uso:
    uv run scripts/22_cross_system.py --config configs/analysis.yaml

Lê o que cada sistema já produziu (`scripts/08`, `11`, `16`, cada um na sua pasta) e
monta a tabela do `docs/preregistro_familias_asr.md`:

- **Desfechos primários**, por sistema: lacuna de substituição; lacuna nas chaves de
  busca; a mesma com escolaridade controlada. Em **pontos percentuais** e na
  **razão NE/SE**, as duas com IC 95% percentílico das MESMAS reamostras de falantes.
- **Reportado primeiro:** WER total e o pior caso sem inserções.
- **Nível de replicação** (§5): replica (mesmo sinal, IC exclui o nulo), consistente
  (mesmo sinal, IC inclui), não replica (sinal contrário ou nulo).
- **Secundário:** a diferença PAREADA sistema − `large_v3` da lacuna, nas janelas
  comuns, com a mesma reamostra b nos dois — possível porque o conjunto de falantes
  e a semente são os mesmos (`analysis/wer_gap.region_rate_replicates`).

**Conferências que falham alto.** Para cada sistema, as lacunas em pp recalculadas
aqui têm de ser IGUAIS às do JSON que o próprio sistema gravou (`wer_regional`,
`retrieval_keys`): se não forem, o script 22 está medindo outra coisa. E o
`large_v3` tem de reproduzir os números publicados no capítulo. O conjunto de chaves
tem de ter a mesma impressão digital em todos os sistemas.

A escolaridade controlada (script 16) entra como o 16 a calcula: por sistema, sem
pareamento, porque `standardize_gap` não expõe as reamostras (pré-registro §4). A
razão NE/SE desse desfecho é a das taxas padronizadas, nas reamostras do 16.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.wer_gap import gap_with_ci, region_rate_replicates  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.wer import HypothesisRow, compute_wer_records  # noqa: E402
from nefair.schema import WerRecord  # noqa: E402
from nefair.sistemas import SISTEMAS, ler_transcricoes  # noqa: E402

ORDEM = ("large_v3", "bp400_xlsr", "azure")
REFERENCIA = "large_v3"
# O pior caso sem inserções publicado (scripts/18): o large_v3 tem de reproduzi-lo.
# Lido do arquivo gravado pelo script 18, nunca digitado — um número digitado de memória
# diverge fácil na quarta casa decimal.
PUBLICADO_SEM_INSERCAO = Path("outputs/insertion_review_v1.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    return parser.parse_args(argv)


def _quantis(x: np.ndarray, nivel: float) -> tuple[float, float]:
    cauda = (1.0 - nivel) / 2.0
    return (
        float(np.quantile(x, cauda, method="linear")),
        float(np.quantile(x, 1.0 - cauda, method="linear")),
    )


def _nivel(estimativa: float, lo: float, nulo: float) -> str:
    if estimativa <= nulo:
        return "nao_replica"
    return "replica" if lo > nulo else "consistente"


def _medir(registros, regiao_de, reamostras, campo: str, nivel: float) -> dict:
    """Lacuna em pp e razão NE/SE, com IC, e as réplicas para o pareamento."""
    est = gap_with_ci(registros, regiao_de, reamostras, field=campo, ci_level=nivel)
    rep = region_rate_replicates(registros, reamostras, field=campo)
    razao = rep["NE"] / rep["SE"]
    rlo, rhi = _quantis(razao, nivel)
    return {
        "ne_pct": 100 * est.ne,
        "se_pct": 100 * est.se,
        "lacuna_pp": est.gap_pp,
        "ic_pp": [est.ci_lo_pp, est.ci_hi_pp],
        "nivel_pp": _nivel(est.gap_pp, est.ci_lo_pp, 0.0),
        "razao": est.ne / est.se,
        "ic_razao": [rlo, rhi],
        "nivel_razao": _nivel(est.ne / est.se, rlo, 1.0),
        "_rep_pp": 100.0 * (rep["NE"] - rep["SE"]),
        "_rep_log_razao": np.log(razao),
    }


def _conferir(nome: str, obtido: tuple, esperado: tuple) -> None:
    if tuple(obtido) != tuple(esperado):
        raise AssertionError(f"{nome}: recalculado {obtido} != gravado {esperado}")


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - relatório linear
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    versao = config.wer.normalizer_version
    boot = config.wer_bootstrap

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))
    regiao_de = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))

    presentes = [
        k
        for k in ORDEM
        if SISTEMAS[k].transcricoes.is_file()
        and (SISTEMAS[k].saidas / f"wer_regional_{versao}.json").is_file()
    ]
    print(f"sistemas com resultados: {presentes}")

    def reamostras_de(falantes) -> object:
        frame = pd.DataFrame(
            {"speaker_code": sorted(falantes), "region": [regiao_de[s] for s in sorted(falantes)]}
        )
        return make_speaker_resamples(
            frame, n_resamples=boot.n_resamples, seed=boot.seed, stratify_by=boot.stratify_by
        )

    resultados: dict[str, dict] = {}
    replicas: dict[str, dict] = {}
    impressoes: set[str] = set()
    for chave in presentes:
        s = SISTEMAS[chave]
        hip = ler_transcricoes(s.transcricoes)
        registros, _ = compute_wer_records(
            [
                HypothesisRow(
                    window_id=w,
                    speaker_code=falante_de[w],
                    model_key=s.model_key,
                    hypothesis=hip[w],
                )
                for w in sorted(janelas["window_id"])
                if w in hip
            ],
            referencias,
            version=versao,
        )
        reamostras = reamostras_de({r.speaker_code for r in registros})
        gravado = json.loads((s.saidas / f"wer_regional_{versao}.json").read_text("utf-8"))
        medidas = {}
        for campo in ("WER", "S", "I", "D"):
            m = _medir(registros, regiao_de, reamostras, campo, boot.ci_level)
            g = gravado["gaps"][campo]
            _conferir(
                f"{chave}/{campo}",
                (m["lacuna_pp"], *m["ic_pp"]),
                (g["gap_pp"], g["ci_lo_pp"], g["ci_hi_pp"]),
            )
            medidas[campo] = m
        sem_ins = [dataclasses.replace(r, insertions=0) for r in registros]
        medidas["WER_sem_insercao"] = _medir(sem_ins, regiao_de, reamostras, "WER", boot.ci_level)

        # Chaves de busca: as contagens por janela do scripts/11, reamostradas sobre
        # o mesmo conjunto de falantes que o 11 usa (todos os das janelas elegíveis).
        por_janela = pd.read_csv(s.saidas / f"retrieval_keys_por_janela_{versao}.csv")
        meta = json.loads(
            (s.saidas / f"retrieval_keys_por_janela_{versao}.meta.json").read_text("utf-8")
        )
        impressoes.add(meta["key_set_sha256"])
        registros_chave = [
            WerRecord(
                window_id=lin.window_id,
                speaker_code=lin.speaker_code,
                model_key=s.model_key,
                substitutions=int(lin.substitutions),
                insertions=0,
                deletions=int(lin.deletions),
                n_reference_words=int(lin.n_reference_words),
                normalizer_version=versao,
            )
            for lin in por_janela.itertuples(index=False)
        ]
        reamostras_chave = reamostras_de(set(regiao_de))
        m = _medir(registros_chave, regiao_de, reamostras_chave, "WER", boot.ci_level)
        k11 = json.loads((s.saidas / f"retrieval_keys_{versao}.json").read_text("utf-8"))["main"]
        _conferir(
            f"{chave}/chaves",
            (m["lacuna_pp"], *m["ic_pp"]),
            (k11["key_gap_pp"], k11["key_ci_lo_pp"], k11["key_ci_hi_pp"]),
        )
        medidas["chaves"] = m

        esc = json.loads((s.saidas / "education_control.json").read_text("utf-8"))["gaps"]["CHAVES"]
        medidas["chaves_escolaridade"] = {
            "ne_pct": esc["standardized_ne_pct"],
            "se_pct": esc["standardized_se_pct"],
            "lacuna_pp": esc["standardized_pp"],
            "ic_pp": [esc["ci_lo_pp"], esc["ci_hi_pp"]],
            "nivel_pp": _nivel(esc["standardized_pp"], esc["ci_lo_pp"], 0.0),
            "razao": esc["ratio"],
            "ic_razao": [esc["ratio_ci_lo"], esc["ratio_ci_hi"]],
            "nivel_razao": _nivel(esc["ratio"], esc["ratio_ci_lo"], 1.0),
            "bruta_pp": esc["crude_pp"],
            "nota": (
                "do scripts/16; por sistema, sem pareamento; taxas padronizadas por "
                "escolaridade, nos falantes com estrato, e razão nas reamostras do 16"
            ),
        }

        if chave == REFERENCIA:
            pub = json.loads(PUBLICADO_SEM_INSERCAO.read_text("utf-8"))["lacuna_wer"][
                "sem_nenhuma_insercao"
            ]
            m = medidas["WER_sem_insercao"]
            _conferir(
                "publicado/WER_sem_insercao",
                (m["lacuna_pp"], *m["ic_pp"]),
                (pub["gap_pp"], pub["ci_lo_pp"], pub["ci_hi_pp"]),
            )

        replicas[chave] = {
            nome: (m.get("_rep_pp"), m.get("_rep_log_razao"))
            for nome, m in medidas.items()
            if "_rep_pp" in m
        }
        resultados[chave] = {
            "cobertura": len(registros),
            "medidas": {
                nome: {k: v for k, v in m.items() if not k.startswith("_")}
                for nome, m in medidas.items()
            },
        }

    if len(impressoes) != 1:
        raise AssertionError(f"conjunto de chaves difere entre sistemas: {impressoes}")

    # ------------------------------------------------ pareado contra o large_v3
    pareado: dict[str, dict] = {}
    for chave in presentes:
        if chave == REFERENCIA:
            continue
        if resultados[chave]["cobertura"] != resultados[REFERENCIA]["cobertura"]:
            raise NotImplementedError(
                f"{chave} cobre {resultados[chave]['cobertura']} janelas e o large_v3 "
                f"{resultados[REFERENCIA]['cobertura']}: o pareamento nas janelas comuns "
                "ainda não está implementado (pré-registro §7). Parar e decidir."
            )
        pareado[chave] = {}
        for nome in ("S", "chaves", "WER", "WER_sem_insercao"):
            pp_a, lr_a = replicas[chave][nome]
            pp_b, lr_b = replicas[REFERENCIA][nome]
            dif_pp = pp_a - pp_b
            dif_lr = lr_a - lr_b
            obs_pp = (
                resultados[chave]["medidas"][nome]["lacuna_pp"]
                - resultados[REFERENCIA]["medidas"][nome]["lacuna_pp"]
            )
            obs_rr = (
                resultados[chave]["medidas"][nome]["razao"]
                / resultados[REFERENCIA]["medidas"][nome]["razao"]
            )
            lo_lr, hi_lr = _quantis(dif_lr, boot.ci_level)
            pareado[chave][nome] = {
                "diferenca_pp": obs_pp,
                "ic_pp": list(_quantis(dif_pp, boot.ci_level)),
                "razao_das_razoes": obs_rr,
                "ic_razao_das_razoes": [float(np.exp(lo_lr)), float(np.exp(hi_lr))],
            }

    saida = {
        "preregistro": "docs/preregistro_familias_asr.md",
        "normalizer_version": versao,
        "bootstrap": {
            "n_resamples": boot.n_resamples,
            "seed": boot.seed,
            "ci_level": boot.ci_level,
        },
        "key_set_sha256": next(iter(impressoes)),
        "sistemas": resultados,
        "pareado_contra_large_v3": pareado,
    }
    (args.outputs / "cross_system_v1.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    linhas = []
    for chave, r in resultados.items():
        for nome, m in r["medidas"].items():
            linhas.append(
                {
                    "sistema": chave,
                    "desfecho": nome,
                    "ne_pct": m.get("ne_pct"),
                    "se_pct": m.get("se_pct"),
                    "lacuna_pp": m["lacuna_pp"],
                    "ic_lo_pp": m["ic_pp"][0],
                    "ic_hi_pp": m["ic_pp"][1],
                    "nivel_pp": m["nivel_pp"],
                    "razao": m.get("razao"),
                    "ic_lo_razao": (m.get("ic_razao") or [None, None])[0],
                    "ic_hi_razao": (m.get("ic_razao") or [None, None])[1],
                    "nivel_razao": m.get("nivel_razao"),
                }
            )
    pd.DataFrame(linhas).to_csv(args.outputs / "cross_system_v1.csv", index=False)

    rotulos = {
        "WER": "WER total",
        "WER_sem_insercao": "WER sem inserção",
        "S": "substituição",
        "chaves": "chaves de busca",
        "chaves_escolaridade": "chaves, escolaridade",
        "I": "inserção",
        "D": "deleção",
    }
    print(
        f"\n{'desfecho':<22}{'sistema':<12}{'lacuna pp':>11}{'IC 95%':>20}"
        f"{'razão':>8}{'IC 95%':>16}  nível (pp / razão)"
    )
    for nome in ("WER", "WER_sem_insercao", "S", "chaves", "chaves_escolaridade"):
        for chave in presentes:
            m = resultados[chave]["medidas"][nome]
            razao = (
                f"{m['razao']:>7.2f}x [{m['ic_razao'][0]:.2f}; {m['ic_razao'][1]:.2f}]"
                if "razao" in m
                else " " * 24
            )
            print(
                f"{rotulos[nome]:<22}{chave:<12}{m['lacuna_pp']:>+10.2f} "
                f"[{m['ic_pp'][0]:+6.2f}; {m['ic_pp'][1]:+6.2f}] {razao}  "
                f"{m['nivel_pp']} / {m.get('nivel_razao', '—')}"
            )
    for chave, p in pareado.items():
        print(f"\npareado {chave} − large_v3:")
        for nome, d in p.items():
            print(
                f"  {rotulos[nome]:<20}{d['diferenca_pp']:+7.2f} pp [{d['ic_pp'][0]:+.2f}; "
                f"{d['ic_pp'][1]:+.2f}]   razão das razões {d['razao_das_razoes']:.2f} "
                f"[{d['ic_razao_das_razoes'][0]:.2f}; {d['ic_razao_das_razoes'][1]:.2f}]"
            )
    print(
        f"\n-> {args.outputs / 'cross_system_v1.json'}\n-> {args.outputs / 'cross_system_v1.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
