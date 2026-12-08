#!/usr/bin/env python
"""Experimento de busca, passo 2: o documento é encontrado? Por sistema de ASR.

Uso:
    uv run scripts/26_search_eval.py --config configs/analysis.yaml
    uv run scripts/26_search_eval.py --config configs/analysis.yaml --system azure

Indexa as transcrições de UM sistema, busca com as consultas congeladas pelo
`scripts/25` e mede, por região, a fração das buscas em que o documento certo não
aparece. Tudo o que é medido e como se lê está fixado em
`docs/preregistro_busca.md`; os parâmetros, em `configs/search.yaml`.

**Ordem que o script impõe.**

1. Refaz as consultas a partir da referência e confere a impressão digital contra a
   commitada (`busca_consultas_v1.meta.json`). Se diferir, para.
2. Só então lê as transcrições do sistema e monta os índices.
3. Aplica o PORTÃO (§8 do pré-registro) com números agregados, sem quebra por região.
   Se falhar, grava o veredito e sai com código 1, sem calcular nada por região.
4. Calcula por região, com o bootstrap de falantes de `wer_bootstrap`.

Saídas, na pasta do sistema (só contagens; nenhum texto do MuPe):

- `busca_portao_v1.json`: o portão, agregado.
- `busca_v1.json`: P1, P2 e os secundários S1 a S7.
- `busca_por_falante_v1.csv`: numeradores e denominadores por falante, para a
  comparação pareada entre sistemas do `scripts/27`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.education import SEM_ESTRATO, standardize_gap  # noqa: E402
from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.search import (  # noqa: E402
    REGIOES,
    Indice,
    analisar_tolerante,
    avaliar_compostas,
    avaliar_pares,
    carregar_config,
    carregar_referencia,
    chaves_conferidas,
    documentos_por_falante,
    impressao_digital,
    intrusos,
    medir,
    montar_consultas,
    nivel,
    quantis,
    somar_por_falante,
)
from nefair.analysis.wer_gap import gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize  # noqa: E402
from nefair.schema import WerRecord  # noqa: E402
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--search-config", type=Path, default=Path("configs/search.yaml"))
    p.add_argument(
        "--system", default=None, help="Sistema de `nefair.sistemas` (default: large_v3)."
    )
    p.add_argument("--transcriptions", type=Path, default=None)
    p.add_argument("--model-key", default=None)
    p.add_argument("--outputs", type=Path, default=None)
    p.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    p.add_argument(
        "--consultas-meta",
        type=Path,
        default=None,
        help="Impressão digital congelada pelo scripts/25 (default: em outputs/).",
    )
    p.add_argument(
        "--strata",
        type=Path,
        default=Path("outputs/education_control_por_falante.csv"),
        help="Estrato de escolaridade por falante (saída do scripts/16).",
    )
    p.add_argument(
        "--so-portao",
        action="store_true",
        help="Para depois do portão agregado, sem calcular nada por região.",
    )
    return p.parse_args(argv)


def _taxa(falhas: list[bool]) -> float:
    return sum(falhas) / len(falhas) if falhas else float("nan")


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - relatório linear
    args = parse_args(argv)
    sistema = resolver(
        args.system, transcricoes=args.transcriptions, saidas=args.outputs, model_key=args.model_key
    )
    config = load_analysis_config(args.config)
    versao = config.wer.normalizer_version
    boot = config.wer_bootstrap
    busca = carregar_config(args.search_config)
    if args.consultas_meta is None:
        args.consultas_meta = Path("outputs") / f"busca_consultas_{busca.versao}.meta.json"
    destino = sistema.saidas
    kb = {"k1": busca.k1, "b": busca.b}

    # ------------------------------ 1. consultas, só da referência, conferidas
    referencia = carregar_referencia(args.windows, versao)
    tokens_ref, falante_de = referencia.tokens, referencia.falante_de
    regiao_de_falante, regiao_de = referencia.regiao_de_falante, referencia.regiao_de
    chaves = chaves_conferidas(tokens_ref, busca)
    consultas = montar_consultas(tokens_ref, falante_de, chaves, busca)
    digital = impressao_digital(consultas.linhas())
    congelado = json.loads(args.consultas_meta.read_text(encoding="utf-8"))
    if digital != congelado["consultas_sha256"]:
        raise AssertionError(
            f"consultas com impressão digital {digital}; a congelada em {args.consultas_meta} é "
            f"{congelado['consultas_sha256']}. Rodar o scripts/25 e conferir o que mudou."
        )
    ref = consultas.indice_ref

    # ------------------------------------------------ 2. índices do sistema
    hipoteses = ler_transcricoes(sistema.transcricoes)
    ausentes = sorted(set(tokens_ref) - set(hipoteses))
    if ausentes:
        raise AssertionError(
            f"{len(ausentes)} janela(s) sem transcrição em {sistema.transcricoes}, ex.: "
            f"{ausentes[:3]}. O pré-registro (§3) manda parar."
        )
    tokens_asr = {w: normalize(hipoteses[w], versao).split() for w in sorted(tokens_ref)}
    indice = Indice(tokens_asr)
    indice_falante = Indice(documentos_por_falante(tokens_asr, falante_de))
    indice_tolerante = Indice({w: analisar_tolerante(t) for w, t in tokens_asr.items()})

    cortes_p1 = tuple(sorted({busca.top_k, *busca.item_conhecido_top_k}))
    tol = busca.tolerancia_de_empate
    av_p1 = avaliar_pares(indice, consultas.p1, cortes=cortes_p1, tolerancia=tol, **kb)
    falha_p1 = av_p1.falhas(busca.top_k)
    e_s1 = [p.df == busca.item_conhecido_df for p in consultas.p1]
    falha_s1 = {
        k: [f for f, s in zip(av_p1.falhas(k), e_s1, strict=True) if s]
        for k in busca.item_conhecido_top_k
    }
    pos_s2 = avaliar_compostas(indice, consultas.s2, **kb)
    falha_s2 = {k: [p is None or p > k for p in pos_s2] for k in busca.dois_termos_top_k}
    rr_s2 = [0.0 if p is None else 1.0 / p for p in pos_s2]
    av_s3 = avaliar_pares(
        indice_falante, consultas.s3, cortes=(busca.falante_top_k,), tolerancia=tol, **kb
    )
    falha_s3 = av_s3.falhas(busca.falante_top_k)
    av_s4 = avaliar_pares(
        indice_tolerante, consultas.s4, cortes=(busca.tolerante_top_k,), tolerancia=tol, **kb
    )
    falha_s4 = av_s4.falhas(busca.tolerante_top_k)

    # -------------------------------------- 3. portão — agregado, sem região
    na_ref = avaliar_pares(ref, consultas.p1, cortes=(busca.top_k,), tolerancia=tol, **kb)
    falhas_na_ref = sum(na_ref.falhas(busca.top_k))
    s2_na_ref = set(avaliar_compostas(ref, consultas.s2, **kb))
    por_janela = pd.read_csv(destino / f"retrieval_keys_por_janela_{versao}.csv")
    meta_chaves = json.loads(
        (destino / f"retrieval_keys_por_janela_{versao}.meta.json").read_text(encoding="utf-8")
    )
    ancora = float(
        (por_janela["substitutions"].sum() + por_janela["deletions"].sum())
        / por_janela["n_reference_words"].sum()
    )
    taxa_p1 = _taxa(falha_p1)
    p1_falhas_falante = somar_por_falante(falha_p1, (p.documento for p in consultas.p1), falante_de)
    p1_pares_falante = somar_por_falante(
        (1 for _ in consultas.p1), (p.documento for p in consultas.p1), falante_de
    )
    agregadas = {
        "P1": taxa_p1,
        **{f"S1_top{k}": _taxa(v) for k, v in falha_s1.items()},
        **{f"S2_top{k}": _taxa(v) for k, v in falha_s2.items()},
        "S3": _taxa(falha_s3),
        "S4": _taxa(falha_s4),
    }
    checagens = {
        "g1_documentos_no_indice": {
            "regra": f"= {busca.n_documentos}",
            "valor": indice.n_docs,
            "ok": indice.n_docs == busca.n_documentos,
        },
        "g1_chaves_iguais_as_do_scripts_11": {
            "regra": busca.chaves_sha256,
            "valor": meta_chaves["key_set_sha256"],
            "ok": meta_chaves["key_set_sha256"] == busca.chaves_sha256,
        },
        "g1_consultas_iguais_as_congeladas": {
            "regra": congelado["consultas_sha256"],
            "valor": digital,
            "ok": True,
        },
        "g1_p1_no_indice_da_referencia": {
            "regra": "= 0 falhas",
            "valor": int(falhas_na_ref),
            "ok": falhas_na_ref == 0,
        },
        "g1_s2_origem_em_primeiro_na_referencia": {
            "regra": "todas na posição 1",
            "valor": sorted(str(p) for p in s2_na_ref),
            "ok": s2_na_ref <= {1},
        },
        "g1_soma_por_falante": {
            "regra": f"= {len(consultas.p1)} pares",
            "valor": int(sum(p1_pares_falante.values())),
            "ok": int(sum(p1_pares_falante.values())) == len(consultas.p1)
            and int(sum(p1_falhas_falante.values())) == sum(falha_p1),
        },
        "g2_ancora": {
            "regra": (
                f"taxa agregada de P1 entre {busca.ancora_min}x e {busca.ancora_max}x a taxa "
                "agregada de chaves erradas do mesmo sistema"
            ),
            "taxa_p1": taxa_p1,
            "taxa_de_chaves_erradas": ancora,
            "valor": taxa_p1 / ancora,
            "ok": busca.ancora_min <= taxa_p1 / ancora <= busca.ancora_max,
        },
    }
    aprovado = all(c["ok"] for c in checagens.values())
    no_piso = {nome: bool(taxa < busca.piso_de_falha_agregada) for nome, taxa in agregadas.items()}
    portao = {
        "preregistro": "docs/preregistro_busca.md (§8)",
        "model_key": sistema.model_key,
        "sem_quebra_por_regiao": True,
        "aprovado": aprovado,
        "checagens": checagens,
        "taxa_agregada_de_falha": agregadas,
        "piso_de_falha_agregada": busca.piso_de_falha_agregada,
        "no_piso": no_piso,
    }
    (destino / f"busca_portao_{busca.versao}.json").write_text(
        json.dumps(portao, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"=== Portão ({sistema.model_key}) — agregado, sem quebra por região ===")
    for nome, c in checagens.items():
        valor = c["valor"] if not isinstance(c["valor"], float) else f"{c['valor']:.3f}"
        if nome.startswith("g1_c"):
            valor = str(valor)[:16] + "…"
        print(f"  [{'ok' if c['ok'] else 'FALHA'}] {nome}: {valor}")
    print(
        f"  âncora: P1 agregada {100 * taxa_p1:.2f}% | chaves erradas {100 * ancora:.2f}% | "
        f"razão {taxa_p1 / ancora:.3f}"
    )
    print("  taxa agregada de falha por desfecho:")
    for nome, taxa in agregadas.items():
        print(f"    {nome:<9}{100 * taxa:>7.2f}%{'   NO PISO' if no_piso[nome] else ''}")
    if not aprovado:
        print("\nPORTÃO REPROVADO. Nenhum número por região foi calculado (pré-registro §8).")
        return 1
    if args.so_portao:
        print("\nPortão aprovado. `--so-portao`: nenhum número por região foi calculado.")
        return 0

    # ------------------------------------------------------- 4. por região
    frame = pd.DataFrame(
        {
            "speaker_code": sorted(regiao_de_falante),
            "region": [regiao_de_falante[s] for s in sorted(regiao_de_falante)],
        }
    )
    reamostras = make_speaker_resamples(
        frame, n_resamples=boot.n_resamples, seed=boot.seed, stratify_by=boot.stratify_by
    )
    identidade = {s: s for s in regiao_de_falante}

    def por_falante(valores, documentos, mapa=falante_de) -> dict[str, float]:
        return somar_por_falante(valores, documentos, mapa)

    docs_p1 = [p.documento for p in consultas.p1]
    docs_s1 = [d for d, s in zip(docs_p1, e_s1, strict=True) if s]
    docs_s2 = [c.documento for c in consultas.s2]
    docs_s3 = [p.documento for p in consultas.s3]
    docs_s4 = [p.documento for p in consultas.s4]

    def um(docs: list[str]) -> list[int]:
        return [1] * len(docs)

    colunas: dict[str, dict[str, float]] = {
        "p1_falhas": por_falante(falha_p1, docs_p1),
        "p1_pares": por_falante(um(docs_p1), docs_p1),
        "s1_pares": por_falante(um(docs_s1), docs_s1),
        "s2_consultas": por_falante(um(docs_s2), docs_s2),
        "s2_rr": por_falante(rr_s2, docs_s2),
        "s3_falhas": por_falante(falha_s3, docs_s3, identidade),
        "s3_pares": por_falante(um(docs_s3), docs_s3, identidade),
        "s4_falhas": por_falante(falha_s4, docs_s4),
        "s4_pares": por_falante(um(docs_s4), docs_s4),
    }
    for k, v in falha_s1.items():
        colunas[f"s1_falhas_top{k}"] = por_falante(v, docs_s1)
    for k, v in falha_s2.items():
        colunas[f"s2_falhas_top{k}"] = por_falante(v, docs_s2)
    # S7: fração de pares com falha em cada janela, somada por falante.
    falhas_janela = Counter()
    pares_janela = Counter()
    for f, d in zip(falha_p1, docs_p1, strict=True):
        falhas_janela[d] += f
        pares_janela[d] += 1
    janelas_com_par = sorted(pares_janela)
    colunas["s7_soma_das_fracoes"] = por_falante(
        (falhas_janela[w] / pares_janela[w] for w in janelas_com_par), janelas_com_par
    )
    colunas["s7_janelas"] = por_falante(um(janelas_com_par), janelas_com_par)

    def m(num: str, den: str):
        return medir(colunas[num], colunas[den], reamostras, ci_level=boot.ci_level)

    p1 = m("p1_falhas", "p1_pares")

    # Conferência: `medir` tem de reproduzir `gap_with_ci`, a máquina dos ICs do capítulo.
    registros = [
        WerRecord(
            window_id=w,
            speaker_code=falante_de[w],
            model_key=sistema.model_key,
            substitutions=0,
            insertions=0,
            deletions=int(falhas_janela[w]),
            n_reference_words=int(pares_janela[w]),
            normalizer_version=versao,
        )
        for w in janelas_com_par
    ]
    conferencia = gap_with_ci(
        registros, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level
    )
    for nome, meu, dele in (
        ("lacuna", 100 * p1.lacuna, conferencia.gap_pp),
        ("ic_lo", 100 * p1.lacuna_ic[0], conferencia.ci_lo_pp),
        ("ic_hi", 100 * p1.lacuna_ic[1], conferencia.ci_hi_pp),
    ):
        if abs(meu - dele) > 1e-9:
            raise AssertionError(f"`medir` e `gap_with_ci` divergem em {nome}: {meu} != {dele}.")

    # P2: a mesma lacuna com a escolaridade controlada, como no scripts/16.
    estratos = pd.read_csv(args.strata)[["speaker_code", "region", "stratum"]]
    estratos = estratos[estratos["stratum"] != SEM_ESTRATO].copy()
    divergentes = [
        s
        for s, r in zip(estratos["speaker_code"], estratos["region"], strict=True)
        if regiao_de_falante.get(s) != r
    ]
    if divergentes:
        raise AssertionError(f"{args.strata}: região diverge das janelas em {divergentes[:3]}.")
    estratos["substitutions"] = 0
    estratos["insertions"] = 0
    estratos["deletions"] = [int(colunas["p1_falhas"].get(s, 0)) for s in estratos["speaker_code"]]
    estratos["n_reference_words"] = [
        int(colunas["p1_pares"].get(s, 0)) for s in estratos["speaker_code"]
    ]
    reamostras_estrato = make_speaker_resamples(
        estratos[["speaker_code", "region"]],
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    p2 = standardize_gap(estratos, reamostras_estrato, field="WER", ci_level=boot.ci_level)

    # S6: busca contra o proxy do scripts/11, nas mesmas reamostras.
    proxy = medir(
        somar_por_falante(
            por_janela["substitutions"] + por_janela["deletions"],
            por_janela["window_id"],
            falante_de,
        ),
        somar_por_falante(por_janela["n_reference_words"], por_janela["window_id"], falante_de),
        reamostras,
        ci_level=boot.ci_level,
    )
    publicado = json.loads((destino / f"retrieval_keys_{versao}.json").read_text(encoding="utf-8"))[
        "main"
    ]
    for nome, meu, dele in (
        ("lacuna", 100 * proxy.lacuna, publicado["key_gap_pp"]),
        ("ic_lo", 100 * proxy.lacuna_ic[0], publicado["key_ci_lo_pp"]),
        ("ic_hi", 100 * proxy.lacuna_ic[1], publicado["key_ci_hi_pp"]),
    ):
        if abs(meu - dele) > 1e-9:
            raise AssertionError(
                f"proxy recalculado difere do scripts/11 em {nome}: {meu} != {dele}."
            )
    dif_pp = 100 * ((p1.rep_ne - p1.rep_se) - (proxy.rep_ne - proxy.rep_se))
    dif_log = np.log(p1.rep_ne / p1.rep_se) - np.log(proxy.rep_ne / proxy.rep_se)
    lo_log, hi_log = quantis(dif_log, boot.ci_level)
    s6 = {
        "proxy": proxy.linha(),
        "diferenca_pp": 100 * (p1.lacuna - proxy.lacuna),
        "diferenca_ic_pp": list(quantis(dif_pp, boot.ci_level)),
        "razao_das_razoes": p1.razao / proxy.razao,
        "razao_das_razoes_ic": [float(np.exp(lo_log)), float(np.exp(hi_log))],
    }

    # S5: resultado errado, descritivo.
    intrusas = intrusos(indice, ref, {p.termo for p in consultas.p1}, top_k=busca.top_k, **kb)
    palavras = Counter()
    for w, lista in tokens_ref.items():
        palavras[regiao_de[w]] += len(lista)
    n_intrusas = Counter(regiao_de[d] for _, d in intrusas)
    s5 = {
        r: {
            "janelas_intrusas": int(n_intrusas[r]),
            "palavras_de_referencia": int(palavras[r]),
            "por_mil_palavras": 1000 * n_intrusas[r] / palavras[r],
        }
        for r in REGIOES
    }

    mrr = m("s2_rr", "s2_consultas")
    resultado = {
        "preregistro": "docs/preregistro_busca.md",
        "versao": busca.versao,
        "model_key": sistema.model_key,
        "normalizer_version": versao,
        "key_set_sha256": busca.chaves_sha256,
        "consultas_sha256": digital,
        "bootstrap": {
            "n_resamples": reamostras.n_resamples,
            "seed": reamostras.seed,
            "stratify_by": reamostras.stratify_by,
            "ci_level": boot.ci_level,
            "stratum_sizes": reamostras.observed_stratum_sizes,
            "unit": "falante",
        },
        "unidades": {
            "taxas": "% das unidades com falha (documento fora dos primeiros k)",
            "lacuna": "NE − SE, em pontos percentuais",
            "razao": "NE / SE",
        },
        "portao": {"aprovado": True, "arquivo": f"busca_portao_{busca.versao}.json"},
        "no_piso": no_piso,
        "primario": {
            "P1": {
                "definicao": f"par (termo, janela relevante) fora dos {busca.top_k} primeiros",
                "n_pares": {
                    r: int(sum(v for s, v in p1_pares_falante.items() if regiao_de_falante[s] == r))
                    for r in REGIOES
                },
                **p1.linha(),
            },
            "P2": {
                "definicao": "P1 com a escolaridade controlada (padronização direta)",
                "n_falantes": len(estratos),
                **p2.as_row(),
                "nivel_lacuna": nivel(p2.standardized_pp, p2.ci_lo_pp, 0.0),
                "nivel_razao": nivel(p2.ratio, p2.ratio_ci_lo, 1.0),
            },
        },
        "secundarios": {
            "S1": {f"top{k}": m(f"s1_falhas_top{k}", "s1_pares").linha() for k in falha_s1},
            "S2": {
                **{f"top{k}": m(f"s2_falhas_top{k}", "s2_consultas").linha() for k in falha_s2},
                "mrr": {
                    "ne": mrr.ne,
                    "se": mrr.se,
                    "lacuna": mrr.lacuna,
                    "lacuna_ic": list(mrr.lacuna_ic),
                    "nota": "MRR_NE − MRR_SE; negativo = NE pior",
                },
            },
            "S3": m("s3_falhas", "s3_pares").linha(),
            "S4": m("s4_falhas", "s4_pares").linha(),
            "S5": s5,
            "S6": s6,
            "S7": m("s7_soma_das_fracoes", "s7_janelas").linha(),
        },
        "empates_na_borda": {
            "P1": {str(k): int(v) for k, v in av_p1.empates_na_borda.items()},
            "S3": {str(k): int(v) for k, v in av_s3.empates_na_borda.items()},
            "S4": {str(k): int(v) for k, v in av_s4.empates_na_borda.items()},
        },
    }
    (destino / f"busca_{busca.versao}.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    tabela = frame.copy()
    for nome in sorted(colunas):
        tabela[nome] = [colunas[nome].get(s, 0.0) for s in tabela["speaker_code"]]
    tabela.to_csv(destino / f"busca_por_falante_{busca.versao}.csv", index=False)

    # ------------------------------------------------------------ relatório
    def mostra(rotulo: str, linha: dict) -> None:
        print(
            f"  {rotulo:<34}{linha['ne']:>7.2f}%{linha['se']:>8.2f}%{linha['lacuna']:>+8.2f} pp "
            f"[{linha['lacuna_ic'][0]:+6.2f}; {linha['lacuna_ic'][1]:+6.2f}]"
            f"{linha['razao']:>7.2f}x [{linha['razao_ic'][0]:.2f}; {linha['razao_ic'][1]:.2f}]"
            f"  {linha['nivel_lacuna']} / {linha['nivel_razao']}"
        )

    sec = resultado["secundarios"]
    print(f"\n=== Por região ({sistema.model_key}) — falha da busca ===")
    print(f"  {'desfecho':<34}{'NE':>8}{'SE':>8}{'lacuna':>11}{'IC 95%':>18}{'razão':>8}")
    mostra("P1  1 termo, 10 primeiros", resultado["primario"]["P1"])
    print(
        f"  {'P2  P1 com escolaridade':<34}{p2.standardized_ne_pct:>7.2f}%"
        f"{p2.standardized_se_pct:>8.2f}%{p2.standardized_pp:>+8.2f} pp "
        f"[{p2.ci_lo_pp:+6.2f}; {p2.ci_hi_pp:+6.2f}]{p2.ratio:>7.2f}x "
        f"[{p2.ratio_ci_lo:.2f}; {p2.ratio_ci_hi:.2f}]  "
        f"{nivel(p2.standardized_pp, p2.ci_lo_pp, 0.0)} / {nivel(p2.ratio, p2.ratio_ci_lo, 1.0)}"
        f"  (bruta nos {len(estratos)}: {p2.crude_pp:+.2f} pp)"
    )
    for k in falha_s1:
        mostra(
            f"S1  df = 1, {k}º" if k == 1 else f"S1  df = 1, {k} primeiros", sec["S1"][f"top{k}"]
        )
    for k in falha_s2:
        mostra(
            f"S2  2 termos, {k}º" if k == 1 else f"S2  2 termos, {k} primeiros",
            sec["S2"][f"top{k}"],
        )
    mostra("S3  documento = falante", sec["S3"])
    mostra("S4  analisador tolerante", sec["S4"])
    mostra("S7  P1, média por janela", sec["S7"])
    print(
        f"  S2  MRR: NE {mrr.ne:.4f}  SE {mrr.se:.4f}  diferença {mrr.lacuna:+.4f} "
        f"[{mrr.lacuna_ic[0]:+.4f}; {mrr.lacuna_ic[1]:+.4f}]"
    )
    print(
        f"  S5  janelas intrusas por mil palavras: NE {s5['NE']['por_mil_palavras']:.2f} "
        f"({s5['NE']['janelas_intrusas']})  SE {s5['SE']['por_mil_palavras']:.2f} "
        f"({s5['SE']['janelas_intrusas']})  [descritivo, sem IC]"
    )
    print(
        f"  S6  P1 − proxy: {s6['diferenca_pp']:+.2f} pp [{s6['diferenca_ic_pp'][0]:+.2f}; "
        f"{s6['diferenca_ic_pp'][1]:+.2f}] | razão das razões {s6['razao_das_razoes']:.2f} "
        f"[{s6['razao_das_razoes_ic'][0]:.2f}; {s6['razao_das_razoes_ic'][1]:.2f}]"
    )
    pisos = [n for n, v in no_piso.items() if v]
    print(
        f"  desfechos no piso (< {100 * busca.piso_de_falha_agregada:.0f}% agregado): "
        f"{pisos or 'nenhum'}"
    )
    print(
        f"\n# escritos em {destino}:\n  - busca_portao_{busca.versao}.json\n"
        f"  - busca_{busca.versao}.json\n  - busca_por_falante_{busca.versao}.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
