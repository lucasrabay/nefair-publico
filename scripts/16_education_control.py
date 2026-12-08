#!/usr/bin/env python
"""A lacuna regional sobrevive ao controle de escolaridade?

Uso:
    uv run scripts/16_education_control.py --config configs/analysis.yaml

Responde a objeção mais séria que a literatura levanta contra este trabalho.
`leal2025` publica, no MESMO corpus, escolaridade com p < 0,01 e região NÃO
significativa, e oferece a explicação de escolaridade para a diferença regional
que eles próprios observam. Entre os 47 falantes com `education` registrado, o
desequilíbrio de composição entre as regiões é sozinho suficiente para explicar
a lacuna de +1,52 pp inteira — logo a pergunta não é acadêmica.

`scripts/15_recover_schooling.py` recuperou a variável da narrativa com protocolo
validado (concordância binária 0,976, cobertura de 151 dos 165 falantes). Este
script faz o ajuste, em duas quantidades:

1. **A lacuna de WER** e sua decomposição em substituição, inserção e deleção.
2. **A lacuna restrita às CHAVES DE BUSCA**, que é o achado a jusante mais forte
   do trabalho (+2,52 pp contra +0,57 pp nas não-chaves). Se sobreviver, o dano
   à recuperabilidade se sustenta com a escolaridade controlada; se não, o que
   resta é o efeito total, com o mecanismo declarado como emaranhado.

A definição de chave vem de `analysis/retrieval_keys.py`, a MESMA que o
`scripts/11_retrieval_keys.py` usa — por isso ela foi promovida para a
biblioteca, para que os dois números não possam divergir em silêncio.

Ressalva que acompanha todo número daqui: a escolaridade é variável CONSTRUÍDA e
tem erro de medição, que atenua a correção na direção do nulo. Ou seja, ela
SUB-corrige, e a lacuna ajustada sai mais parecida com a bruta do que deveria —
direção que favorece a hipótese do estudo.

**Qual destas quantidades é desfecho primário.** A lacuna nas chaves de busca com
a escolaridade controlada (item 2) é desfecho primário do pré-registro
(`docs/preregistro_familias_asr.md`, §4, item 3), em pp e na razão
NE/SE. As demais lacunas padronizadas (WER, S, I, D, MER) não estão entre os
primários do pré-registro. A ressalva acima acompanha os dois casos.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.education import (  # noqa: E402
    ESTRATO_BAIXO,
    SEM_ESTRATO,
    build_final_education,
    standardize_gap,
    to_stratum,
)
from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.retrieval_keys import (  # noqa: E402
    QUANTIL_PRINCIPAL,
    conjunto_de_chaves,
    limiar_por_massa,
)
from nefair.analysis.wer_gap import RATE_FIELDS  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize  # noqa: E402
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402

NOMES = {"WER": "WER total", "S": "substituição", "I": "inserção", "D": "deleção", "MER": "MER"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controle de escolaridade da lacuna regional.")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument(
        "--system",
        default=None,
        help="Sistema registrado em `nefair.sistemas` (default: large_v3).",
    )
    p.add_argument("--transcriptions", type=Path, default=None)
    p.add_argument("--model-key", default=None)
    p.add_argument(
        "--speakers",
        type=Path,
        default=None,
        help="Saída do 08 do mesmo sistema. Default: `wer_por_falante_<versão>.csv` na pasta dele.",
    )
    p.add_argument("--confounders", type=Path, default=Path("outputs/asr/confundidores.parquet"))
    p.add_argument("--validation", type=Path, default=Path("outputs/schooling_validacao.csv"))
    p.add_argument("--application", type=Path, default=Path("outputs/schooling_aplicacao.csv"))
    p.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help="Saída do 09 do mesmo sistema. Default: `error_pairs_<versão>.parquet` na pasta dele.",
    )
    p.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    p.add_argument("--outputs", type=Path, default=None)
    return p.parse_args(argv)


def _mostra(rotulo: str, g) -> None:
    marca = "cruza zero" if g.crosses_zero else "NÃO cruza"
    print(
        f"  {rotulo:<16} bruta {g.crude_pp:+6.2f}  ->  padronizada {g.standardized_pp:+6.2f} pp"
        f"  IC [{g.ci_lo_pp:+6.2f}, {g.ci_hi_pp:+6.2f}]  {marca}"
        f"  | explicado {g.explained_pp:+.2f} pp"
        f"  | razão {g.ratio:.2f} [{g.ratio_ci_lo:.2f}; {g.ratio_ci_hi:.2f}]"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sistema = resolver(
        args.system,
        transcricoes=args.transcriptions,
        saidas=args.outputs,
        model_key=args.model_key,
    )
    args.transcriptions, args.outputs = sistema.transcricoes, sistema.saidas
    config = load_analysis_config(args.config)
    boot = config.wer_bootstrap
    versao = config.wer.normalizer_version
    if args.speakers is None:
        args.speakers = args.outputs / f"wer_por_falante_{versao}.csv"
    if args.pairs is None:
        args.pairs = args.outputs / f"error_pairs_{versao}.parquet"

    falantes = pd.read_csv(args.speakers)
    # `--speakers` (do 08) e `--pairs` (do 09) têm de vir do MESMO sistema. Nada
    # aqui notaria a mistura — os dois arquivos têm os mesmos falantes —, então ela
    # é verificada: as contagens S/I/D por falante dos dois têm de coincidir.
    pares_todos = pd.read_parquet(args.pairs)
    contagem = pares_todos.groupby(["speaker_code", "kind"]).size().to_dict()
    divergentes = [
        f"{linha.speaker_code}: falantes S/I/D=({linha.substitutions},{linha.insertions},"
        f"{linha.deletions}), pares=({contagem.get((linha.speaker_code, 'substitute'), 0)},"
        f"{contagem.get((linha.speaker_code, 'insert'), 0)},"
        f"{contagem.get((linha.speaker_code, 'delete'), 0)})"
        for linha in falantes.itertuples(index=False)
        if (linha.substitutions, linha.insertions, linha.deletions)
        != (
            contagem.get((linha.speaker_code, "substitute"), 0),
            contagem.get((linha.speaker_code, "insert"), 0),
            contagem.get((linha.speaker_code, "delete"), 0),
        )
    ]
    if divergentes:
        raise ValueError(
            f"{args.speakers} e {args.pairs} não são do mesmo sistema "
            f"({len(divergentes)} falantes divergem), ex.: {divergentes[:2]}"
        )
    conf = pd.read_parquet(args.confounders, columns=["speaker_code", "education"])
    registrado = dict(zip(conf["speaker_code"], conf["education"], strict=True))
    recuperado: dict[str, str] = {}
    for caminho in (args.validation, args.application):
        if caminho.is_file():
            tabela = pd.read_csv(caminho)
            recuperado.update(
                dict(zip(tabela["speaker_code"], tabela["education_recuperado"], strict=True))
            )

    final = build_final_education(registrado, recuperado)
    falantes["education_final"] = [
        final.get(s, (SEM_ESTRATO, "ausente"))[0] for s in falantes["speaker_code"]
    ]
    falantes["education_origem"] = [
        final.get(s, (SEM_ESTRATO, "ausente"))[1] for s in falantes["speaker_code"]
    ]
    falantes["stratum"] = [to_stratum(n) for n in falantes["education_final"]]

    com_estrato = falantes[falantes["stratum"] != SEM_ESTRATO].copy()
    print(
        f"- cobertura: {len(com_estrato)} de {len(falantes)} falantes "
        f"({100 * len(com_estrato) / len(falantes):.0f}%) | "
        f"NE {(com_estrato.region == 'NE').sum()}/{(falantes.region == 'NE').sum()}  "
        f"SE {(com_estrato.region == 'SE').sum()}/{(falantes.region == 'SE').sum()}"
    )
    origem = Counter(com_estrato["education_origem"])
    print(f"- proveniência: {dict(origem)}")
    print("\n=== composição por região (fração em escolaridade baixa) ===")
    for r in ("NE", "SE"):
        g = com_estrato[com_estrato.region == r]
        baixa = (g.stratum == ESTRATO_BAIXO).sum()
        print(f"  {r}: {baixa / len(g):.3f}  ({baixa} de {len(g)})")
    dp = (com_estrato[com_estrato.region == "NE"].stratum == ESTRATO_BAIXO).mean() - (
        com_estrato[com_estrato.region == "SE"].stratum == ESTRATO_BAIXO
    ).mean()
    print(f"  desequilíbrio Δp = {dp:+.3f}")

    reamostras = make_speaker_resamples(
        com_estrato[["speaker_code", "region"]].drop_duplicates(),
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    print(
        f"\n- bootstrap: {reamostras.n_resamples} reamostras | semente {reamostras.seed} "
        f"| estratificado por {reamostras.stratify_by} | {reamostras.observed_stratum_sizes}"
    )

    # ------------------------------------------------- 1. a lacuna de WER
    print("\n=== 1. Lacuna de WER, antes e depois de igualar a escolaridade ===")
    resultados: dict[str, dict] = {}
    for campo in RATE_FIELDS:
        g = standardize_gap(com_estrato, reamostras, field=campo, ci_level=boot.ci_level)
        resultados[campo] = g.as_row()
        _mostra(NOMES[campo], g)
    principal = resultados["WER"]
    print("\n  células (taxa por região em cada estrato):")
    for estrato, linha in sorted(principal["cells"].items()):
        n = principal["n_speakers"][estrato]
        print(
            f"    {estrato:<6} NE {linha['NE']:5.2f}% (n={n['NE']:>2})  "
            f"SE {linha['SE']:5.2f}% (n={n['SE']:>3})  lacuna {linha['NE'] - linha['SE']:+.2f} pp"
        )
    print(f"  pesos: { {k: round(v, 3) for k, v in principal['weights'].items()} }")

    # ------------------------------------- 2. a lacuna nas chaves de busca
    print("\n=== 2. Lacuna nas CHAVES DE BUSCA, com o mesmo controle ===")
    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])]
    # O VOCABULÁRIO (quais palavras são chave) é do acervo: todas as janelas, como no
    # script 11. O DENOMINADOR (quantas chaves cada falante tinha para errar) só
    # conta janelas que o sistema transcreveu — os numeradores vêm dos pares, que
    # só existem para elas. Contar no denominador uma janela sem transcrição
    # puxaria a taxa para baixo em silêncio. Com cobertura total (o large_v3) as
    # duas contagens coincidem.
    transcritas = set(ler_transcricoes(args.transcriptions))
    frequencias: Counter[str] = Counter()
    por_falante_tokens: dict[str, Counter[str]] = {}
    for window_id, codigo, texto in zip(
        janelas["window_id"], janelas["speaker_code"], janelas["reference_text"], strict=True
    ):
        tokens = normalize(str(texto), config.wer.normalizer_version).split()
        frequencias.update(tokens)
        if window_id in transcritas:
            por_falante_tokens.setdefault(str(codigo), Counter()).update(tokens)
    nao_transcritas = int((~janelas["window_id"].isin(transcritas)).sum())
    print(f"- janelas sem transcrição (fora do denominador das chaves): {nao_transcritas}")
    corte = limiar_por_massa(frequencias, QUANTIL_PRINCIPAL)
    chaves, trilha = conjunto_de_chaves(frequencias, corte, com_guarda=True)
    print(
        f"- limiar f ≤ {corte} (quantil de massa {QUANTIL_PRINCIPAL}) | {len(chaves)} tipos-chave"
    )
    print("\n".join("  " + linha for linha in trilha.to_markdown()))

    pares = pares_todos
    # Inserção fica FORA por definição do estimando: ela não tem palavra de
    # referência e não pode estropiar uma chave que já existia.
    erros = pares[pares["kind"].isin(["substitute", "delete"])]
    erros = erros[erros["reference"].isin(chaves)]
    sub = erros[erros["kind"] == "substitute"].groupby("speaker_code").size()
    dele = erros[erros["kind"] == "delete"].groupby("speaker_code").size()
    denom = {s: sum(n for t, n in c.items() if t in chaves) for s, c in por_falante_tokens.items()}

    chaves_frame = com_estrato[["speaker_code", "region", "stratum"]].copy()
    chaves_frame["substitutions"] = [int(sub.get(s, 0)) for s in chaves_frame["speaker_code"]]
    chaves_frame["deletions"] = [int(dele.get(s, 0)) for s in chaves_frame["speaker_code"]]
    chaves_frame["insertions"] = 0
    chaves_frame["n_reference_words"] = [int(denom.get(s, 0)) for s in chaves_frame["speaker_code"]]
    sem_chave = chaves_frame[chaves_frame["n_reference_words"] == 0]
    if len(sem_chave):
        print(f"  AVISO: {len(sem_chave)} falante(s) sem nenhuma chave; fora da estimativa.")
        chaves_frame = chaves_frame[chaves_frame["n_reference_words"] > 0]

    reamostras_chave = make_speaker_resamples(
        chaves_frame[["speaker_code", "region"]].drop_duplicates(),
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    chave_gap = standardize_gap(chaves_frame, reamostras_chave, field="WER", ci_level=boot.ci_level)
    resultados["CHAVES"] = chave_gap.as_row()
    _mostra("chaves (S+D)", chave_gap)
    # A bruta aqui NAO e a de `scripts/11_retrieval_keys.py` (+2,52 pp) e isso nao
    # e divergencia: o 11 estima sobre os 165 falantes e este script sobre os 151
    # que tem estrato de escolaridade. Os 14 de fora (1 NE, 13 SE) deslocam o
    # nivel. A comparacao que importa e bruta-contra-padronizada DENTRO do mesmo
    # recorte, que e o que a linha acima mostra.
    print(
        "    (a bruta difere da do script 11 porque ali o recorte e de 165 falantes;"
        f" aqui sao os {len(chaves_frame)} com estrato)"
    )
    print("\n  células:")
    for estrato, linha in sorted(chave_gap.cells.items()):
        n = chave_gap.n_speakers[estrato]
        print(
            f"    {estrato:<6} NE {linha['NE']:5.2f}% (n={n['NE']:>2})  "
            f"SE {linha['SE']:5.2f}% (n={n['SE']:>3})  lacuna {linha['NE'] - linha['SE']:+.2f} pp"
        )

    # ------------------------------------------------------------ artefatos
    destino = args.outputs
    com_estrato.to_csv(destino / "education_control_por_falante.csv", index=False)
    (destino / "education_control.json").write_text(
        json.dumps(
            {
                "normalizer_version": config.wer.normalizer_version,
                "coverage": {
                    "n_with_stratum": len(com_estrato),
                    "n_total": len(falantes),
                    "by_provenance": dict(origem),
                },
                "composition_imbalance_dp": float(dp),
                "bootstrap": {
                    "n_resamples": reamostras.n_resamples,
                    "seed": reamostras.seed,
                    "stratify_by": reamostras.stratify_by,
                    "ci_level": boot.ci_level,
                },
                "key_definition": {"mass_quantile": QUANTIL_PRINCIPAL, "freq_cutoff": corte},
                "gaps": resultados,
                "caveat": (
                    "A escolaridade é variável CONSTRUÍDA (protocolo em corpus/schooling.py) e "
                    "tem erro de medição, que atenua a correção na direção do nulo: ela "
                    "sub-corrige, e a lacuna ajustada sai mais parecida com a bruta do que "
                    "deveria. A lacuna nas chaves de busca com a escolaridade controlada "
                    "(`gaps.CHAVES`) é desfecho primário do pré-registro "
                    "(docs/preregistro_familias_asr.md, §4, item 3); as demais lacunas "
                    "deste arquivo não estão entre os primários."
                ),
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - education_control.json"
        f"\n  - education_control_por_falante.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
