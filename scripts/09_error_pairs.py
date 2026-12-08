#!/usr/bin/env python
"""Quais são os erros, não quantos: pares referência → hipótese.

Uso:
    uv run scripts/09_error_pairs.py --config configs/analysis.yaml
    uv run scripts/09_error_pairs.py --config configs/analysis.yaml --top 40

A lacuna NE−SE vem de substituição e inserção; a pergunta aqui é o que essas
substituições e inserções de fato são — troca lexical de verdade (`formiga` →
`barata`) ou desencontro de forma falada (`para` → `pra`).

**O enquadramento importa.** Uma leitura possível é separar os "artefatos
triviais" e ver se a disparidade cai depois de normalizá-los. Mas se o
modelo escreve `pra` para a fala do NE e `para` para a do SE, isso é o modelo
REPRESENTANDO as duas variedades de forma diferente — é o fenômeno em estudo, não
ruído de medida. Normalizar para fora faz a lacuna cair por construção e convida
à leitura "era artefato". Por isso a saída aqui é uma DECOMPOSIÇÃO — quanto da
lacuna é representação de forma falada e quanto é substituição lexical — e não
uma correção. Os dois componentes são achados.

A base conceitual: Ochs (1979), Bucholtz
(2000) e Preston (1985) sobre transcrição como ato teórico, e Nigmatulina et al.
(VarDial 2020), que mostra que a grafia normalizada dá WER melhor mas inverte o
ranking sob FlexWER.

**A tabela de conversão é construída de baixo para cima**, a partir dos pares
observados, nunca de uma lista chutada — e com uma guarda: uma entrada entra por
frequência no conjunto AGREGADO, nunca por frequência numa região só. Uma entrada
que só aparece no NE removeria erro do NE por construção. A frequência por região
fica registrada ao lado, visível em vez de embutida.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize_pair  # noqa: E402
from nefair.metrics.wer import (  # noqa: E402
    EmptyReferenceError,
    count_edits,
    counts_from_pairs,
    extract_edit_pairs,
)
from nefair.schema import ExclusionLedger  # noqa: E402
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402

# Piso de frequência para uma entrada entrar na tabela de conversão. Baixo de
# propósito: a tabela é REVISÁVEL por humano, então é melhor propor demais e
# cortar na revisão do que esconder um par raro que o revisor reconheceria.
MIN_OCORRENCIAS = 3

DROP_SEM_TRANSCRICAO = "janela sem transcrição"
DROP_REFERENCIA_VAZIA = "referência vazia após normalização"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extração e classificação dos pares de erro por região."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--system",
        default=None,
        help="Sistema registrado em `nefair.sistemas` (default: large_v3).",
    )
    parser.add_argument("--transcriptions", type=Path, default=None)
    parser.add_argument("--model-key", default=None)
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/asr/metadados.parquet"),
        help="Cache de metadados, para anexar birth_state. Ausente: coluna fica vazia.",
    )
    parser.add_argument("--outputs", type=Path, default=None)
    parser.add_argument("--normalizer", default=None)
    parser.add_argument(
        "--top", type=int, default=25, help="Quantos pares mais frequentes listar (default: 25)."
    )
    return parser.parse_args(argv)


def _sem_acento(texto: str) -> str:
    """Versão sem diacrítico, SÓ para a heurística de classificação.

    Nunca usada no cálculo do WER: em PT-BR o acento é fonêmico (`avô`/`avó`), e
    removê-lo ali colapsaria palavras distintas. Aqui serve para reconhecer que
    `tá`/`ta` e `né`/`ne` são a mesma forma falada escrita de dois jeitos.
    """
    decomposto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in decomposto if unicodedata.category(c) != "Mn")


# Reduções de forma falada do PT-BR, como PARES NÃO ORDENADOS (a direção varia:
# o ASR às vezes escreve a forma reduzida onde o corpus traz a plena e às vezes o
# contrário). A lista é construída DE BAIXO PARA CIMA, dos pares efetivamente
# observados nas 1.602 janelas, e contém só o que é inequívoco: redução de
# `estar`, da preposição `para` e de `você`.
#
# Ficaram DE FORA, apesar de frequentes, porque são ambíguos e entrariam como
# achado disfarçado de artefato:
#   - `num`/`não` — `num` também é `em um`, então o par não é uma redução só;
#   - `porque`/`que` e `que`/`porque` — é troca de conjunção, não redução;
#   - `aonde`/`onde` — variação de norma, não de registro falado.
#
# Nada aqui é aplicado ao WER: a lista existe para rotular o inventário e passa
# por revisão humana antes de virar normalizador `v2`.
REDUCOES_FALADAS: frozenset[frozenset[str]] = frozenset(
    frozenset(par)
    for par in (
        ("para", "pra"),
        ("para", "pro"),
        ("para", "pras"),
        ("para", "pros"),
        ("está", "tá"),
        ("estão", "tão"),
        ("estar", "tar"),
        ("estava", "tava"),
        ("estavam", "tavam"),
        ("estou", "tô"),
        ("estamos", "tamos"),
        ("você", "cê"),
        ("vocês", "cês"),
    )
)


def classificar(referencia: str, hipotese: str) -> str:
    """Rótulo de um par de substituição — SÓ o que regra de string decide com segurança.

    Alternativa descartada: forçar todo par numa de quatro categorias
    linguísticas. Isso produz números errados nos dois sentidos: `está`→`tá` e
    `estou`→`tô` caíam em `fragmento` (o teste de comprimento disparava antes do
    de redução), e `vim`→`vir`, `tem`→`tenho` e `catorze`→`quatorze` caíam em
    `lexical`, inflando justamente o número que se lê como "erro de verdade".

    Separar variação verbal de troca lexical exige lemmatizador de PT-BR, que o
    projeto não tem. Em vez de fingir precisão, esta versão classifica só o que
    é decidível por forma e manda o resto para `nao_classificado`. O resíduo é
    reportado COMO resíduo — ele contém erro lexical genuíno e mais variação de
    forma, e a proporção entre os dois é pergunta de revisão humana, não de regex.

    Categorias:

    - `diacritico`: diferem só por acento (`a`/`à`). Em PT-BR o acento é fonêmico,
      então isto é mesmo uma diferença — mas é de grafia, não de palavra.
    - `plural_s`: diferem só pelo `s` final (`coisa`/`coisas`).
    - `reducao_falada`: par listado em `REDUCOES_FALADAS`.
    - `nao_classificado`: todo o resto. Vai ao inventário para revisão.
    """
    ref_sa, hip_sa = _sem_acento(referencia), _sem_acento(hipotese)
    if frozenset((referencia, hipotese)) in REDUCOES_FALADAS:
        return "reducao_falada"
    if ref_sa == hip_sa and referencia != hipotese:
        return "diacritico"
    if ref_sa != hip_sa and ref_sa.rstrip("s") == hip_sa.rstrip("s"):
        return "plural_s"
    return "nao_classificado"


CATEGORIAS = ("reducao_falada", "diacritico", "plural_s", "nao_classificado")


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
    version = args.normalizer or config.wer.normalizer_version

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    regiao_de = dict(zip(janelas["window_id"], janelas["region"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))

    cache = ler_transcricoes(args.transcriptions)

    estado_de: dict[str, str] = {}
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

    # ------------------------------------------------------------- extração
    trilha = ExclusionLedger(unit="janela")
    linhas: list[dict[str, object]] = []
    # Palavras de referência por janela RETIDA, inclusive as que não têm erro
    # nenhum. É o denominador das taxas por 100 palavras mais abaixo.
    n_ref_por_janela: dict[str, int] = {}
    for window_id in janelas["window_id"]:
        trilha.total_in += 1
        hipotese = cache.get(window_id)
        if hipotese is None:
            trilha.drop(DROP_SEM_TRANSCRICAO)
            continue
        referencia = referencias[window_id]
        try:
            pares = extract_edit_pairs(referencia, hipotese, version=version)
            contagens = count_edits(referencia, hipotese, version=version)
        except EmptyReferenceError:
            trilha.drop(DROP_REFERENCIA_VAZIA)
            continue
        # A invariante do módulo, verificada em TODA janela e não só no teste:
        # se os pares não reconstroem as contagens, a tabela abaixo descreveria
        # erros que o WER do capítulo não contou.
        reconstruido = counts_from_pairs(pares, contagens.n_reference_words)
        if (
            reconstruido.substitutions,
            reconstruido.insertions,
            reconstruido.deletions,
        ) != (contagens.substitutions, contagens.insertions, contagens.deletions):
            raise AssertionError(
                f"Pares não reconstroem as contagens em {window_id}: {reconstruido} != {contagens}"
            )
        ref_norm, _ = normalize_pair(referencia, hipotese, version)
        n_ref = len(ref_norm.split())
        n_ref_por_janela[window_id] = n_ref
        falante = falante_de[window_id]
        for par in pares:
            linhas.append(
                {
                    "window_id": window_id,
                    "speaker_code": falante,
                    "region": regiao_de[window_id],
                    "birth_state": estado_de.get(falante, ""),
                    "kind": par.kind,
                    "reference": par.reference,
                    "hypothesis": par.hypothesis,
                    "ref_index": par.ref_index,
                    "position_in_window": par.ref_index / n_ref if n_ref else float("nan"),
                    "n_reference_words": n_ref,
                    "category": (
                        classificar(par.reference, par.hypothesis)
                        if par.kind == "substitute"
                        else ""
                    ),
                }
            )
        trilha.kept += 1
    trilha.assert_balanced()
    print("\n".join(trilha.to_markdown()))

    pares_df = pd.DataFrame(linhas)
    print(f"\n- pares extraídos: {len(pares_df)} | normalizador: {version}")

    # -------------------------------------------------- frequências por região
    # O denominador vem de TODAS as janelas retidas, não só das que têm ao menos um
    # par. Derivá-lo de `pares_df` excluiria as janelas que o modelo transcreveu sem
    # nenhum erro — são 6, com 523 palavras — e inflaria toda taxa "por 100 palavras"
    # por um denominador pequeno demais. Janela sem erro é dado, não ausência de dado.
    palavras = {regiao: 0 for regiao in ("NE", "SE")}
    for window_id, n_ref in n_ref_por_janela.items():
        palavras[regiao_de[window_id]] += n_ref
    print(f"- palavras de referência: NE {palavras['NE']} | SE {palavras['SE']}")

    print("\n=== Pares por tipo e região (taxa por 100 palavras de referência) ===")
    print(f"{'tipo':<14}{'NE n':>8}{'NE/100':>9}{'SE n':>8}{'SE/100':>9}{'lacuna':>9}")
    por_tipo = []
    for kind in ("substitute", "insert", "delete"):
        linha: dict[str, object] = {"kind": kind}
        for regiao in ("NE", "SE"):
            n = int(((pares_df["kind"] == kind) & (pares_df["region"] == regiao)).sum())
            linha[f"{regiao}_n"] = n
            linha[f"{regiao}_per100"] = 100 * n / palavras[regiao]
        linha["gap_per100"] = linha["NE_per100"] - linha["SE_per100"]  # type: ignore[operator]
        por_tipo.append(linha)
        print(
            f"{kind:<14}{linha['NE_n']:>8}{linha['NE_per100']:>9.2f}"  # type: ignore[arg-type]
            f"{linha['SE_n']:>8}{linha['SE_per100']:>9.2f}"  # type: ignore[arg-type]
            f"{linha['gap_per100']:>+9.2f}"  # type: ignore[arg-type]
        )

    print("\n=== Substituições por categoria (taxa por 100 palavras) ===")
    print(f"{'categoria':<18}{'NE n':>8}{'NE/100':>9}{'SE n':>8}{'SE/100':>9}{'lacuna':>9}")
    subs = pares_df[pares_df["kind"] == "substitute"]
    por_categoria = []
    for categoria in CATEGORIAS:
        linha = {"category": categoria}
        for regiao in ("NE", "SE"):
            n = int(((subs["category"] == categoria) & (subs["region"] == regiao)).sum())
            linha[f"{regiao}_n"] = n
            linha[f"{regiao}_per100"] = 100 * n / palavras[regiao]
        linha["gap_per100"] = linha["NE_per100"] - linha["SE_per100"]  # type: ignore[operator]
        por_categoria.append(linha)
        print(
            f"{categoria:<18}{linha['NE_n']:>8}{linha['NE_per100']:>9.2f}"  # type: ignore[arg-type]
            f"{linha['SE_n']:>8}{linha['SE_per100']:>9.2f}"  # type: ignore[arg-type]
            f"{linha['gap_per100']:>+9.2f}"  # type: ignore[arg-type]
        )

    # ------------------------------------------------------- pares mais comuns
    for kind, rotulo in (("substitute", "substituições"), ("insert", "inserções")):
        print(f"\n=== {args.top} {rotulo} mais frequentes (contagem NE | SE) ===")
        sel = pares_df[pares_df["kind"] == kind]
        if kind == "substitute":
            chave = list(zip(sel["reference"], sel["hypothesis"], strict=True))
        else:
            chave = list(sel["hypothesis"])
        contador = Counter(chave)
        por_regiao = {
            regiao: Counter([k for k, r in zip(chave, sel["region"], strict=True) if r == regiao])
            for regiao in ("NE", "SE")
        }
        for item, total in contador.most_common(args.top):
            texto = f"{item[0]} → {item[1]}" if kind == "substitute" else f"+{item}"
            # Taxa, não contagem bruta: o SE tem 4,3× mais palavras, então contagem
            # crua sempre pareceria "pior no SE".
            taxa_ne = 100 * por_regiao["NE"][item] / palavras["NE"]
            taxa_se = 100 * por_regiao["SE"][item] / palavras["SE"]
            print(
                f"  {texto:<34} {total:>5}  "
                f"NE {por_regiao['NE'][item]:>4} ({taxa_ne:.3f}/100)  "
                f"SE {por_regiao['SE'][item]:>4} ({taxa_se:.3f}/100)  "
                f"lacuna {taxa_ne - taxa_se:+.3f}"
            )

    # --------------------------------------------- tabela de conversão proposta
    # Candidatas: só as categorias decididas por regra segura. O resíduo
    # `nao_classificado` NÃO entra — ele contém erro lexical genuíno, e pô-lo numa
    # tabela de normalização apagaria achado em vez de artefato. A frequência por
    # região entra no registro para inspeção, nunca no critério de entrada.
    candidatas = subs[subs["category"].isin(("reducao_falada", "diacritico", "plural_s"))]
    agregado = Counter(zip(candidatas["reference"], candidatas["hypothesis"], strict=True))
    por_regiao_cand = {
        regiao: Counter(
            zip(
                candidatas.loc[candidatas["region"] == regiao, "reference"],
                candidatas.loc[candidatas["region"] == regiao, "hypothesis"],
                strict=True,
            )
        )
        for regiao in ("NE", "SE")
    }
    categoria_de = dict(
        zip(
            zip(candidatas["reference"], candidatas["hypothesis"], strict=True),
            candidatas["category"],
            strict=True,
        )
    )
    entradas = []
    for (ref, hip), total in sorted(agregado.items(), key=lambda kv: (-kv[1], kv[0])):
        if total < MIN_OCORRENCIAS:
            continue
        entradas.append(
            {
                "from": hip,
                "to": ref,
                "category": categoria_de[(ref, hip)],
                "observed_total": total,
                "observed_ne": por_regiao_cand["NE"][(ref, hip)],
                "observed_se": por_regiao_cand["SE"][(ref, hip)],
                "reviewed": False,
            }
        )
    print(
        f"\n=== Tabela de conversão proposta: {len(entradas)} entradas "
        f"(piso de {MIN_OCORRENCIAS} ocorrências agregadas) ==="
        "\n  `reviewed: false` em todas — nenhuma entra no normalizador v2 antes de"
        "\n  revisão humana. A direção é hipótese → referência (o que o ASR escreveu"
        "\n  → a forma do corpus)."
    )

    # ------------------------------------------------------------- artefatos
    destino = args.outputs
    pares_df.to_parquet(destino / f"error_pairs_{version}.parquet", index=False)
    tabela_path = destino / f"spoken_forms_proposed_{version}.yaml"
    cabecalho = (
        "# Tabela de conversão de formas faladas — PROPOSTA, não aplicada.\n"
        "#\n"
        "# Gerada de baixo para cima por scripts/09_error_pairs.py a partir dos pares\n"
        "# observados nas 1.602 janelas. NADA aqui entra no normalizador antes de\n"
        "# `reviewed: true`.\n"
        "#\n"
        "# `observed_ne`/`observed_se` são para INSPEÇÃO, não critério: uma entrada\n"
        "# entra pela frequência agregada, senão a tabela removeria erro de uma região\n"
        "# por construção. Uma entrada muito assimétrica é informação sobre o modelo —\n"
        "# e provavelmente um resultado a reportar, não algo a normalizar.\n"
        f"#\n# normalizador de origem: {version}\n"
        f"# piso de ocorrências: {MIN_OCORRENCIAS}\n"
        f"# entradas propostas: {len(entradas)}\n\n"
    )
    import yaml  # noqa: PLC0415 - só aqui; o resto do script não depende de YAML

    tabela_path.write_text(
        cabecalho + yaml.safe_dump({"entries": entradas}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    resumo = {
        "normalizer_version": version,
        "n_pairs": len(pares_df),
        "reference_words": palavras,
        "by_kind": por_tipo,
        "by_category": por_categoria,
        "proposed_entries": len(entradas),
        "min_occurrences": MIN_OCORRENCIAS,
        "exclusion_ledger": trilha.to_markdown(),
    }
    (destino / f"error_pairs_{version}.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - error_pairs_{version}.parquet  ({len(pares_df)} linhas)"
        f"\n  - error_pairs_{version}.json"
        f"\n  - spoken_forms_proposed_{version}.yaml  (para revisão)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
