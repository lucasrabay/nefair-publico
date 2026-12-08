#!/usr/bin/env python
"""Divergência de CONTEÚDO entre referência e hipótese do ASR.

Uso:
    uv run scripts/12_content_divergence.py --config configs/analysis.yaml
    uv run scripts/12_content_divergence.py --config configs/analysis.yaml --top 15

Por que este script existe: o WER atribui peso idêntico a toda palavra,
independentemente de sua função na tarefa, e por isso variações pequenas de WER
podem corresponder a perdas grandes de desempenho a jusante, e o inverso também
ocorre. O WER de
`08_wer_regional.py` é a caracterização da camada de transcrição; o que ele NÃO
responde é se o conteúdo utilizável chegou. Quatro medidas, nesta ordem:

**1. F1 de palavra de conteúdo.** Conjuntos, não sequências: o F1 é insensível à
ORDEM e à REPETIÇÃO, então ele pergunta "o conteúdo chegou?" em vez de "a
sequência bate?". A diferença não é cosmética. O WER cobra uma substituição por
`para`→`pra`, e `09_error_pairs.py` mostrou que reduções faladas desse tipo estão
entre os pares mais frequentes; `para` e `pra` são os dois palavra de função e
saem das duas listas, então a convenção ortográfica do modelo não entra nesta
medida. O que sobra é lexical.

**2. Perda de numeral e de data.** Data e idade são o esqueleto de uma história
de vida: perder "mil novecentos e oitenta e cinco" é perder a resposta de um item
inteiro, e o WER cobra isso igual a perder um artigo. ARMADILHA, resolvida aqui
de forma explícita: o normalizador `v1` roda `expand_numbers` ANTES do WER e
converte DÍGITO para EXTENSO, então no texto normalizado não existe dígito algum
— um `\\d+` não acharia nada. A detecção é pelo VOCABULÁRIO que a normalização
produz, importado de `metrics/normalize.py` para que não possa derivar dele.

**3. Divergência por quintil de posição na janela.** O erro se concentra no
último quinto, e a lacuna NE−SE dobra lá. Aqui isso é
confirmado, ganha IC, e é CONFRONTADO com a hipótese de artefato: se a
concentração for efeito do comprimento do bloco, ela é propriedade do nosso
janelamento e não do modelo. Três testes decidem (ver `_VEREDITO` no fim do
relatório), e eles não dão a mesma resposta para as duas perguntas que a palavra
"concentração" esconde — a magnitude do último quinto e a LACUNA regional dentro
dele.

**4. Divergência no nível da janela.** `1 − F1` por janela, que ordena as 1.602
janelas da mais intacta à mais corrompida, com a distribuição por região em
quartis (e não só a média, pela mesma razão que `08_wer_regional.py` reporta
quartis por falante: uma lacuna concentrada na cauda e um deslocamento geral
pedem leituras diferentes).

Nada aqui chama modelo: é tudo recomputado dos artefatos já em disco.

IC: mesma máquina do resto do trabalho — `make_speaker_resamples`, unidade de
reamostragem o FALANTE, estratificada por região, com os parâmetros de
`wer_bootstrap` (5.000 reamostras, semente 20261026, percentílico, pooled). Ler o
cabeçalho de `analysis/wer_gap.py` para por que a unidade é o falante e não a
janela. Reusar os MESMOS parâmetros é o que torna estes ICs comparáveis com o da
lacuna de WER do capítulo de resultados.

Autovalidação: as contagens S/I/D saem dos pares de edição e são conferidas
contra `outputs/error_pairs_v1.parquet` (gravado pelo script 09) antes de qualquer
conta; e a lacuna de WER é reestimada aqui, de onde se vê se os +1,52 pp
[+0,10; +2,96] do capítulo são reproduzidos por este caminho de código.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import (  # noqa: E402
    SpeakerResamples,
    SpeakerRowIndex,
    make_speaker_resamples,
)
from nefair.analysis.wer_gap import gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import (  # noqa: E402
    _HUNDREDS,
    _SCALES,
    _TENS,
    _UNITS,
    normalize_pair,
)
from nefair.metrics.wer import (  # noqa: E402
    EmptyReferenceError,
    counts_from_pairs,
    extract_edit_pairs,
)
from nefair.schema import ExclusionLedger, WerRecord  # noqa: E402

# --------------------------------------------------------------------------- #
# Palavra de conteúdo — a definição, declarada e com os dois lados do custo
# --------------------------------------------------------------------------- #
# O projeto não tem (e não ganha, para não acrescentar dependência) etiquetador
# morfossintático de PT-BR. Sem POS tagger, a única definição defensável de
# "palavra de conteúdo" é por COMPLEMENTO de uma lista fechada: conteúdo é o que
# não está na lista de classe fechada abaixo. É uma definição pobre comparada a
# um tagger, mas é AUDITÁVEL — o leitor pode discordar de uma entrada específica.
#
# O que NÃO entra na lista, de propósito, e por quê:
#
# - `não` e `nunca`. São polaridade: perder o `não` inverte a resposta de um item
#   de compreensão. É exatamente o tipo de palavra que esta medida existe para
#   proteger, e seria absurdo tratá-la como função.
# - marcadores discursivos (`né`, `tá`, `assim`, `aí`). `metrics/normalize.py`
#   já declarou, na lista de hesitações, que não os remove porque são palavras
#   reais; apagá-los aqui contradiria aquela decisão sem medida nova que a
#   justifique.
# - advérbios e quantificadores em geral (`muito`, `pouco`, `sempre`). Carregam
#   conteúdo proposicional em narrativa de vida ("sempre morei aqui").
#
# Os grupos são strings separadas, e não uma só com comentário no meio: `#`
# dentro de uma string literal é texto, então um comentário ali viraria palavra
# de função (`preposições`, `contrações`) e silenciosamente removeria conteúdo.
_ARTIGOS = "o a os as um uma uns umas"
# As contrações entram como token próprio porque o normalizador v1 não as
# desfaz: `do` é um token, nunca `de` + `o`.
_PREPOSICOES = """
    de do da dos das dum duma duns dumas em no na nos nas num numa nuns numas
    a ao aos à às por pelo pela pelos pelas para pra pro pras pros
    com sem sob sobre entre até após desde contra perante durante mediante
"""
_CONJUNCOES = """
    e nem mas porém todavia contudo entretanto ou ora porque pois que se
    como quando enquanto embora conquanto caso portanto senão
"""
_PRONOMES = """
    eu tu você cê ele ela nós vocês cês eles elas
    me te lhe vos lhes mim ti si comigo contigo consigo conosco
    meu minha meus minhas teu tua teus tuas seu sua seus suas
    nosso nossa nossos nossas dele dela deles delas
    este esta estes estas isto esse essa esses essas isso
    aquele aquela aqueles aquelas aquilo
    qual quais quem cujo cuja cujos cujas onde
"""
PALAVRAS_DE_FUNCAO: frozenset[str] = frozenset(
    (_ARTIGOS + _PREPOSICOES + _CONJUNCOES + _PRONOMES).split()
)
# Cópula e auxiliares de `ser`, `estar`, `ter`, `haver` e `ir`, com as reduções
# faladas que `09_error_pairs.py` encontrou (`tá`, `tô`, `tava`, `tão`).
#
# Esta lista é a ESCOLHA ABERTA desta medida, e por isso ela gera DUAS variantes
# reportadas lado a lado em vez de um default escondido:
#
#   `nucleo` — auxiliares são palavra de função. É a variante principal, e o
#       motivo é o achado do 09: os pares triviais mais frequentes são
#       `está`→`tá` e `estou`→`tô`. Uma medida que se propõe a responder "o
#       conteúdo chegou?" não pode ser movida pela convenção ortográfica que o
#       modelo usa para a cópula.
#   `amplo` — auxiliares contam como conteúdo. Existe porque distinguir auxiliar
#       de verbo principal exige parser (`tenho um carro` tem `ter` pleno), então
#       a variante `nucleo` com certeza descarta verbo pleno junto. A diferença
#       entre as duas é a sensibilidade da conclusão à escolha.
#
# `estado` ficou DE FORA de propósito: é particípio de `estar` e substantivo
# (`estado` civil, o Estado), e o segundo é conteúdo.
AUXILIARES: frozenset[str] = frozenset(
    """ser sou és é somos são era eras éramos eram fui foi foste fomos foram
    serei será seremos serão seria seriam seja sejam fosse fossem for forem
    sendo sido
    estar estou está estamos estão estava estavam estive esteve estivemos
    estiveram estarei estará estaremos estarão estaria estariam esteja estejam
    estivesse estivessem estiver estiverem estando
    tô tá tamos tão tava tavam tar
    ter tenho tem temos têm tinha tinham tive teve tivemos tiveram terei terá
    teremos terão teria teriam tenha tenham tivesse tivessem tiver tiverem
    tendo tido
    haver hei há havemos hão havia haviam houve houveram houvesse haja hajam
    havendo havido
    ir vou vai vamos vão ia iam irei irá iremos irão iria iriam vá indo ido""".split()
)
VARIANTES_DE_CONTEUDO: dict[str, frozenset[str]] = {
    "nucleo": PALAVRAS_DE_FUNCAO | AUXILIARES,
    "amplo": PALAVRAS_DE_FUNCAO,
}
VARIANTE_PRINCIPAL = "nucleo"

# --------------------------------------------------------------------------- #
# Numeral — o vocabulário vem da normalização, não de um palpite
# --------------------------------------------------------------------------- #
# A ARMADILHA: `expand_numbers` (regra 4 do normalizador v1) roda ANTES do WER e
# converte dígito para extenso — `1985` vira `mil novecentos e oitenta e cinco`.
# No texto que o WER compara não existe dígito nenhum (conferido: 10 das 1.602
# referências e 432 das hipóteses têm dígito no texto CRU; nenhuma depois da
# normalização). Procurar numeral com `\d+` acharia zero.
#
# Por isso o vocabulário é IMPORTADO das tuplas privadas de `metrics/normalize.py`
# em vez de recopiado aqui: uma cópia poderia derivar da normalização de verdade,
# e aí esta medida descreveria um vocabulário que não é o que o pipeline produz.
# `normalize.py` NÃO é alterado — este script só lê.
#
# `cem` precisa de menção explícita: é literal dentro de `_below_thousand`
# (100 exato é "cem", 101–199 são "cento e ..."), e não está em nenhuma tupla.
NUMERAL_ESTRITO: frozenset[str] = frozenset(
    (set(_UNITS) - {"um"})
    | (set(_TENS) - {""})
    | (set(_HUNDREDS) - {""})
    | {singular for _, singular, _ in _SCALES}
    | {plural for _, _, plural in _SCALES}
    | {"cem"}
)
# `um` sai do conjunto estrito porque é ambíguo e a ambiguidade é massiva: das
# 4.282 ocorrências de vocabulário numérico na referência, 2.567 (60%) são `um`, e
# em fala espontânea o artigo indefinido domina o cardinal. `e` e `vírgula` são
# conectores internos de numeral (`mil e quinhentos`, `três vírgula um`), nunca
# numeral sozinhos. Os três entram numa expressão quando acompanham token
# estrito, e nunca a constituem.
NUMERAL_CLITICO: frozenset[str] = frozenset({"um", "e", "vírgula"})
NUMERAL_VOCABULARIO: frozenset[str] = NUMERAL_ESTRITO | NUMERAL_CLITICO
CONECTORES_DE_NUMERAL: frozenset[str] = frozenset({"e", "vírgula"})

MESES: frozenset[str] = frozenset(
    """janeiro fevereiro março abril maio junho julho agosto setembro outubro
    novembro dezembro""".split()
)
# Palavras que, na vizinhança de um numeral, o tornam temporal. A alternativa
# seria reparsear a expressão para inteiro e testar faixa de ano (1900–2030);
# ficou de fora porque exigiria reimplementar `_int_to_words` ao contrário, e um
# parser invertido com bug silencioso produziria "datas" que não são datas.
# Esta regra erra para o lado de INCLUIR (idade conta como data) — declarado,
# porque idade cumpre a mesma função no esqueleto de uma história de vida.
PALAVRAS_TEMPORAIS: frozenset[str] = frozenset(
    """ano anos década décadas mês meses semana semanas dia dias hora horas
    idade nasci nasceu nascida nascido""".split()
)
JANELA_DE_VIZINHANCA = 2

# Quintis de posição. A fronteira é `floor(i * 5 / n_ref)`, com o último índice
# preso no quintil 5 para que `i == n_ref - 1` não caia num sexto balde.
N_QUINTIS = 5
# Faixas de nº de segmentos. Não há chave no YAML para isto (e este script não
# altera `analysis.yaml`), então a decisão fica aqui, visível e ecoada na saída, no mesmo
# formato que `AGE_BANDS` em `08_wer_regional.py`. As fronteiras são ditadas pelo
# dado: a mediana de `n_segments` é 8 nas duas regiões, então um corte por
# quantil degeneraria; estes três baldes têm 1.036, 323 e 243 janelas.
FAIXAS_DE_SEGMENTOS: tuple[tuple[int, int], ...] = ((8, 9), (9, 11), (11, 16))
# Rótulos na ORDEM das faixas, e não em ordem alfabética do rótulo: `sorted()`
# sobre as strings colocaria "11-15" antes de "8", e uma tabela de estratos de
# comprimento fora de ordem crescente é uma tabela que se lê errado.
ROTULOS_DE_SEGMENTOS: tuple[str, ...] = tuple(
    str(baixo) if alto - baixo == 1 else f"{baixo}-{alto - 1}"
    for baixo, alto in FAIXAS_DE_SEGMENTOS
)
# Limiares da CCDF da divergência de janela. O de 0,10 é onde a razão NE/SE é
# máxima; os demais mostram a forma da cauda em vez de um ponto só.
LIMIARES_DE_DIVERGENCIA: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30)

DROP_FORA_DE_REGIAO = "janela fora de NE/SE"
DROP_SEM_TRANSCRICAO = "janela sem transcrição"
DROP_REFERENCIA_VAZIA = "referência vazia após normalização"
DROP_SEM_CONTEUDO = "referência sem palavra de conteúdo após a lista de função"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Divergência de conteúdo (F1 de conteúdo, perda de numeral e "
            "de data, posição na janela) por região, com IC de bootstrap de falante."
        )
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
        help="JSONL com {window_id, text} por janela.",
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--error-pairs",
        type=Path,
        default=Path("outputs/error_pairs_v1.parquet"),
        help="Pares do script 09, para conferência das contagens. Ausente: conferência omitida.",
    )
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--normalizer",
        default=None,
        help="Versão do normalizador. Default: `wer.normalizer_version` do YAML.",
    )
    parser.add_argument("--model-key", default="large_v3")
    parser.add_argument(
        "--duration-bins",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Fronteiras das faixas de duração da estratificação. Default: a chave "
            "`sensitivity.window_duration.bins` do YAML — a decisão vive lá, não aqui."
        ),
    )
    parser.add_argument(
        "--top", type=int, default=10, help="Quantas janelas extremas listar (default: 10)."
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Medidas por janela
# --------------------------------------------------------------------------- #
def expressoes_numericas(tokens: Sequence[str]) -> list[tuple[int, tuple[str, ...]]]:
    """Expressões numéricas de uma sequência de tokens já normalizada.

    Uma expressão é um RUN MAXIMAL de vocabulário numérico, aparado de conectores
    nas pontas, que contenha pelo menos um token estrito. O agrupamento é o que
    permite perguntar se a DATA chegou inteira: `mil novecentos e oitenta e cinco`
    é uma unidade de informação, e o ASR escrever `mil novecentos e setenta e
    cinco` perde a unidade mesmo acertando 4 dos 5 tokens.

    Devolve `(posição_inicial, tokens)` porque a posição é o que permite olhar a
    vizinhança e decidir se a expressão é temporal.

    Limitação declarada: dois numerais separados só por `e` colapsam numa
    expressão (`três e quatro`). É raro em fala espontânea e vale igualmente para
    os dois lados da comparação.
    """
    saida: list[tuple[int, tuple[str, ...]]] = []
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] not in NUMERAL_VOCABULARIO:
            i += 1
            continue
        fim = i
        while fim < n and tokens[fim] in NUMERAL_VOCABULARIO:
            fim += 1
        # `fim > i` sempre (o token em `i` está no vocabulário), então o cursor
        # avança em toda iteração e o laço termina.
        esquerda, direita = i, fim
        while esquerda < direita and tokens[esquerda] in CONECTORES_DE_NUMERAL:
            esquerda += 1
        while direita > esquerda and tokens[direita - 1] in CONECTORES_DE_NUMERAL:
            direita -= 1
        if any(tokens[k] in NUMERAL_ESTRITO for k in range(esquerda, direita)):
            saida.append((esquerda, tuple(tokens[esquerda:direita])))
        i = fim
    return saida


def e_temporal(tokens: Sequence[str], posicao: int, expressao: tuple[str, ...]) -> bool:
    """Expressão numérica que funciona como data ou idade.

    Dois gatilhos: a escala `mil`, que em fala brasileira é quase sempre leitura
    de ano (`mil novecentos e ...`), ou uma palavra temporal na vizinhança de até
    `JANELA_DE_VIZINHANCA` tokens de cada lado (`vinte e três anos`).
    """
    if "mil" in expressao:
        return True
    inicio = max(0, posicao - JANELA_DE_VIZINHANCA)
    fim = posicao + len(expressao) + JANELA_DE_VIZINHANCA
    vizinhos = set(tokens[inicio:posicao]) | set(tokens[posicao + len(expressao) : fim])
    return bool(vizinhos & PALAVRAS_TEMPORAIS)


def _preservados(referencia: Sequence[object], hipotese: Sequence[object]) -> int:
    """Quantos itens da referência a hipótese cobre, respeitando MULTIPLICIDADE.

    Interseção de multiconjuntos, não de conjuntos: se a referência diz `dois`
    duas vezes e a hipótese uma, uma ocorrência foi perdida. É o oposto da escolha
    do F1 de conteúdo (lá a repetição é ignorada de propósito) e a razão é que
    aqui cada numeral é um fato distinto, não um tema.
    """
    disponivel: dict[object, int] = {}
    for item in hipotese:
        disponivel[item] = disponivel.get(item, 0) + 1
    total = 0
    for item in referencia:
        if disponivel.get(item, 0) > 0:
            disponivel[item] -= 1
            total += 1
    return total


def medir_janela(referencia: str, hipotese: str, *, version: str) -> dict[str, object]:
    """Todas as medidas de uma janela, numa única passada de alinhamento.

    Uma passada porque `extract_edit_pairs` chama o `jiwer`, que é o custo
    dominante do script; recalcular por medida multiplicaria o tempo sem
    acrescentar nada.
    """
    pares = extract_edit_pairs(referencia, hipotese, version=version)
    ref_norm, hip_norm = normalize_pair(referencia, hipotese, version)
    ref_tokens, hip_tokens = ref_norm.split(), hip_norm.split()
    n_ref = len(ref_tokens)
    contagens = counts_from_pairs(pares, n_ref)
    saida: dict[str, object] = {
        "n_ref_words": n_ref,
        "n_hyp_words": len(hip_tokens),
        "substitutions": contagens.substitutions,
        "insertions": contagens.insertions,
        "deletions": contagens.deletions,
    }

    # ----------------------------------------------------- F1 de conteúdo
    for nome, lista in VARIANTES_DE_CONTEUDO.items():
        conteudo_ref = {t for t in ref_tokens if t not in lista}
        conteudo_hip = {t for t in hip_tokens if t not in lista}
        saida[f"tp_{nome}"] = len(conteudo_ref & conteudo_hip)
        saida[f"fp_{nome}"] = len(conteudo_hip - conteudo_ref)
        saida[f"fn_{nome}"] = len(conteudo_ref - conteudo_hip)

    # --------------------------------------------------- numerais e datas
    expr_ref = expressoes_numericas(ref_tokens)
    expr_hip = expressoes_numericas(hip_tokens)
    tokens_num_ref = [t for _, e in expr_ref for t in e if t in NUMERAL_ESTRITO]
    tokens_num_hip = [t for _, e in expr_hip for t in e if t in NUMERAL_ESTRITO]
    saida["num_token_ref"] = len(tokens_num_ref)
    saida["num_token_ok"] = _preservados(tokens_num_ref, tokens_num_hip)
    saida["num_token_hyp"] = len(tokens_num_hip)
    saida["num_expr_ref"] = len(expr_ref)
    saida["num_expr_ok"] = _preservados([e for _, e in expr_ref], [e for _, e in expr_hip])
    saida["num_expr_hyp"] = len(expr_hip)
    datas_ref = [e for p, e in expr_ref if e_temporal(ref_tokens, p, e)]
    datas_hip = [e for p, e in expr_hip if e_temporal(hip_tokens, p, e)]
    saida["data_ref"] = len(datas_ref)
    saida["data_ok"] = _preservados(datas_ref, datas_hip)
    saida["data_hyp"] = len(datas_hip)
    meses_ref = [t for t in ref_tokens if t in MESES]
    saida["mes_ref"] = len(meses_ref)
    saida["mes_ok"] = _preservados(meses_ref, [t for t in hip_tokens if t in MESES])

    # ------------------------------------------------- quintis de posição
    # Denominador EXATO por quintil (contagem de índices de referência que caem
    # nele), e não `n_ref / 5`: com n_ref = 37 os baldes têm 8,7,7,7,8 palavras, e
    # usar a média inventaria até 1,5 pp de taxa num balde.
    quintil_do_indice = np.minimum((np.arange(n_ref) * N_QUINTIS) // n_ref, N_QUINTIS - 1)
    denominador = np.bincount(quintil_do_indice, minlength=N_QUINTIS)
    subs = np.zeros(N_QUINTIS, dtype=np.int64)
    ins = np.zeros(N_QUINTIS, dtype=np.int64)
    dels = np.zeros(N_QUINTIS, dtype=np.int64)
    # Erros da ÚLTIMA palavra, contados à parte. É o teste do artefato de borda:
    # se a concentração no quintil 5 for o corte do bloco de áudio, ela mora na
    # última palavra e desaparece quando se tira uma palavra por janela.
    ultima_subs = ultima_err = 0
    for par in pares:
        # Inserção no fim da janela tem `ref_index == n_ref` (não há palavra de
        # referência ali); presa no último índice para não cair fora do vetor.
        indice = min(par.ref_index, n_ref - 1)
        quintil = int(quintil_do_indice[indice])
        if par.kind == "substitute":
            subs[quintil] += 1
        elif par.kind == "insert":
            ins[quintil] += 1
        else:
            dels[quintil] += 1
        if indice == n_ref - 1:
            ultima_err += 1
            if par.kind == "substitute":
                ultima_subs += 1
    for q in range(N_QUINTIS):
        saida[f"den_q{q + 1}"] = int(denominador[q])
        saida[f"sub_q{q + 1}"] = int(subs[q])
        saida[f"ins_q{q + 1}"] = int(ins[q])
        saida[f"del_q{q + 1}"] = int(dels[q])
        saida[f"err_q{q + 1}"] = int(subs[q] + ins[q] + dels[q])
    saida["ultima_palavra_err"] = ultima_err
    saida["ultima_palavra_sub"] = ultima_subs
    return saida


# --------------------------------------------------------------------------- #
# Bootstrap — reusa as reamostras, não a função de lacuna
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Lacuna:
    """Lacuna NE−SE de uma medida, em pontos percentuais, com IC percentílico.

    Espelha `wer_gap.GapEstimate` e NÃO a reusa por um motivo de registro: aqui o
    denominador de uma reamostra pode ser ZERO (uma reamostra de falantes pode não
    conter nenhuma data de referência), e `GapEstimate` não tem onde guardar esse
    fato. Deixar essas reamostras caírem sem contá-las violaria o princípio de não
    dropar nada em silêncio — então elas são contadas em
    `n_resamples_indefinidas` e aparecem no relatório.

    Sinal: SEMPRE NE − SE, e toda medida é orientada a PERDA (divergência, perda
    de numeral), de modo que positivo significa uniformemente "pior no NE" — a
    mesma convenção da lacuna de WER do capítulo.
    """

    nome: str
    ne: float
    se: float
    gap_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    frac_positive: float
    n_resamples: int
    n_resamples_indefinidas: int

    @property
    def crosses_zero(self) -> bool:
        return self.ci_lo_pp <= 0.0 <= self.ci_hi_pp

    def as_row(self) -> dict[str, object]:
        return {
            "measure": self.nome,
            "ne_pct": 100 * self.ne,
            "se_pct": 100 * self.se,
            "gap_pp": self.gap_pp,
            "ci_lo_pp": self.ci_lo_pp,
            "ci_hi_pp": self.ci_hi_pp,
            "crosses_zero": self.crosses_zero,
            "frac_positive": self.frac_positive,
            "n_resamples": self.n_resamples,
            "n_resamples_undefined": self.n_resamples_indefinidas,
        }


def _razao(numerador: np.ndarray, denominador: np.ndarray) -> np.ndarray:
    """Razão elemento a elemento, com `nan` onde o denominador é zero.

    `nan` e não zero: denominador zero significa "a reamostra não tem a medida",
    que é diferente de "a medida é zero". Quem consome conta os `nan`.
    """
    saida = np.full(np.shape(numerador), np.nan, dtype=float)
    valido = denominador > 0
    saida[valido] = np.asarray(numerador, dtype=float)[valido] / denominador[valido]
    return saida


def somas_por_falante(
    frame: pd.DataFrame, colunas: Sequence[str], codigos: Sequence[str]
) -> dict[str, np.ndarray]:
    """Soma de cada coluna por falante, na ORDEM canônica de `codigos`.

    A ordem é a de `SpeakerResamples.speaker_codes`, porque `draws` são índices
    nessa tupla. Alinhar aqui é o que deixa o bootstrap ser indexação de matriz.
    """
    agregado = frame.groupby("speaker_code")[list(colunas)].sum()
    faltando = sorted(set(codigos) - set(agregado.index))
    if faltando:
        raise ValueError(
            f"Falante(s) nas reamostras sem nenhuma janela: {faltando}. "
            "As reamostras e o frame têm de vir do mesmo recorte de falantes."
        )
    sobrando = sorted(set(agregado.index) - set(codigos))
    if sobrando:
        raise ValueError(f"Falante(s) com janela mas fora das reamostras: {sobrando}.")
    alinhado = agregado.reindex(list(codigos))
    return {col: alinhado[col].to_numpy(dtype=np.int64) for col in colunas}


def lacuna_por_pooling(
    nome: str,
    por_falante: Mapping[str, np.ndarray],
    estatistica: Callable[[Mapping[str, np.ndarray]], np.ndarray],
    reamostras: SpeakerResamples,
    *,
    ci_level: float,
) -> Lacuna:
    """Lacuna NE−SE de uma estatística `pooled`, com IC percentílico.

    `estatistica` recebe os totais JÁ SOMADOS (um vetor por coluna, uma entrada
    por reamostra) e devolve a taxa. Essa assinatura é o que permite que F1, taxa
    de erro e recall de numeral passem pelo mesmo caminho de bootstrap: todas são
    função de somas, e `pooled` (soma dos numeradores / soma dos denominadores) é
    a agregação declarada em `wer_bootstrap.aggregation`.
    """
    if reamostras.stratify_by != "region":
        raise ValueError(
            "exige reamostras estratificadas por 'region'; "
            f"recebido stratify_by={reamostras.stratify_by!r}."
        )
    if set(reamostras.strata) != {"NE", "SE"}:
        raise ValueError(f"Estratos esperados {{'NE','SE'}}; recebidos {set(reamostras.strata)}.")
    estrato = np.array(reamostras.stratum_of)
    sorteios = reamostras.draws
    # Estrato do falante SORTEADO em cada célula — deduzido do índice, como
    # `wer_gap.gap_with_ci` faz, para não depender da ordem interna dos blocos.
    estrato_sorteado = estrato[sorteios]
    # A amostra observada é tratada como uma reamostra única com `draws` = a
    # identidade: um caminho de código só para o ponto e para o IC.
    identidade = np.arange(len(reamostras.speaker_codes))[None, :]
    taxas: dict[str, dict[str, np.ndarray]] = {}
    for regiao in ("NE", "SE"):
        mascara = estrato_sorteado == regiao
        mascara_obs = (estrato == regiao)[None, :]
        taxas[regiao] = {
            "boot": estatistica(
                {col: (arr[sorteios] * mascara).sum(axis=1) for col, arr in por_falante.items()}
            ),
            "obs": estatistica(
                {
                    col: (arr[identidade] * mascara_obs).sum(axis=1)
                    for col, arr in por_falante.items()
                }
            ),
        }
    lacunas = 100.0 * (taxas["NE"]["boot"] - taxas["SE"]["boot"])
    validas = ~np.isnan(lacunas)
    if not validas.any():
        raise ValueError(f"Todas as reamostras de '{nome}' saíram indefinidas; medida vazia.")
    cauda = (1.0 - ci_level) / 2.0
    ne_obs = float(taxas["NE"]["obs"][0])
    se_obs = float(taxas["SE"]["obs"][0])
    return Lacuna(
        nome=nome,
        ne=ne_obs,
        se=se_obs,
        gap_pp=100.0 * (ne_obs - se_obs),
        ci_lo_pp=float(np.quantile(lacunas[validas], cauda, method="linear")),
        ci_hi_pp=float(np.quantile(lacunas[validas], 1.0 - cauda, method="linear")),
        frac_positive=float((lacunas[validas] > 0).mean()),
        n_resamples=int(validas.sum()),
        n_resamples_indefinidas=int((~validas).sum()),
    )


def _f1(totais: Mapping[str, np.ndarray]) -> np.ndarray:
    """F1 = 2·TP / (2·TP + FP + FN) — a forma que não precisa de P e R separados."""
    tp = totais["tp"].astype(float)
    return _razao(2 * tp, 2 * tp + totais["fp"] + totais["fn"])


def _divergencia_de_f1(totais: Mapping[str, np.ndarray]) -> np.ndarray:
    """1 − F1, para que positivo signifique "pior" como no WER."""
    return 1.0 - _f1(totais)


def _taxa(totais: Mapping[str, np.ndarray]) -> np.ndarray:
    """Razão simples numerador/denominador (taxa de erro de um quintil, p. ex.)."""
    return _razao(totais["num"], totais["den"])


def _perda(totais: Mapping[str, np.ndarray]) -> np.ndarray:
    """1 − (preservados / referência): a fração do conteúdo que NÃO chegou.

    A orientação a perda é o que mantém o sinal da lacuna uniforme em todo o
    relatório: positivo é sempre "pior no NE", como na lacuna de WER.
    """
    return 1.0 - _taxa(totais)


def lacuna_de_razao(
    nome: str,
    frame: pd.DataFrame,
    *,
    numerador: str,
    denominador: str,
    reamostras: SpeakerResamples,
    ci_level: float,
    orientacao: Callable[[Mapping[str, np.ndarray]], np.ndarray] = _taxa,
) -> Lacuna:
    """Atalho para a forma mais comum: uma razão de duas colunas do frame."""
    por_falante = somas_por_falante(
        frame.rename(columns={numerador: "num", denominador: "den"}),
        ("num", "den"),
        reamostras.speaker_codes,
    )
    return lacuna_por_pooling(nome, por_falante, orientacao, reamostras, ci_level=ci_level)


def _postos(valores: np.ndarray) -> np.ndarray:
    """Postos com empate resolvido pela MÉDIA, como o Spearman exige.

    Vetorizado porque entra dentro do laço do bootstrap: um laço Python sobre
    grupos de empate aqui dominaria o tempo do script. O empate é frequente de
    verdade — `n_segments` tem 8 valores possíveis e metade das janelas vale 8.
    """
    n = len(valores)
    ordem = np.argsort(valores, kind="stable")
    ordenado = valores[ordem]
    inicio_de_grupo = np.empty(n, dtype=bool)
    inicio_de_grupo[0] = True
    inicio_de_grupo[1:] = ordenado[1:] != ordenado[:-1]
    grupo = np.cumsum(inicio_de_grupo) - 1
    primeiro = np.flatnonzero(inicio_de_grupo)
    tamanho = np.diff(np.append(primeiro, n))
    posto_medio = 0.5 * (primeiro + (primeiro + tamanho - 1)) + 1.0
    saida = np.empty(n, dtype=float)
    saida[ordem] = posto_medio[grupo]
    return saida


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """ρ de Spearman = Pearson sobre os postos. `nan` se um dos lados é constante."""
    if len(x) < 3:
        return float("nan")
    rx, ry = _postos(x), _postos(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


@dataclass(frozen=True)
class Correlacao:
    """ρ de Spearman com IC de bootstrap de falante, por região e agregado."""

    x: str
    y: str
    escopo: str
    rho: float
    ci_lo: float
    ci_hi: float
    n_janelas: int

    def as_row(self) -> dict[str, object]:
        return {
            "x": self.x,
            "y": self.y,
            "scope": self.escopo,
            "rho": self.rho,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "n_windows": self.n_janelas,
        }


def correlacoes_com_ic(
    frame: pd.DataFrame,
    coluna_x: str,
    coluna_y: str,
    reamostras: SpeakerResamples,
    indice: SpeakerRowIndex,
    *,
    ci_level: float,
) -> list[Correlacao]:
    """ρ de Spearman no nível da JANELA, com IC reamostrando FALANTES.

    A correlação é entre atributos de janela, mas a reamostragem continua sendo de
    falante: as janelas do mesmo falante compartilham voz e gravação, e tratá-las
    como independentes estreitaria o IC pelo mesmo motivo de sempre.
    """
    estrato = np.array(reamostras.stratum_of)
    x = frame[coluna_x].to_numpy(dtype=float)
    y = frame[coluna_y].to_numpy(dtype=float)
    regioes = frame["region"].to_numpy()
    cauda = (1.0 - ci_level) / 2.0
    saida: list[Correlacao] = []
    for escopo in ("NE", "SE", "agregado"):
        if escopo == "agregado":
            seletor = np.ones(len(estrato), dtype=bool)
            linhas_obs = np.arange(len(x))
        else:
            seletor = estrato == escopo
            linhas_obs = np.flatnonzero(regioes == escopo)
        replicas = np.empty(reamostras.n_resamples, dtype=float)
        for b in range(reamostras.n_resamples):
            sorteio = reamostras.draws[b]
            linhas = indice.rows_for_draw(sorteio[seletor[sorteio]])
            replicas[b] = _spearman(x[linhas], y[linhas])
        validas = replicas[~np.isnan(replicas)]
        saida.append(
            Correlacao(
                x=coluna_x,
                y=coluna_y,
                escopo=escopo,
                rho=_spearman(x[linhas_obs], y[linhas_obs]),
                ci_lo=float(np.quantile(validas, cauda, method="linear")),
                ci_hi=float(np.quantile(validas, 1.0 - cauda, method="linear")),
                n_janelas=int(len(linhas_obs)),
            )
        )
    return saida


def distribuicao_com_ic(
    frame: pd.DataFrame,
    coluna: str,
    reamostras: SpeakerResamples,
    indice: SpeakerRowIndex,
    *,
    ci_level: float,
) -> dict[str, object]:
    """Quartis e média de uma medida de JANELA, por região, com IC das lacunas.

    Quartis e não só a média pela razão de `08_wer_regional.py`: uma lacuna que
    vem de um deslocamento geral e uma que vem da cauda pedem leituras diferentes,
    e a média não distingue as duas.

    O bootstrap aqui NÃO é razão de somas (`pooled` não se aplica a um quantil):
    cada reamostra de falantes expande para o conjunto de janelas daqueles
    falantes, e o quantil é recalculado nele. As MESMAS reamostras do resto do
    script, então os ICs continuam comparáveis.
    """
    estrato = np.array(reamostras.stratum_of)
    valores = frame[coluna].to_numpy(dtype=float)
    regioes = frame["region"].to_numpy()
    estatisticas = {
        "q1": lambda v: float(np.quantile(v, 0.25, method="linear")),
        "mediana": lambda v: float(np.quantile(v, 0.50, method="linear")),
        "q3": lambda v: float(np.quantile(v, 0.75, method="linear")),
        "media": lambda v: float(v.mean()),
    }
    observado = {
        regiao: {nome: fn(valores[regioes == regiao]) for nome, fn in estatisticas.items()}
        | {
            "min": float(valores[regioes == regiao].min()),
            "max": float(valores[regioes == regiao].max()),
            "n": int((regioes == regiao).sum()),
        }
        for regiao in ("NE", "SE")
    }
    replicas = {
        regiao: {nome: np.empty(reamostras.n_resamples) for nome in estatisticas}
        for regiao in ("NE", "SE")
    }
    for b in range(reamostras.n_resamples):
        sorteio = reamostras.draws[b]
        for regiao in ("NE", "SE"):
            linhas = indice.rows_for_draw(sorteio[(estrato == regiao)[sorteio]])
            amostra = valores[linhas]
            for nome, fn in estatisticas.items():
                replicas[regiao][nome][b] = fn(amostra)
    cauda = (1.0 - ci_level) / 2.0
    lacunas = {}
    for nome in estatisticas:
        diferenca = 100.0 * (replicas["NE"][nome] - replicas["SE"][nome])
        lacunas[nome] = {
            "gap_pp": 100.0 * (observado["NE"][nome] - observado["SE"][nome]),
            "ci_lo_pp": float(np.quantile(diferenca, cauda, method="linear")),
            "ci_hi_pp": float(np.quantile(diferenca, 1.0 - cauda, method="linear")),
            "frac_positive": float((diferenca > 0).mean()),
        }
    return {"observed": observado, "gaps": lacunas}


# --------------------------------------------------------------------------- #
# Quintis: taxa local, contribuição e os testes de artefato
# --------------------------------------------------------------------------- #
def _soma(frame: pd.DataFrame, coluna: str) -> int:
    return int(frame[coluna].sum())


def taxa_de_quintil(frame: pd.DataFrame, quintil: int, tipo: str) -> float:
    """Taxa LOCAL do quintil: erros do quintil / palavras de referência do quintil.

    É a densidade de erro naquele trecho — a resposta para "o erro é mais denso no
    fim?". Diferente da CONTRIBUIÇÃO (abaixo), que divide pelo total da janela.
    """
    return _soma(frame, f"{tipo}_q{quintil}") / _soma(frame, f"den_q{quintil}")


def contribuicao_de_quintil(frame: pd.DataFrame, quintil: int, tipo: str) -> float:
    """Contribuição do quintil para a taxa da JANELA INTEIRA.

    Denominador é o total de palavras de referência, não o do quintil. É esta a
    forma que soma ao número do capítulo: as cinco contribuições de substituição
    somam a taxa de substituição total, então a lacuna por quintil soma os
    +1,33 pp da lacuna de substituição. Sem as duas versões lado a lado o leitor
    não consegue reconciliar os números, porque elas diferem por um fator de ~5.
    """
    total = sum(_soma(frame, f"den_q{q}") for q in range(1, N_QUINTIS + 1))
    return _soma(frame, f"{tipo}_q{quintil}") / total


def excesso_do_ultimo_quinto(frame: pd.DataFrame, tipo: str, *, sufixo_den: str = "den") -> float:
    """Taxa do quintil 5 menos a taxa média dos quintis 1–4, em pp.

    É a medida de CONCENTRAÇÃO: zero significa erro uniforme ao longo da janela.
    """
    q5 = _soma(frame, f"{tipo}_q{N_QUINTIS}") / _soma(frame, f"{sufixo_den}_q{N_QUINTIS}")
    base_num = sum(_soma(frame, f"{tipo}_q{q}") for q in range(1, N_QUINTIS))
    base_den = sum(_soma(frame, f"{sufixo_den}_q{q}") for q in range(1, N_QUINTIS))
    return 100.0 * (q5 - base_num / base_den)


def lacuna_padronizada(
    frame: pd.DataFrame, pesos: Mapping[str, float], coluna_de_faixa: str, tipo: str, quintil: int
) -> float:
    """Lacuna NE−SE da taxa local do quintil, padronizada pelas faixas de `pesos`.

    Padronização DIRETA à distribuição do NE: a lacuna é calculada dentro de cada
    faixa e recombinada com o peso que a faixa tem entre as janelas do NE. É o que
    responde "e se as janelas do SE tivessem a mesma distribuição de comprimento
    das do NE?" — a pergunta que decide se a lacuna é efeito de comprimento. A
    distribuição do NE é a referência porque é o grupo menor: padronizar para ele
    não extrapola para faixas onde o NE não tem janela.
    """
    total = 0.0
    for faixa, peso in pesos.items():
        bloco = frame[frame[coluna_de_faixa] == faixa]
        ne = bloco[bloco["region"] == "NE"]
        se = bloco[bloco["region"] == "SE"]
        if ne.empty or se.empty:
            # Faixa sem as duas regiões não tem lacuna definida. Como os pesos vêm
            # da distribuição do NE, uma faixa vazia no NE tem peso 0 e nunca cai
            # aqui; uma vazia no SE seria extrapolação, e é relatada pelo chamador.
            continue
        total += (
            peso * 100.0 * (taxa_de_quintil(ne, quintil, tipo) - taxa_de_quintil(se, quintil, tipo))
        )
    return total


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    version = args.normalizer or config.wer.normalizer_version
    boot = config.wer_bootstrap
    fronteiras = list(args.duration_bins or config.sensitivity.window_duration_bins)

    # ------------------------------------------------------------- entrada
    janelas = pd.read_parquet(args.windows)
    trilha = ExclusionLedger(unit="janela")
    trilha.total_in = len(janelas)
    fora = janelas[~janelas["region"].isin(["NE", "SE"])]
    if len(fora):
        trilha.drop(DROP_FORA_DE_REGIAO, len(fora))
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")

    # O recorte etário NÃO é refeito aqui: `outputs/windows.parquet` já vem
    # recortado (é de onde saem os 33/132 falantes do capítulo). O que se faz é
    # CONFERIR, para que um arquivo não recortado falhe alto em vez de produzir
    # números silenciosamente incomparáveis com os já publicados.
    idade_min, idade_max = int(janelas["age"].min()), int(janelas["age"].max())
    if idade_min < config.age_min or idade_max > config.age_max:
        raise ValueError(
            f"Janelas com idade fora de [{config.age_min}, {config.age_max}]: "
            f"observado [{idade_min}, {idade_max}]. Este script não refaz o recorte — "
            "regenere windows.parquet."
        )

    cache: dict[str, str] = {}
    for linha in args.transcriptions.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            obj = json.loads(linha)
            cache[obj["window_id"]] = obj["text"]

    print(
        f"- normalizador: {version} | modelo: {args.model_key}\n"
        f"- janelas em {args.windows}: {trilha.total_in} "
        f"| em NE/SE: {len(janelas)} | com transcrição: {len(cache)}\n"
        f"- idade observada: [{idade_min}, {idade_max}] "
        f"(recorte do YAML: [{config.age_min}, {config.age_max}])\n"
        f"- variantes de conteúdo: {sorted(VARIANTES_DE_CONTEUDO)} "
        f"(principal: {VARIANTE_PRINCIPAL})\n"
        f"- lista de função: {len(PALAVRAS_DE_FUNCAO)} palavras "
        f"+ {len(AUXILIARES)} formas auxiliares\n"
        f"- vocabulário numérico estrito: {len(NUMERAL_ESTRITO)} tokens "
        f"(importado de metrics/normalize.py)"
    )

    # --------------------------------------------------------- medição
    linhas: list[dict[str, object]] = []
    for registro in janelas.itertuples(index=False):
        hipotese = cache.get(registro.window_id)
        if hipotese is None:
            trilha.drop(DROP_SEM_TRANSCRICAO)
            continue
        try:
            medidas = medir_janela(registro.reference_text, hipotese, version=version)
        except EmptyReferenceError:
            trilha.drop(DROP_REFERENCIA_VAZIA)
            continue
        if medidas[f"tp_{VARIANTE_PRINCIPAL}"] + medidas[f"fn_{VARIANTE_PRINCIPAL}"] == 0:
            # Referência sem nenhuma palavra de conteúdo: o F1 é 0/0, indefinido.
            # Excluída e CONTADA, nunca imputada como F1 = 0 (que leria como
            # "perdeu todo o conteúdo") nem como F1 = 1.
            trilha.drop(DROP_SEM_CONTEUDO)
            continue
        linhas.append(
            {
                "window_id": registro.window_id,
                "speaker_code": registro.speaker_code,
                "region": registro.region,
                "age": int(registro.age),
                "duration_s": float(registro.duration_s),
                "n_segments": int(registro.n_segments),
                **medidas,
            }
        )
        trilha.kept += 1
    trilha.assert_balanced()
    print("\n" + "\n".join(trilha.to_markdown()))

    por_janela = pd.DataFrame(linhas).sort_values("window_id").reset_index(drop=True)
    for nome in VARIANTES_DE_CONTEUDO:
        tp = por_janela[f"tp_{nome}"]
        por_janela[f"f1_{nome}"] = (
            2 * tp / (2 * tp + por_janela[f"fp_{nome}"] + por_janela[f"fn_{nome}"])
        )
        por_janela[f"divergencia_{nome}"] = 1.0 - por_janela[f"f1_{nome}"]
    por_janela["wer_janela"] = (
        por_janela["substitutions"] + por_janela["insertions"] + por_janela["deletions"]
    ) / por_janela["n_ref_words"]
    # Denominadores sem a última palavra, para o teste de borda. O quintil 5
    # perde exatamente uma palavra por janela.
    for q in range(1, N_QUINTIS + 1):
        por_janela[f"dsf_q{q}"] = por_janela[f"den_q{q}"] - (1 if q == N_QUINTIS else 0)
        por_janela[f"esf_q{q}"] = por_janela[f"err_q{q}"] - (
            por_janela["ultima_palavra_err"] if q == N_QUINTIS else 0
        )
        por_janela[f"ssf_q{q}"] = por_janela[f"sub_q{q}"] - (
            por_janela["ultima_palavra_sub"] if q == N_QUINTIS else 0
        )
    base_14 = sum(por_janela[f"err_q{q}"] for q in range(1, N_QUINTIS)) / sum(
        por_janela[f"den_q{q}"] for q in range(1, N_QUINTIS)
    )
    por_janela["excesso_q5"] = (
        por_janela[f"err_q{N_QUINTIS}"] / por_janela[f"den_q{N_QUINTIS}"] - base_14
    )
    # Rótulos EXPLÍCITOS, em vez de `str()` do intervalo do pandas: o formato do
    # rótulo entra no CSV e no JSON, e não deve depender da versão do pandas.
    rotulos_de_duracao = tuple(
        f"[{baixo:g}, {alto:g})"
        for baixo, alto in zip(fronteiras[:-1], fronteiras[1:], strict=True)
    )
    for coluna, valores, fronteiras_da_faixa, rotulos in (
        ("faixa_duracao", "duration_s", fronteiras, rotulos_de_duracao),
        (
            "faixa_segmentos",
            "n_segments",
            [FAIXAS_DE_SEGMENTOS[0][0], *(alto for _, alto in FAIXAS_DE_SEGMENTOS)],
            ROTULOS_DE_SEGMENTOS,
        ),
    ):
        faixa = pd.cut(por_janela[valores], fronteiras_da_faixa, right=False, labels=list(rotulos))
        if faixa.isna().any():
            fora = por_janela.loc[faixa.isna(), ["window_id", valores]]
            raise ValueError(
                f"{len(fora)} janela(s) com '{valores}' fora das fronteiras "
                f"{list(fronteiras_da_faixa)}: {fora.to_dict('records')[:5]}. "
                "Nenhuma janela pode cair fora da estratificação sem ser contada."
            )
        por_janela[coluna] = faixa.astype(str)

    ne = por_janela[por_janela["region"] == "NE"]
    se = por_janela[por_janela["region"] == "SE"]

    # ------------------------------------- conferência contra o script 09
    conferencia: dict[str, object] = {"disponivel": False}
    if args.error_pairs.is_file():
        pares_commitados = pd.read_parquet(args.error_pairs, columns=["window_id", "kind"])
        esperado = pares_commitados["kind"].value_counts().to_dict()
        obtido = {
            "substitute": _soma(por_janela, "substitutions"),
            "insert": _soma(por_janela, "insertions"),
            "delete": _soma(por_janela, "deletions"),
        }
        bate = all(int(esperado.get(k, -1)) == v for k, v in obtido.items())
        conferencia = {"disponivel": True, "esperado": esperado, "obtido": obtido, "bate": bate}
        print(
            f"\n=== Conferência contra {args.error_pairs.name} ==="
            f"\n  S/I/D do script 09: {esperado}"
            f"\n  S/I/D recomputados aqui: {obtido}"
            f"\n  {'IDÊNTICOS' if bate else 'DIVERGEM — investigar antes de ler o resto'}"
        )
        if not bate:
            raise ValueError(
                "As contagens recomputadas não batem com as do script 09; "
                "as medidas abaixo descreveriam erros diferentes dos do capítulo."
            )

    # --------------------------------------------------------- reamostras
    reamostras = make_speaker_resamples(
        por_janela[["speaker_code", "region"]],
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    indice = SpeakerRowIndex(reamostras.speaker_codes, por_janela["speaker_code"])
    print(
        f"\n- bootstrap: {reamostras.n_resamples} reamostras | semente {reamostras.seed} "
        f"| estratificado por {reamostras.stratify_by} "
        f"| {boot.ci_type}, {100 * boot.ci_level:.0f}%, {boot.aggregation}"
        f"\n- falantes por estrato: {reamostras.observed_stratum_sizes}"
        f"\n- (mesmos parâmetros da lacuna de WER do capítulo, por isso os ICs são"
        f"\n   comparáveis entre as duas análises)"
    )

    # Âncora: a lacuna de WER refeita por este caminho de código. Se ela não
    # reproduzir os +1,52 pp [+0,10; +2,96] do capítulo, nada abaixo é confiável.
    registros_wer = [
        WerRecord(
            window_id=str(linha.window_id),
            speaker_code=str(linha.speaker_code),
            model_key=args.model_key,
            substitutions=int(linha.substitutions),
            insertions=int(linha.insertions),
            deletions=int(linha.deletions),
            n_reference_words=int(linha.n_ref_words),
            normalizer_version=version,
        )
        for linha in por_janela.itertuples(index=False)
    ]
    regiao_de_falante = dict(zip(por_janela["speaker_code"], por_janela["region"], strict=True))
    ancora = gap_with_ci(
        registros_wer, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level
    )
    print(
        f"\n=== Âncora: lacuna de WER por este caminho de código ==="
        f"\n  NE {100 * ancora.ne:.2f}%  SE {100 * ancora.se:.2f}%  "
        f"lacuna {ancora.gap_pp:+.2f} pp  IC [{ancora.ci_lo_pp:+.2f}, {ancora.ci_hi_pp:+.2f}]"
        f"\n  publicado no capítulo: +1,52 pp IC [+0,10; +2,96]"
    )

    # ===================================================== 1. F1 de conteúdo
    print("\n=== 1. F1 de palavra de conteúdo (micro, pooled) ===")
    print("  Insensível a ordem e a repetição: mede se o conteúdo chegou, não se a")
    print("  sequência bate. `para`/`pra` e `está`/`tá` são palavra de função e não")
    print("  entram — a convenção ortográfica do modelo não move esta medida.")
    f1_por_variante: dict[str, dict[str, object]] = {}
    lacunas_f1: dict[str, Lacuna] = {}
    for nome in sorted(VARIANTES_DE_CONTEUDO):
        colunas = {f"tp_{nome}": "tp", f"fp_{nome}": "fp", f"fn_{nome}": "fn"}
        por_falante = somas_por_falante(
            por_janela.rename(columns=colunas), ("tp", "fp", "fn"), reamostras.speaker_codes
        )
        lacuna = lacuna_por_pooling(
            f"divergencia_conteudo_{nome}",
            por_falante,
            _divergencia_de_f1,
            reamostras,
            ci_level=boot.ci_level,
        )
        lacunas_f1[nome] = lacuna
        detalhe = {}
        for regiao, bloco in (("NE", ne), ("SE", se)):
            tp, fp, fn = (_soma(bloco, f"{c}_{nome}") for c in ("tp", "fp", "fn"))
            detalhe[regiao] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp),
                "recall": tp / (tp + fn),
                "f1": 2 * tp / (2 * tp + fp + fn),
            }
        f1_por_variante[nome] = detalhe
        marca = "cruza" if lacuna.crosses_zero else "NÃO cruza"
        print(
            f"\n  variante '{nome}'"
            f"{' (principal)' if nome == VARIANTE_PRINCIPAL else ''}:"
            f"\n    NE  P={100 * detalhe['NE']['precision']:.2f}%  "
            f"R={100 * detalhe['NE']['recall']:.2f}%  F1={100 * detalhe['NE']['f1']:.2f}%"
            f"\n    SE  P={100 * detalhe['SE']['precision']:.2f}%  "
            f"R={100 * detalhe['SE']['recall']:.2f}%  F1={100 * detalhe['SE']['f1']:.2f}%"
            f"\n    divergência (1−F1): NE {100 * lacuna.ne:.2f}%  SE {100 * lacuna.se:.2f}%  "
            f"lacuna {lacuna.gap_pp:+.2f} pp  "
            f"IC [{lacuna.ci_lo_pp:+.2f}, {lacuna.ci_hi_pp:+.2f}]  {marca}"
            f"  (reamostras > 0: {lacuna.frac_positive:.4f})"
        )
    principal = lacunas_f1[VARIANTE_PRINCIPAL]
    print(
        f"\n  Comparação que responde à objeção do texto ao WER: a lacuna de WER é"
        f"\n  {ancora.gap_pp:+.2f} pp e a de divergência de conteúdo é {principal.gap_pp:+.2f} pp"
        f" ({100 * principal.gap_pp / ancora.gap_pp:.0f}% dela)."
        f"\n  A disparidade NÃO é feita de palavra funcional nem de convenção"
        f"\n  ortográfica: ela sobrevive a remover as duas por construção."
    )

    # ============================================== 2. numerais e datas
    print("\n=== 2. Perda de numeral e de data ===")
    print("  O normalizador v1 converte dígito para extenso ANTES do WER, então")
    print("  numeral aqui é PALAVRA. Detecção pelo vocabulário que a normalização")
    print("  produz, importado dela. `um` sai do conjunto estrito: é 60% das")
    print("  ocorrências e em fala espontânea o artigo domina o cardinal.")
    medidas_numericas = (
        ("perda_token_numeral", "num_token_ok", "num_token_ref", "token numeral"),
        ("perda_expressao_numeral", "num_expr_ok", "num_expr_ref", "expressão inteira"),
        ("perda_data", "data_ok", "data_ref", "data/idade"),
        ("perda_mes", "mes_ok", "mes_ref", "nome de mês"),
    )
    lacunas_numericas: dict[str, Lacuna] = {}
    print(
        f"\n{'medida':<20}{'ref NE':>8}{'ref SE':>8}{'perda NE':>10}{'perda SE':>10}"
        f"{'lacuna':>10}{'IC 95%':>20}"
    )
    for nome, col_ok, col_ref, rotulo in medidas_numericas:
        lacuna = lacuna_de_razao(
            nome,
            por_janela,
            numerador=col_ok,
            denominador=col_ref,
            reamostras=reamostras,
            ci_level=boot.ci_level,
            orientacao=_perda,
        )
        lacunas_numericas[nome] = lacuna
        print(
            f"{rotulo:<20}{_soma(ne, col_ref):>8}{_soma(se, col_ref):>8}"
            f"{100 * lacuna.ne:>9.2f}%{100 * lacuna.se:>9.2f}%"
            f"{lacuna.gap_pp:>+9.2f} pp  [{lacuna.ci_lo_pp:>+6.2f}, {lacuna.ci_hi_pp:>+6.2f}]"
        )
    indefinidas = {
        nome: lacuna.n_resamples_indefinidas
        for nome, lacuna in lacunas_numericas.items()
        if lacuna.n_resamples_indefinidas
    }
    print(
        f"\n  reamostras indefinidas (denominador zero): {indefinidas or 'nenhuma'}"
        f"\n  AVISO de tamanho: o NE tem {_soma(ne, 'data_ref')} datas de referência em "
        f"{int((ne['data_ref'] > 0).sum())} janelas"
        f"\n  e {_soma(ne, 'mes_ref')} nomes de mês. Os ICs destas duas linhas são largos por"
        f"\n  escassez de dado, não por instabilidade do método."
    )
    # Alucinação de numeral: numeral que o ASR escreveu e a referência não tem.
    # Pergunta diferente da perda, e pior para a tarefa a jusante: um item cuja
    # resposta é uma data inventada é respondido com confiança e errado.
    print("\n  Numeral INVENTADO (na hipótese, ausente da referência):")
    for regiao, bloco in (("NE", ne), ("SE", se)):
        ref, hip, ok = (_soma(bloco, f"num_token_{c}") for c in ("ref", "hyp", "ok"))
        print(
            f"    {regiao}: ref {ref} | hipótese {hip} | preservados {ok} "
            f"| inventados {hip - ok} ({100 * (hip - ok) / hip:.1f}% do que escreveu)"
        )
    # A leitura, escrita aqui para que o relatório não deixe o resultado nulo ser
    # lido como resultado positivo pequeno (nem o contrário).
    cruzam_zero = [nome for nome, lacuna in lacunas_numericas.items() if lacuna.crosses_zero]
    data = lacunas_numericas["perda_data"]
    inventados = {
        regiao: (_soma(bloco, "num_token_hyp") - _soma(bloco, "num_token_ok"))
        / _soma(bloco, "num_token_hyp")
        for regiao, bloco in (("NE", ne), ("SE", se))
    }
    print(
        f"\n  LEITURA: {len(cruzam_zero)} das {len(lacunas_numericas)} lacunas numéricas"
        " cruzam zero. Numeral e data"
        "\n  NÃO são o lugar onde a disparidade de conteúdo mora — ou, mais honestamente,"
        "\n  este conjunto não tem poder para dizer que moram: a maior delas (data/idade,"
        f"\n  {data.gap_pp:+.2f} pp, perda {100 * data.ne:.1f}% no NE contra "
        f"{100 * data.se:.1f}% no SE) tem IC de largura "
        f"{data.ci_hi_pp - data.ci_lo_pp:.1f} pp"
        f"\n  sobre {_soma(ne, 'data_ref')} datas de referência no NE. É um alvo para um "
        "conjunto maior, não uma"
        "\n  conclusão. A taxa de numeral INVENTADO, por outro lado, é praticamente igual"
        f"\n  nas duas regiões ({100 * inventados['NE']:.1f}% contra "
        f"{100 * inventados['SE']:.1f}%)."
    )

    # ========================================== 3. quintis e o teste de artefato
    print("\n=== 3. Divergência por quintil de posição na janela ===")
    print("  Taxa LOCAL (erros do quintil / palavras do quintil) e CONTRIBUIÇÃO")
    print("  (erros do quintil / palavras da janela). A segunda é a que soma aos")
    print("  números já reportados: as cinco contribuições somam a taxa total.")
    quintis_rows: list[dict[str, object]] = []
    for tipo, rotulo in (("err", "WER"), ("sub", "substituição"), ("ins", "inserção")):
        print(f"\n  --- {rotulo} ---")
        print(
            f"  {'quintil':<9}{'NE local':>10}{'SE local':>10}{'lacuna':>9}"
            f"{'IC 95%':>19}{'contrib. NE':>13}{'contrib. SE':>13}{'lacuna contrib.':>17}"
        )
        for q in range(1, N_QUINTIS + 1):
            lacuna = lacuna_de_razao(
                f"{tipo}_q{q}",
                por_janela,
                numerador=f"{tipo}_q{q}",
                denominador=f"den_q{q}",
                reamostras=reamostras,
                ci_level=boot.ci_level,
            )
            contrib_ne = contribuicao_de_quintil(ne, q, tipo)
            contrib_se = contribuicao_de_quintil(se, q, tipo)
            quintis_rows.append(
                {
                    "type": tipo,
                    "quintile": q,
                    "ne_local": lacuna.ne,
                    "se_local": lacuna.se,
                    "contribution_ne_pp": 100 * contrib_ne,
                    "contribution_se_pp": 100 * contrib_se,
                    "contribution_gap_pp": 100 * (contrib_ne - contrib_se),
                    **lacuna.as_row(),
                }
            )
            print(
                f"  q{q:<8}{100 * lacuna.ne:>9.2f}%{100 * lacuna.se:>9.2f}%"
                f"{lacuna.gap_pp:>+8.2f} [{lacuna.ci_lo_pp:>+5.2f}, {lacuna.ci_hi_pp:>+5.2f}]"
                f"{100 * contrib_ne:>12.3f} {100 * contrib_se:>12.3f} "
                f"{100 * (contrib_ne - contrib_se):>+16.3f}"
            )
        soma_ne = sum(contribuicao_de_quintil(ne, q, tipo) for q in range(1, N_QUINTIS + 1))
        soma_se = sum(contribuicao_de_quintil(se, q, tipo) for q in range(1, N_QUINTIS + 1))
        print(
            f"  {'soma':<9}{'':>10}{'':>10}{'':>9}{'':>19}"
            f"{100 * soma_ne:>12.3f} {100 * soma_se:>12.3f} {100 * (soma_ne - soma_se):>+16.3f}"
            f"   <- reconcilia com o capítulo"
        )

    print("\n  --- 3a. Teste de borda: a concentração é a ÚLTIMA PALAVRA? ---")
    print("  Se o quintil 5 é alto porque o bloco de áudio foi cortado, o dano mora")
    print("  na última palavra e sai quando ela sai. Uma palavra por janela.")
    print("  A contagem da última posição inclui as INSERÇÕES no fim da janela (o")
    print("  alinhamento as ancora ali), que é a forma mais comum do dano de borda:")
    print("  o decodificador continua escrevendo depois do fim do áudio. Por isso o")
    print("  número é 'erros por janela' e pode passar de 100%.")
    borda: dict[str, object] = {}
    for regiao, bloco in (("NE", ne), ("SE", se)):
        taxa_ultima = _soma(bloco, "ultima_palavra_err") / len(bloco)
        base = sum(_soma(bloco, f"err_q{q}") for q in range(1, N_QUINTIS)) / sum(
            _soma(bloco, f"den_q{q}") for q in range(1, N_QUINTIS)
        )
        borda[regiao] = {
            "taxa_ultima_palavra": taxa_ultima,
            "taxa_q1_a_q4": base,
            "razao": taxa_ultima / base,
            "excesso_q5_com_ultima_pp": excesso_do_ultimo_quinto(bloco, "err"),
            "excesso_q5_sem_ultima_pp": excesso_do_ultimo_quinto(bloco, "esf", sufixo_den="dsf"),
            "excesso_q5_sub_com_ultima_pp": excesso_do_ultimo_quinto(bloco, "sub"),
            "excesso_q5_sub_sem_ultima_pp": excesso_do_ultimo_quinto(
                bloco, "ssf", sufixo_den="dsf"
            ),
        }
        d = borda[regiao]
        print(
            f"    {regiao}: {100 * taxa_ultima:.1f} erros por janela na última posição "
            f"contra {100 * base:.1f}% nos quintis 1–4 ({d['razao']:.2f}x)"
            f"\n        excesso do q5: com a última {d['excesso_q5_com_ultima_pp']:+.2f} pp "
            f"-> sem ela {d['excesso_q5_sem_ultima_pp']:+.2f} pp"
        )
    borda["lacuna_excesso_com_ultima_pp"] = (
        borda["NE"]["excesso_q5_com_ultima_pp"] - borda["SE"]["excesso_q5_com_ultima_pp"]
    )
    borda["lacuna_excesso_sem_ultima_pp"] = (
        borda["NE"]["excesso_q5_sem_ultima_pp"] - borda["SE"]["excesso_q5_sem_ultima_pp"]
    )
    print(
        f"    lacuna NE−SE do excesso do q5: com a última palavra "
        f"{borda['lacuna_excesso_com_ultima_pp']:+.2f} pp "
        f"-> sem ela {borda['lacuna_excesso_sem_ultima_pp']:+.2f} pp"
    )

    print("\n  --- 3b. Estratificação por DURAÇÃO e por Nº DE SEGMENTOS ---")
    print(f"  Fronteiras de duração: {fronteiras} (de sensitivity.window_duration.bins)")
    print(f"  Faixas de segmentos: {FAIXAS_DE_SEGMENTOS}")
    estratos_rows: list[dict[str, object]] = []
    for coluna, rotulo, ordem in (
        ("faixa_duracao", "duração", rotulos_de_duracao),
        ("faixa_segmentos", "segmentos", ROTULOS_DE_SEGMENTOS),
    ):
        print(f"\n  por {rotulo}:")
        print(
            f"  {'faixa':<16}{'n NE':>6}{'n SE':>6}{'exc. NE':>10}{'exc. SE':>10}"
            f"{'lac. exc.':>11}{'lac. S q5':>11}{'lac. S q1-4':>13}"
        )
        for faixa in ordem:
            bloco = por_janela[por_janela[coluna] == faixa]
            bne, bse = bloco[bloco["region"] == "NE"], bloco[bloco["region"] == "SE"]
            if bne.empty or bse.empty:
                print(f"  {faixa:<16}{len(bne):>6}{len(bse):>6}   faixa sem as duas regiões")
                estratos_rows.append(
                    {"stratum": coluna, "band": faixa, "n_ne": len(bne), "n_se": len(bse)}
                )
                continue
            exc_ne = excesso_do_ultimo_quinto(bne, "err")
            exc_se = excesso_do_ultimo_quinto(bse, "err")
            s_q5 = 100 * (taxa_de_quintil(bne, 5, "sub") - taxa_de_quintil(bse, 5, "sub"))
            num_ne = sum(_soma(bne, f"sub_q{q}") for q in range(1, N_QUINTIS))
            den_ne = sum(_soma(bne, f"den_q{q}") for q in range(1, N_QUINTIS))
            num_se = sum(_soma(bse, f"sub_q{q}") for q in range(1, N_QUINTIS))
            den_se = sum(_soma(bse, f"den_q{q}") for q in range(1, N_QUINTIS))
            s_q14 = 100 * (num_ne / den_ne - num_se / den_se)
            estratos_rows.append(
                {
                    "stratum": coluna,
                    "band": faixa,
                    "n_ne": len(bne),
                    "n_se": len(bse),
                    "excess_ne_pp": exc_ne,
                    "excess_se_pp": exc_se,
                    "excess_gap_pp": exc_ne - exc_se,
                    "sub_gap_q5_pp": s_q5,
                    "sub_gap_q1a4_pp": s_q14,
                }
            )
            print(
                f"  {faixa:<16}{len(bne):>6}{len(bse):>6}{exc_ne:>+9.2f} {exc_se:>+9.2f} "
                f"{exc_ne - exc_se:>+10.2f} {s_q5:>+10.2f} {s_q14:>+12.2f}"
            )

    print("\n  --- 3c. Correlação do excesso do q5 com comprimento (ρ de Spearman) ---")
    print("  Previsão da hipótese de ARTEFATO, declarada antes de olhar: se o dano é")
    print("  de extensão absoluta fixa (o fim do bloco), em janela longa o último")
    print("  quinto cobre mais segundos e o dano dilui — ρ NEGATIVO com a duração.")
    correlacoes: list[Correlacao] = []
    for coluna in ("duration_s", "n_segments", "n_ref_words"):
        correlacoes.extend(
            correlacoes_com_ic(
                por_janela, "excesso_q5", coluna, reamostras, indice, ci_level=boot.ci_level
            )
        )
    print(f"  {'par':<30}{'escopo':>10}{'rho':>9}{'IC 95%':>20}{'n':>7}")
    for correlacao in correlacoes:
        print(
            f"  {'excesso_q5 x ' + correlacao.y:<30}{correlacao.escopo:>10}"
            f"{correlacao.rho:>+9.4f}  [{correlacao.ci_lo:>+6.3f}, {correlacao.ci_hi:>+6.3f}]"
            f"{correlacao.n_janelas:>7}"
        )

    print("\n  --- 3d. Lacuna do q5 padronizada pela duração do NE ---")
    print("  A referência 'q1–4' aqui é a MÉDIA das quatro lacunas locais, não uma")
    print("  lacuna agrupada: a padronização é feita quintil a quintil, e combinar")
    print("  antes de padronizar misturaria as duas operações.")
    pesos_ne = (ne["faixa_duracao"].value_counts(normalize=True)).to_dict()
    sem_se = sorted(faixa for faixa in pesos_ne if se[se["faixa_duracao"] == faixa].empty)
    if sem_se:
        print(f"    AVISO: faixa(s) com janela no NE e não no SE, excluídas da soma: {sem_se}")
    print(
        f"    pesos (distribuição de duração do NE): "
        f"{ {k: round(v, 4) for k, v in sorted(pesos_ne.items())} }"
    )
    padronizacao: list[dict[str, object]] = []
    for tipo, rotulo in (("err", "WER"), ("sub", "substituição")):
        bruta_q5 = 100 * (taxa_de_quintil(ne, 5, tipo) - taxa_de_quintil(se, 5, tipo))
        padrao_q5 = lacuna_padronizada(por_janela, pesos_ne, "faixa_duracao", tipo, 5)
        brutas_q14 = []
        padroes_q14 = []
        for q in range(1, N_QUINTIS):
            brutas_q14.append(100 * (taxa_de_quintil(ne, q, tipo) - taxa_de_quintil(se, q, tipo)))
            padroes_q14.append(lacuna_padronizada(por_janela, pesos_ne, "faixa_duracao", tipo, q))
        bruta_q14 = float(np.mean(brutas_q14))
        padrao_q14 = float(np.mean(padroes_q14))
        padronizacao.append(
            {
                "type": tipo,
                "gap_q5_raw_pp": bruta_q5,
                "gap_q5_standardized_pp": padrao_q5,
                "gap_q1a4_raw_pp": bruta_q14,
                "gap_q1a4_standardized_pp": padrao_q14,
                "ratio_raw": bruta_q5 / bruta_q14 if bruta_q14 else float("nan"),
                "ratio_standardized": padrao_q5 / padrao_q14 if padrao_q14 else float("nan"),
            }
        )
        print(
            f"    {rotulo:<14} q5: bruta {bruta_q5:+.2f} -> padronizada {padrao_q5:+.2f} pp"
            f"  |  q1–4: bruta {bruta_q14:+.2f} -> padronizada {padrao_q14:+.2f} pp"
            f"  |  razão q5/q1–4: bruta {bruta_q5 / bruta_q14:.2f} "
            f"-> padronizada {padrao_q5 / padrao_q14:.2f}"
        )

    # ================================== 4. divergência no nível da janela
    print("\n=== 4. Divergência no nível da janela (1 − F1 de conteúdo) ===")
    print("  Ordena as janelas da mais intacta à mais corrompida. Quartis e não só")
    print("  a média: deslocamento geral e cauda pesada pedem leituras diferentes.")
    distribuicao = distribuicao_com_ic(
        por_janela,
        f"divergencia_{VARIANTE_PRINCIPAL}",
        reamostras,
        indice,
        ci_level=boot.ci_level,
    )
    for regiao in ("NE", "SE"):
        d = distribuicao["observed"][regiao]
        print(
            f"  {regiao} (n={d['n']}): min {100 * d['min']:.1f}% | Q1 {100 * d['q1']:.1f}% | "
            f"mediana {100 * d['mediana']:.1f}% | Q3 {100 * d['q3']:.1f}% | "
            f"max {100 * d['max']:.1f}% | média {100 * d['media']:.1f}%"
        )
    print(f"\n  {'estatística':<14}{'lacuna':>10}{'IC 95%':>22}  zero?")
    for nome in ("q1", "mediana", "q3", "media"):
        g = distribuicao["gaps"][nome]
        cruza = g["ci_lo_pp"] <= 0 <= g["ci_hi_pp"]
        print(
            f"  {nome:<14}{g['gap_pp']:>+9.2f} pp  "
            f"[{g['ci_lo_pp']:>+6.2f}, {g['ci_hi_pp']:>+6.2f}]   "
            f"{'cruza' if cruza else 'NÃO cruza'}"
        )
    print(
        "\n  A lacuna cresce do Q1 ao Q3: a disparidade está na cauda das janelas"
        "\n  mais corrompidas, não num deslocamento uniforme."
    )
    print("\n  CCDF: fração de janelas acima do limiar de divergência")
    print(f"  {'limiar':>8}{'NE':>9}{'SE':>9}{'razão':>9}")
    ccdf_rows = []
    coluna_divergencia = f"divergencia_{VARIANTE_PRINCIPAL}"
    for limiar in LIMIARES_DE_DIVERGENCIA:
        fracao_ne = float((ne[coluna_divergencia] > limiar).mean())
        fracao_se = float((se[coluna_divergencia] > limiar).mean())
        razao = fracao_ne / fracao_se if fracao_se > 0 else float("nan")
        ccdf_rows.append({"threshold": limiar, "NE": fracao_ne, "SE": fracao_se, "ratio": razao})
        texto_razao = f"{razao:.2f}x" if np.isfinite(razao) else "indef."
        print(f"  {limiar:>8.2f}{100 * fracao_ne:>8.1f}%{100 * fracao_se:>8.1f}%{texto_razao:>9}")
    print(
        "  Acima de 0,20 a razão se inverte: as pouquíssimas janelas mais"
        "\n  catastróficas são do SE, coerente com o pior falante do conjunto ser"
        "\n  do SE (25,1% de WER, ver 08_wer_regional.py)."
    )

    ordenado = por_janela.sort_values(
        [coluna_divergencia, "window_id"], ascending=[False, True]
    ).reset_index(drop=True)
    ordenado["rank_divergencia"] = np.arange(1, len(ordenado) + 1)
    print(f"\n  {args.top} janelas mais corrompidas:")
    print(f"  {'#':>4}  {'window_id':<18}{'reg':>4}{'1-F1':>8}{'WER':>8}{'dur':>7}{'seg':>5}")
    for linha in ordenado.head(args.top).itertuples(index=False):
        print(
            f"  {linha.rank_divergencia:>4}  {linha.window_id:<18}{linha.region:>4}"
            f"{100 * getattr(linha, coluna_divergencia):>7.1f}%"
            f"{100 * linha.wer_janela:>7.1f}%{linha.duration_s:>7.1f}{linha.n_segments:>5}"
        )
    intactas = int((por_janela[coluna_divergencia] == 0).sum())
    print(
        f"\n  janelas com divergência ZERO (todo o conteúdo chegou): {intactas} "
        f"({100 * intactas / len(por_janela):.1f}%) — "
        f"NE {int((ne[coluna_divergencia] == 0).sum())}, "
        f"SE {int((se[coluna_divergencia] == 0).sum())}"
    )

    # ============================================================== veredito
    # O texto é montado a partir dos números medidos nesta execução, e não
    # redigido à mão: um veredito com número digitado vira mentira silenciosa na
    # primeira vez que o dado mudar.
    substituicao = next(linha for linha in padronizacao if linha["type"] == "sub")
    duracao_media = {
        regiao: float(bloco["duration_s"].mean()) for regiao, bloco in (("NE", ne), ("SE", se))
    }
    delta_duracao = 100 * (duracao_media["NE"] / duracao_media["SE"] - 1)
    rho_agregado = next(c for c in correlacoes if c.y == "duration_s" and c.escopo == "agregado")
    veredito = [
        "A palavra 'concentração' esconde DUAS perguntas, e o dado as responde de",
        "formas diferentes:",
        "",
        "(i) A MAGNITUDE do último quinto é, em parte, ARTEFATO do janelamento.",
        f"    A última posição da janela acumula {borda['SE']['razao']:.1f}x mais erro que a base"
        f" no SE",
        f"    e {borda['NE']['razao']:.1f}x no NE, e tirar essa ÚNICA palavra derruba o excesso do",
        f"    q5 do SE de {borda['SE']['excesso_q5_com_ultima_pp']:+.2f} para "
        f"{borda['SE']['excesso_q5_sem_ultima_pp']:+.2f} pp. Além disso o excesso",
        f"    CAI com a duração da janela (ρ = {rho_agregado.rho:+.3f}, "
        f"IC [{rho_agregado.ci_lo:+.3f}, {rho_agregado.ci_hi:+.3f}]),",
        "    que é exatamente o que um dano de extensão absoluta fixa no fim do bloco",
        "    prediz: em janela longa o último quinto cobre mais segundos e o dano dilui.",
        "    Nada disso é propriedade do modelo — é o nosso corte de áudio.",
        "",
        "(ii) A LACUNA REGIONAL dentro do último quinto NÃO é artefato de comprimento.",
        f"    Ela sobrevive a remover a última palavra "
        f"({borda['lacuna_excesso_com_ultima_pp']:+.2f}"
        f" -> {borda['lacuna_excesso_sem_ultima_pp']:+.2f} pp),",
        "    sobrevive dentro de cada faixa de duração e de nº de segmentos, e sobrevive à",
        "    padronização direta pela distribuição de duração do NE: a razão q5/q1–4 da",
        f"    lacuna de substituição é {substituicao['ratio_raw']:.2f} bruta e "
        f"{substituicao['ratio_standardized']:.2f} padronizada.",
        f"    A janela do NE é {abs(delta_duracao):.1f}% mais "
        f"{'curta' if delta_duracao < 0 else 'longa'} que a do SE "
        f"({duracao_media['NE']:.1f}s contra {duracao_media['SE']:.1f}s),",
        "    então o efeito de comprimento atua A FAVOR da hipótese de artefato — e",
        "    mesmo assim ela não dá conta da lacuna.",
        "",
        "CONCLUSÃO: o dado sustenta que o último quinto é mais danificado por razão de",
        "DESENHO (fronteira de bloco, mais visível em janela curta), e que o modelo",
        "degrada MAIS no último quinto para o NE do que para o SE por razão que NÃO é",
        "o comprimento do bloco. Reportar as duas coisas juntas; reportar só a",
        "primeira apagaria o achado, e só a segunda o inflaria.",
    ]
    print("\n=== VEREDITO: artefato de janelamento ou propriedade do modelo? ===")
    for linha_do_veredito in veredito:
        print(f"  {linha_do_veredito}")

    # ------------------------------------------------------------- artefatos
    destino = args.outputs
    destino.mkdir(parents=True, exist_ok=True)
    colunas_csv = [
        "rank_divergencia",
        "window_id",
        "speaker_code",
        "region",
        "age",
        "duration_s",
        "n_segments",
        "n_ref_words",
        "n_hyp_words",
        "substitutions",
        "insertions",
        "deletions",
        "wer_janela",
        *(f"{c}_{v}" for v in sorted(VARIANTES_DE_CONTEUDO) for c in ("tp", "fp", "fn", "f1")),
        *(f"divergencia_{v}" for v in sorted(VARIANTES_DE_CONTEUDO)),
        "num_token_ref",
        "num_token_ok",
        "num_token_hyp",
        "num_expr_ref",
        "num_expr_ok",
        "num_expr_hyp",
        "data_ref",
        "data_ok",
        "data_hyp",
        "mes_ref",
        "mes_ok",
        *(
            f"{c}_q{q}"
            for q in range(1, N_QUINTIS + 1)
            for c in ("den", "err", "sub", "ins", "del")
        ),
        "ultima_palavra_err",
        "ultima_palavra_sub",
        "excesso_q5",
        "faixa_duracao",
        "faixa_segmentos",
    ]
    ordenado[colunas_csv].to_csv(destino / f"content_divergence_{version}.csv", index=False)
    resumo = {
        "normalizer_version": version,
        "model_key": args.model_key,
        "n_windows": len(por_janela),
        "content_word_definition": {
            "variants": {nome: sorted(lista) for nome, lista in VARIANTES_DE_CONTEUDO.items()},
            "primary": VARIANTE_PRINCIPAL,
            "n_function_words": len(PALAVRAS_DE_FUNCAO),
            "n_auxiliary_forms": len(AUXILIARES),
        },
        "numeral_vocabulary": {
            "strict": sorted(NUMERAL_ESTRITO),
            "clitic": sorted(NUMERAL_CLITICO),
            "months": sorted(MESES),
            "temporal_context": sorted(PALAVRAS_TEMPORAIS),
            "neighbourhood": JANELA_DE_VIZINHANCA,
        },
        "bootstrap": {
            "n_resamples": reamostras.n_resamples,
            "seed": reamostras.seed,
            "stratify_by": reamostras.stratify_by,
            "ci_level": boot.ci_level,
            "ci_type": boot.ci_type,
            "aggregation": boot.aggregation,
            "stratum_sizes": reamostras.observed_stratum_sizes,
        },
        "consistency_check": conferencia,
        "wer_anchor": ancora.as_row(),
        "content_f1": {
            "by_variant": f1_por_variante,
            "gaps": {nome: lacuna.as_row() for nome, lacuna in lacunas_f1.items()},
        },
        "numeral_loss": {
            "gaps": {nome: lacuna.as_row() for nome, lacuna in lacunas_numericas.items()},
            "counts": {
                regiao: {
                    col: _soma(bloco, col)
                    for col in (
                        "num_token_ref",
                        "num_token_ok",
                        "num_token_hyp",
                        "num_expr_ref",
                        "num_expr_ok",
                        "data_ref",
                        "data_ok",
                        "mes_ref",
                        "mes_ok",
                    )
                }
                | {"n_windows_with_date": int((bloco["data_ref"] > 0).sum())}
                for regiao, bloco in (("NE", ne), ("SE", se))
            },
        },
        "quintiles": quintis_rows,
        "edge_test": borda,
        "strata": estratos_rows,
        "duration_bins": fronteiras,
        "segment_bands": [list(f) for f in FAIXAS_DE_SEGMENTOS],
        "spearman": [c.as_row() for c in correlacoes],
        "standardization": padronizacao,
        "window_divergence": {"distribution": distribuicao, "ccdf": ccdf_rows},
        "verdict": veredito,
        "exclusion_ledger": trilha.to_markdown(),
    }
    (destino / f"content_divergence_{version}.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - content_divergence_{version}.json"
        f"\n  - content_divergence_{version}.csv  ({len(ordenado)} linhas)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
