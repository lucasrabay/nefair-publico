"""Itens de múltipla escolha cujo distrator é O QUE O ASR ESCREVEU (mcq-v4).

O mecanismo em uma frase: a referência diz `caderno`, o ASR escreveu `cadeado`, e
as duas viram as alternativas da MESMA pergunta.

POR QUE OS TRÊS MECANISMOS ANTERIORES FALHARAM
----------------------------------------------
O desenho original pedia distratores ancorados em outros trechos da mesma
entrevista, e as duas primeiras versões do prompt (`mcq-v1`, `mcq-v3`) tentaram
obter isso pedindo ao LLM gerador que ancorasse cada distrator num trecho de
OUTRA janela. Medido no piloto: o controle textual (o filtro que descarta item
respondível sem ouvir a fala) derrubou 109 dos 120 itens — 90,8% contra 15,6%
de acaso, com as três famílias de modelo concordando. O diagnóstico descartou
pista lexical (a correta era a de maior sobreposição com a pergunta em 8,3% dos
descartados, ABAIXO dos 25% de acaso): a causa era estrutural. O gerador obedecia
ao pé da letra e TRANSPLANTAVA a frase do outro trecho; frase sobre outro assunto
não é alternativa, é um não-sequitur, e quem lê a pergunta a elimina sem ouvir
nada. A `mcq-v3` trocou "ancorar" por "reescrever no enquadramento da pergunta" e
não mudou nada mensurável (81/81/69% contra 76/70/65% da v1, n=16: o erro padrão
é ~10 pontos). O que a medição ensinou: pergunta e alternativa correta são
CO-GERADAS, então qualquer distrator retrofitado depois não casa com o formato
semântico da pergunta.

O QUE ESTE MÓDULO INVERTE
-------------------------
Aqui as duas alternativas existem ANTES da pergunta, e nenhuma das duas é escrita
por LLM. A correta é a palavra da referência humana; o distrator é a palavra que
o ASR escreveu naquela posição daquela janela. Isso mata o não-sequitur **por
construção**: as duas são respostas plausíveis à mesma pergunta não porque o
prompt mandou, mas porque um sistema que OUVIU o áudio confundiu uma com a outra.
E um modelo que lê apenas pergunta e alternativas não tem como saber qual das
duas palavras plausíveis foi dita — que é exatamente a condição que o controle
textual testa.

É também a operacionalização direta de uma observação da literatura (jung2026):
"a alteração de um único caractere elimina por completo a
resposta correta da predição, uma falha semântica que o WER praticamente não
registra". O par de erro é essa alteração, medida no nosso próprio corpus.

O papel do LLM encolhe para uma coisa: escrever a pergunta cuja resposta é a
palavra da referência, dado o contexto da janela — e sem ver o distrator (ver
`prompts.render_confusion_question_prompt`).

O QUE ESTE MÓDULO TEM DE DECIDIR, E COMO
----------------------------------------
Nem todo par de substituição serve. `treinado` → `treinada` não muda o sentido:
as duas alternativas seriam a MESMA resposta em duas formas, e o item não teria
resposta única. `catorze` → `quatorze` é a mesma palavra escrita de dois jeitos, e
nem o áudio decidiria. `planta` → `pranta` tem um não-palavra do lado errado, e
quem sabe português elimina sem ouvir — o vazamento que o controle textual mede,
de volta em outra roupa. E `janela` → `sorriso`, par acusticamente distante, não
é confusão: é artefato de alinhamento, e o distrator volta a ser não-sequitur.

Daí os critérios abaixo. Todos são decidíveis por FORMA (é o que o projeto tem:
separar flexão de troca lexical com precisão exigiria lematizador de PT-BR, que
não existe aqui — ver `scripts/09_error_pairs.py`), todos são chave nomeada no
`items.yaml`, e todos contam o que descartam. A direção do erro é deliberada:
cada critério prefere rejeitar um par bom a aceitar um par ruim, porque o pool
elegível é ~10× maior do que a cota e a escassez não é o problema.

Função pura de ponta a ponta, menos a chamada ao gerador: a seleção, a validação
e a montagem dos itens são testáveis sem rede.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from nefair.config import ConfusionConfig
from nefair.items.generate import (
    DROP_BAD_ENVELOPE,
    DROP_EMPTY_QUESTION,
    DROP_MISSING_ITEM,
    DROP_MODEL_ERROR,
    DROP_PAIR_NOT_AT_POSITION,
    DROP_QUESTION_GIVES_THE_ANSWER,
    DROP_QUOTE_NOT_IN_WINDOW,
    GenerationCache,
    LengthCueStats,
    ParsedAlternative,
    ParsedItem,
    build_item,
    derive_seed,
    length_cue_stats,
    normalize_for_quote_match,
    parse_generation_envelope,
    quote_is_grounded,
)
from nefair.metrics.normalize import NORMALIZER_VERSION, normalize, normalize_pair
from nefair.metrics.wer import extract_edit_pairs
from nefair.models.base import QAResult, TextQA
from nefair.models.prompts import (
    PROMPT_VERSION,
    mark_target_word,
    render_confusion_question_prompt,
)
from nefair.schema import ExclusionLedger, Item, Window

# --------------------------------------------------------------------------- #
# Motivos de descarte de PAR (unidade: linha do inventário de pares de erro).
#
# Separados dos motivos de `items/generate.py` porque a unidade é outra: aqui se
# descarta um PAR DE ERRO antes de existir item nenhum; lá se descarta uma
# TENTATIVA DE GERAÇÃO. Misturar os dois faria uma única trilha somar maçãs com
# laranjas e nenhuma das duas fecharia.
# --------------------------------------------------------------------------- #
DROP_NOT_SUBSTITUTION = "nao_e_substituicao"
DROP_ALREADY_CLASSIFIED = "categoria_ja_classificada"
DROP_SHORT_WORD = "palavra_curta"
DROP_GRAMMATICAL_WORD = "palavra_gramatical"
DROP_INFLECTION = "variacao_morfologica"
DROP_SAME_SPOKEN_FORM = "mesma_forma_falada"
DROP_TOO_DISSIMILAR = "distancia_acustica"
DROP_UNATTESTED_WORD = "palavra_nao_atestada"
# Caso particular de `palavra_nao_atestada`, com categoria própria porque diz
# outra coisa: aqui a palavra rara é PREFIXO da outra, o que em fala espontânea
# é truncamento do falante (`cinquen` por `cinquenta`) e não palavra. Categoria à parte
# para que o relatório não leia "o corpus tem palavra estranha" onde o que houve
# foi disfluência.
DROP_LIKELY_TRUNCATION = "provavel_truncamento"
DROP_HYPOTHESIS_IN_WINDOW = "hipotese_ocorre_na_janela"
DROP_REFERENCE_REPEATED = "referencia_repetida_na_janela"
DROP_HYPOTHESIS_REPEATED = "hipotese_repetida_na_transcricao"
DROP_WINDOW_NOT_FOUND = "janela_fora_do_recorte"
DROP_NO_ASR_TEXT = "janela_sem_hipotese_do_asr"
DROP_OVER_QUOTA = "nao_sorteado_pela_cota"

# Ordem canônica no relatório. Segue a ORDEM EM QUE OS CRITÉRIOS SÃO APLICADOS,
# e não a alfabética: lida de cima para baixo, a trilha é o funil.
PAIR_DROP_REASONS: tuple[str, ...] = (
    DROP_NOT_SUBSTITUTION,
    DROP_ALREADY_CLASSIFIED,
    DROP_SHORT_WORD,
    DROP_GRAMMATICAL_WORD,
    DROP_SAME_SPOKEN_FORM,
    DROP_INFLECTION,
    DROP_TOO_DISSIMILAR,
    DROP_WINDOW_NOT_FOUND,
    DROP_NO_ASR_TEXT,
    DROP_HYPOTHESIS_IN_WINDOW,
    DROP_REFERENCE_REPEATED,
    DROP_HYPOTHESIS_REPEATED,
    DROP_UNATTESTED_WORD,
    DROP_LIKELY_TRUNCATION,
    DROP_OVER_QUOTA,
)

PAIR_LEDGER_UNIT = "pares de erro (inventário de `scripts/09_error_pairs.py`)"
ITEM_LEDGER_UNIT = "itens (pares selecionados)"

# Categoria do inventário que contém erro lexical de verdade. As outras três
# (`reducao_falada`, `diacritico`, `plural_s`) são, por construção de
# `scripts/09_error_pairs.py`, diferença de GRAFIA ou de forma falada da mesma
# palavra — exatamente o que não serve de alternativa.
RESIDUAL_CATEGORY = "nao_classificado"


# --------------------------------------------------------------------------- #
# Forma sem diacrítico (só para as heurísticas de forma, nunca para o WER)
# --------------------------------------------------------------------------- #
def fold_accents(word: str) -> str:
    """Minúsculas e sem diacrítico — forma de trabalho das heurísticas daqui.

    Nunca usada no cálculo do WER: em PT-BR o acento é fonêmico (`avô`/`avó`), e
    removê-lo ali colapsaria palavras distintas (ver `metrics/normalize.py`).
    Aqui é seguro porque os pares que diferem SÓ por acento já saíram do
    inventário com a categoria `diacritico`.
    """
    decomposed = unicodedata.normalize("NFD", word.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


# --------------------------------------------------------------------------- #
# Critério 1 — flexão da mesma palavra
# --------------------------------------------------------------------------- #
# Terminações flexionais do PT-BR, como conjunto FECHADO e declarado. É a lista
# que decide se `treinado`/`treinada` é a mesma palavra em duas formas.
#
# Deliberadamente GENEROSA: cada terminação que falta aqui deixa passar um par
# que não muda o sentido, e um par assim produz item sem resposta única — defeito
# pior do que perder um par bom, já que o pool elegível é ~10× a cota.
#
# Não é análise morfológica: é teste de forma. `nove`/`noventa` compartilha o
# prefixo `nove`, mas `nta` não está nesta lista, então o par passa — e passa
# certo, porque `nove` e `noventa` são números diferentes.
INFLECTIONAL_ENDINGS: frozenset[str] = frozenset(
    (
        "",
        # nominais: gênero, número, grau
        "a",
        "o",
        "e",
        "s",
        "as",
        "os",
        "es",
        "is",
        "ns",
        "res",
        "ras",
        "ros",
        # infinitivo, particípio, gerúndio
        "r",
        "ar",
        "er",
        "ir",
        "ado",
        "ada",
        "ados",
        "adas",
        "ido",
        "ida",
        "idos",
        "idas",
        "ando",
        "endo",
        "indo",
        "ndo",
        # presente, pretérito, imperfeito
        "m",
        "u",
        "i",
        "l",
        "am",
        "em",
        "ei",
        "eu",
        "ou",
        "ia",
        "io",
        "ava",
        "iva",
        "va",
        "ara",
        "era",
        "ira",
        "iam",
        "avam",
        "vam",
        "ram",
        "aram",
        "eram",
        "iram",
        "aste",
        "este",
        "iste",
        "astes",
        # futuro do pretérito e subjuntivo
        "aria",
        "eria",
        "iria",
        "ariam",
        "eriam",
        "iriam",
        "sse",
        "asse",
        "esse",
        "isse",
        "ssem",
        "assem",
        "essem",
        "issem",
        # 1ª e 2ª pessoa do plural
        "mos",
        "rmos",
        "amos",
        "emos",
        "imos",
        "armos",
        "ermos",
        "irmos",
        "avamos",
        "iamos",
        # plurais irregulares de -l e -ao
        "ais",
        "eis",
        "ois",
        "uis",
        "oes",
        "aes",
        "aos",
    )
)


def plural_forms(word: str) -> frozenset[str]:
    """Plurais regulares de `word` pelas regras do PT-BR, sem diacrítico.

    Existe à parte de `INFLECTIONAL_ENDINGS` porque o plural de PT-BR muda o fim
    do radical (`final` → `finais`, `irmão` → `irmãos`), e um teste de sufixo
    puro não o enxerga: o prefixo comum de `final`/`finais` é `fina`, e os restos
    `l` e `is` nunca formariam par na lista de terminações.
    """
    base = fold_accents(word)
    forms = {base + "s", base + "es"}
    if base.endswith("l"):
        # `-l` cai e a vogal do plural não é sempre a mesma: `final`/`finais`,
        # `papel`/`papéis`, `fácil`/`fáceis`, `lençol`/`lençóis`. Sem o caso de
        # `-il` → `-eis`, `fácil`/`fáceis` passaria como par de palavras
        # diferentes.
        forms.add(base[:-1] + "is")
        forms.add(base[:-2] + "eis" if base.endswith(("el", "il")) else base[:-1] + "is")
    if base.endswith("m"):
        forms.add(base[:-1] + "ns")
    if base.endswith("ao"):
        forms.update({base[:-2] + "oes", base[:-2] + "aes", base[:-2] + "aos"})
    return frozenset(forms)


def is_inflection_of_same_stem(first: str, second: str, *, min_stem: int) -> bool:
    """As duas palavras são a mesma, flexionada de dois jeitos?

    Dois testes, nesta ordem: plural regular (que mexe no radical) e, depois,
    prefixo comum de pelo menos `min_stem` letras com os dois restos na lista de
    terminações flexionais.

    O segundo teste percorre TODOS os cortes de `min_stem` até o fim do prefixo
    comum, e não só o corte máximo. Cortar sempre no prefixo máximo erra
    exatamente onde a flexão começa com a mesma letra: em `andava`/`andando` o
    prefixo comum é `anda`, e os restos (`va`, `ndo`) parecem não-flexionais —
    mas no corte `and` eles são `ava` e `ando`, que são flexão do mesmo verbo.

    E o segundo teste roda duas vezes: na grafia e na forma falada. O português
    alterna a GRAFIA do radical para preservar o som (`fiquei`/`fico`,
    `comecei`/`começo`), então na grafia o prefixo comum morre antes da flexão —
    `fiquei`/`fico` compartilha só `fi`. Na forma falada os dois viram `fikei` e
    `fiku`, o radical reaparece inteiro e a flexão fica visível.
    """
    for left, right in (
        (fold_accents(first), fold_accents(second)),
        (spoken_form(first), spoken_form(second)),
    ):
        if right in plural_forms(left) or left in plural_forms(right):
            return True
        shared = 0
        for a, b in zip(left, right, strict=False):
            if a != b:
                break
            shared += 1
        for cut in range(min_stem, shared + 1):
            if left[cut:] in INFLECTIONAL_ENDINGS and right[cut:] in INFLECTIONAL_ENDINGS:
                return True
    return False


# --------------------------------------------------------------------------- #
# Critério 2 — distância acústica entre as duas palavras
# --------------------------------------------------------------------------- #
# Reescritas ortografia → som, aplicadas EM ORDEM. Não é transcrição fonética: é
# o mínimo para que duas grafias do mesmo som colapsem na mesma string
# (`catorze`/`quatorze`, `chique`/`xique`, `analisar`/`analizar`,
# `paçoca`/`passoca`), e contém só o que é inequívoco em PT-BR.
#
# Serve a DOIS critérios de uma vez; por isso existe:
#
#   1. se as duas palavras colapsam na MESMA forma, elas soam igual — e aí não há
#      evidência acústica que distinga as alternativas. O item seria impossível
#      mesmo com o áudio perfeito, inclusive para um humano;
#   2. a distância entre as duas formas mede o quanto a confusão é acústica. Par
#      distante (`janela` → `sorriso`) não é confusão de palavra: é artefato de
#      alinhamento, e o distrator volta a ser não-sequitur.
#
# Limitação declarada: as regras ignoram o acento tônico, então pares que só
# diferem por tonicidade colapsam indevidamente. É conservador na direção certa
# (descarta par bom, não aceita par ruim).
_SOUND_RULES: tuple[tuple[str, str], ...] = (
    # dígrafos primeiro, senão as regras de letra solta os quebram
    ("ch", "x"),
    ("lh", "L"),
    ("nh", "N"),
    ("qu", "k"),
    ("gu", "g"),
    ("ss", "s"),
    ("sc", "s"),
    ("xc", "s"),
    ("rr", "r"),
    # /s/ e /k/ escritos de várias formas
    ("ce", "se"),
    ("ci", "si"),
    ("c", "k"),
    ("z", "s"),
    # letras importadas e mudas
    ("h", ""),
    ("y", "i"),
    ("w", "v"),
)


def spoken_form(word: str) -> str:
    """Forma aproximada do som da palavra, para comparar duas grafias.

    Depois das reescritas, duas regras finais do PT-BR falado: vogal FINAL
    reduzida (`fico` soa /fiku/, `leite` soa /lejtʃi/) e `m` final nasalizando
    (`bem`/`ben`). Por último, letra repetida colapsa.

    A redução vale só no FIM da palavra, e isso é limite assumido: `bonito` e
    `bunito` são duas grafias do mesmo som e não colapsam aqui, então um par
    desses sobrevive como resíduo para a revisão humana. Reduzir vogal interna
    também juntaria `mesa` e `missa`, que soam diferente — perda maior do que o
    resíduo que evitaria.
    """
    # O cedilha vem ANTES de `fold_accents`, porque ele não é acento: ele é a
    # grafia de /s/ antes de `a`, `o`, `u`. Decompor `ç` em `c` + cedilha e jogar
    # a cedilha fora transformaria `paçoca` em `pakoka`, e o par
    # `paçoca`/`passoca` — a MESMA palavra escrita de dois jeitos — passaria
    # como se fosse confusão de palavra.
    form = fold_accents(word.replace("ç", "s").replace("Ç", "s"))
    for source, target in _SOUND_RULES:
        form = form.replace(source, target)
    if form.endswith("o"):
        form = form[:-1] + "u"
    if form.endswith("e"):
        form = form[:-1] + "i"
    if form.endswith("m"):
        form = form[:-1] + "n"
    return re.sub(r"(.)\1+", r"\1", form)


def _edit_distance(first: str, second: str) -> int:
    """Distância de Levenshtein entre duas strings curtas.

    Escrita aqui, em vez de importada: são duas palavras de ~10 letras, e a
    alternativa seria uma dependência nova para 12 linhas de programação
    dinâmica. `jiwer` alinha PALAVRAS numa frase, não letras numa palavra.
    """
    if first == second:
        return 0
    previous = list(range(len(second) + 1))
    for i, left in enumerate(first, start=1):
        current = [i]
        for j, right in enumerate(second, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right))
            )
        previous = current
    return previous[-1]


def phonetic_similarity(first: str, second: str) -> float:
    """Semelhança sonora em [0, 1]: `1 - distância / comprimento da maior`.

    1,0 é "soam igual" (e aí o par é descartado por `mesma_forma_falada`); 0,0 é
    "não têm som em comum". `largo`/`lago` dá 0,80; `janela`/`sorriso`, 0,00.
    """
    left, right = spoken_form(first), spoken_form(second)
    longest = max(len(left), len(right))
    if longest == 0:
        return 0.0
    return 1.0 - _edit_distance(left, right) / longest


# --------------------------------------------------------------------------- #
# Critério 3 — palavra gramatical
# --------------------------------------------------------------------------- #
# Palavras de classe fechada (e formas dos verbos `ser`, `estar`, `ter`, `haver`,
# `ir`, que funcionam como auxiliares). Comparadas sem diacrítico.
#
# Por que elas não servem: a alternativa de um item destes é UMA palavra, e a
# resposta "tinha" não responde pergunta nenhuma sobre conteúdo. Um item cuja
# correta é palavra gramatical mede memória de função sintática, não compreensão
# do que foi dito — e é o tipo de item que a revisão humana rejeitaria depois de
# já ter sido pago.
#
# Só entram formas com 4+ letras ou que apareçam de fato no inventário: as de 3
# ou menos já caem no critério de comprimento.
GRAMMATICAL_WORDS: frozenset[str] = frozenset(
    fold_accents(word)
    for word in """
    para pela pelo pelas pelos sobre entre após desde contra durante perante conforme
    esse essa isso este esta isto esses essas estes estas
    aquele aquela aquilo aqueles aquelas nesse nessa neste nesta naquele naquela
    desse dessa deste desta daquele daquela
    você vocês eles elas minha meus minhas teus tuas seus suas
    dele dela deles delas nosso nossa nossos nossas
    cada algum alguma alguns algumas nenhum nenhuma outro outra outros outras
    todo toda todos todas muito muita muitos muitas pouco pouca poucos poucas
    mesmo mesma mesmos mesmas tanto tanta tantos tantas qualquer quaisquer
    quem qual quais onde aonde quanto quanta quantos quantas cujo cuja
    porque quando como então também mais ainda pois porém portanto embora enquanto
    assim aqui agora depois antes sempre nunca menos talvez apenas inclusive
    tudo nada algo
    ser sendo sido somos são era eram fui foi foram fosse fossem seja sejam seria serão
    estar estando estado estou está estamos estão estava estavam estive esteve estivesse
    ter tendo tido tenho temos tinha tinham tive teve tivesse tivessem terá terão teria
    haver havendo havido havia haviam houve houvesse
    indo vamos
    """.split()
)


def is_grammatical(word: str) -> bool:
    """A palavra é de classe fechada (ou auxiliar)? Ver `GRAMMATICAL_WORDS`."""
    return fold_accents(word) in GRAMMATICAL_WORDS


# --------------------------------------------------------------------------- #
# Critério 4 — atestação lexical no corpus
# --------------------------------------------------------------------------- #
def build_lexicon(texts: Iterable[str], *, version: str = NORMALIZER_VERSION) -> dict[str, int]:
    """Contagem de tipos sobre transcrições HUMANAS, no mesmo normalizador do WER.

    É o léxico contra o qual se pergunta "isto é palavra do português falado?".
    Vem do corpus inteiro (317.743 segmentos, ~3,6 milhões de tokens) e não de
    uma lista externa por três razões: não acrescenta dependência, cobre nome
    próprio e regionalismo que dicionário não traz, e tudo que está nele foi
    escrito por um transcritor humano — que é a definição operacional de palavra
    que este projeto pode defender.

    Limitação declarada: o léxico tem falso negativo. Uma palavra legítima do
    português que nenhum transcritor escreveu (um derivado raro como `reaquecer`)
    fica abaixo do piso, e o par em que ela aparece é descartado por
    `palavra_nao_atestada`. O piso é
    chave nomeada (`min_lexicon_count`) exatamente para que esse custo seja
    revisável, e não uma decisão enterrada no código.
    """
    counts: dict[str, int] = {}
    for text in texts:
        if not text:
            continue
        for token in normalize(text, version).split():
            counts[token] = counts.get(token, 0) + 1
    return counts


def is_likely_truncation(first: str, second: str) -> bool:
    """A mais curta é PREFIXO estrito da mais longa (na forma falada)?

    Em fala espontânea o falante interrompe a palavra pelo FIM (`cinquen`,
    `quaren`, `falan`), e o CORAA transcreve o fragmento sem marcá-lo — não há
    hífen nem reticência na `normalized_text` para reconhecê-lo. O que sobra é
    a assimetria do português: ele flexiona e deriva no fim e prefixa no começo,
    então *prefixo* estrito é sinal de truncamento, enquanto *sufixo* estrito é
    sinal de prefixação legítima — `mundo`/`imundo`, `parece`/`aparece`,
    `prestou`/`emprestou`, `mercado`/`supermercado`, `fazer`/`refazer` são
    todos pares de palavras diferentes de verdade.

    Isto **não** basta para descartar: `nove` é prefixo de `noventa` e `três` de
    `trezentos`, e esses são pares de palavras diferentes de verdade. Quem
    desempata é a atestação: fragmento é raro, palavra corrente é frequente.
    Daí o piso mais alto de `min_lexicon_count_if_prefix`, aplicado só
    quando esta função devolve verdadeiro.
    """
    left, right = spoken_form(first), spoken_form(second)
    if left == right:
        return False
    shorter, longer = sorted((left, right), key=len)
    return longer.startswith(shorter)


def count_outside_window(
    word: str, *, lexicon: Mapping[str, int], window_reference: str, version: str
) -> int:
    """Ocorrências de `word` no corpus FORA da janela em questão.

    Descontar a própria janela é o que impede que uma palavra se ateste sozinha:
    a referência da janela faz parte do corpus, então um erro de digitação do
    transcritor que só ocorre ali (`resevrar`) pareceria atestado e viraria a
    resposta correta de um item cuja correta não é palavra.
    """
    inside = normalize(window_reference, version).split().count(word)
    return lexicon.get(word, 0) - inside


# --------------------------------------------------------------------------- #
# Linha do inventário e par selecionado
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PairRow:
    """Uma linha de `outputs/error_pairs_<v>.parquet`, como dataclass.

    Entra como dataclass (e não como `DataFrame`) para que a seleção seja
    testável sem pandas e para que um nome de coluna trocado falhe na leitura, no
    script, e não no meio da lógica.
    """

    window_id: str
    speaker_code: str
    region: str
    kind: str
    reference: str
    hypothesis: str
    ref_index: int
    category: str

    @staticmethod
    def from_mapping(row: Mapping[str, Any]) -> PairRow:
        missing = [
            field
            for field in (
                "window_id",
                "speaker_code",
                "region",
                "kind",
                "reference",
                "hypothesis",
                "ref_index",
                "category",
            )
            if field not in row
        ]
        if missing:
            raise ValueError(
                f"Linha do inventário de pares sem os campos {missing}. O parquet "
                "não segue o contrato de `scripts/09_error_pairs.py`."
            )
        return PairRow(
            window_id=str(row["window_id"]),
            speaker_code=str(row["speaker_code"]),
            region=str(row["region"]),
            kind=str(row["kind"]),
            reference=str(row["reference"]),
            hypothesis=str(row["hypothesis"]),
            ref_index=int(row["ref_index"]),
            category=str(row["category"]),
        )


@dataclass(frozen=True)
class ConfusionPair:
    """Par aprovado por todos os critérios, com as medidas que o aprovaram.

    As medidas viajam junto (e não são recalculadas depois) porque elas são o
    que a Metodologia precisa reportar sobre o instrumento: quão próximas soam as
    duas alternativas e quão atestada é cada uma no corpus.
    """

    window_id: str
    speaker_code: str
    region: str
    ref_index: int
    reference: str
    hypothesis: str
    phonetic_similarity: float
    reference_count: int
    hypothesis_count: int

    @property
    def sort_key(self) -> tuple[str, int]:
        """Ordem canônica de um par: janela e depois posição na referência."""
        return (self.window_id, self.ref_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "speaker_code": self.speaker_code,
            "region": self.region,
            "ref_index": self.ref_index,
            "reference": self.reference,
            "hypothesis": self.hypothesis,
            "phonetic_similarity": self.phonetic_similarity,
            "reference_count": self.reference_count,
            "hypothesis_count": self.hypothesis_count,
        }


@dataclass(frozen=True)
class SelectionOutcome:
    """Pares selecionados, trilha de exclusão fechada e cota por região."""

    pairs: tuple[ConfusionPair, ...]
    ledger: ExclusionLedger
    eligible_by_region: tuple[tuple[str, int], ...]
    selected_by_region: tuple[tuple[str, int], ...]


# --------------------------------------------------------------------------- #
# Seleção
# --------------------------------------------------------------------------- #
def _eligibility_reason(
    row: PairRow,
    *,
    config: ConfusionConfig,
    window: Window | None,
    hypothesis_text: str | None,
    lexicon: Mapping[str, int],
    version: str,
) -> str | None:
    """Primeiro critério que o par viola, ou `None` se ele passa em todos.

    A ORDEM é a do funil e é deliberada: critérios que dependem só das duas
    palavras vêm antes dos que dependem da janela, e os que dependem da janela
    antes do que depende do corpus inteiro. Assim a trilha de exclusão se lê como
    diagnóstico ("o inventário é dominado por flexão") em vez de como mistura, e
    o custo computacional cresce só para quem passou do critério barato.
    """
    if row.kind != "substitute":
        return DROP_NOT_SUBSTITUTION
    if row.category != RESIDUAL_CATEGORY:
        return DROP_ALREADY_CLASSIFIED
    if (
        len(row.reference) < config.min_word_letters
        or len(row.hypothesis) < config.min_word_letters
    ):
        return DROP_SHORT_WORD
    if is_grammatical(row.reference) or is_grammatical(row.hypothesis):
        return DROP_GRAMMATICAL_WORD
    # A forma falada idêntica vem ANTES da flexão porque é o diagnóstico mais
    # específico: `paçoca`/`passoca` é a mesma palavra escrita de dois jeitos,
    # e não flexão. Na ordem inversa o teste de flexão engolia esses pares (ele
    # também roda sobre a forma falada) e o relatório perdia o número — que é
    # justamente o que diz quantos pares seriam impossíveis até com o áudio.
    if spoken_form(row.reference) == spoken_form(row.hypothesis):
        return DROP_SAME_SPOKEN_FORM
    if is_inflection_of_same_stem(row.reference, row.hypothesis, min_stem=config.min_stem_letters):
        return DROP_INFLECTION
    if phonetic_similarity(row.reference, row.hypothesis) < config.min_phonetic_similarity:
        return DROP_TOO_DISSIMILAR
    if window is None:
        return DROP_WINDOW_NOT_FOUND
    if not hypothesis_text:
        return DROP_NO_ASR_TEXT

    reference_norm, hypothesis_norm = normalize_pair(
        window.reference_text, hypothesis_text, version
    )
    reference_tokens = reference_norm.split()
    hypothesis_tokens = hypothesis_norm.split()
    # O distrator tem de ser palavra que o falante NÃO disse nesta janela: se o
    # ASR escreveu `noventa` em outro ponto porque `noventa` foi dito ali, as
    # duas alternativas seriam verdadeiras e o item não teria resposta única.
    if row.hypothesis in reference_tokens:
        return DROP_HYPOTHESIS_IN_WINDOW
    # A correta tem de ocorrer UMA vez: a pergunta aponta para uma posição, e com
    # duas ocorrências não há como o enunciado dizer qual delas.
    if reference_tokens.count(row.reference) != 1:
        return DROP_REFERENCE_REPEATED
    # E o distrator tem de ocorrer uma vez na hipótese, senão a citação que prova
    # "o ASR escreveu isto aqui" não sabe qual ocorrência está mostrando.
    if hypothesis_tokens.count(row.hypothesis) != 1:
        return DROP_HYPOTHESIS_REPEATED

    truncation = is_likely_truncation(row.reference, row.hypothesis)
    floor = config.min_lexicon_count_if_prefix if truncation else config.min_lexicon_count
    for word in (row.reference, row.hypothesis):
        attested = count_outside_window(
            word,
            lexicon=lexicon,
            window_reference=window.reference_text,
            version=version,
        )
        if attested < floor:
            return DROP_LIKELY_TRUNCATION if truncation else DROP_UNATTESTED_WORD
    return None


def _pair_from_row(
    row: PairRow, *, window: Window, hypothesis_text: str, lexicon: Mapping[str, int], version: str
) -> ConfusionPair:
    return ConfusionPair(
        window_id=row.window_id,
        speaker_code=row.speaker_code,
        region=row.region,
        ref_index=row.ref_index,
        reference=row.reference,
        hypothesis=row.hypothesis,
        phonetic_similarity=phonetic_similarity(row.reference, row.hypothesis),
        reference_count=count_outside_window(
            row.reference, lexicon=lexicon, window_reference=window.reference_text, version=version
        ),
        hypothesis_count=count_outside_window(
            row.hypothesis, lexicon=lexicon, window_reference=window.reference_text, version=version
        ),
    )


def _shuffled(items: Sequence[Any], seed: int) -> list[Any]:
    """`items` na ordem sorteada por `seed`, sem tocar em RNG global."""
    if len(items) <= 1:
        return list(items)
    rng = np.random.default_rng(seed)
    return [items[int(i)] for i in rng.permutation(len(items))]


def select_confusion_pairs(
    rows: Iterable[PairRow],
    *,
    config: ConfusionConfig,
    windows: Mapping[str, Window],
    hypotheses: Mapping[str, str],
    lexicon: Mapping[str, int],
    version: str = NORMALIZER_VERSION,
) -> SelectionOutcome:
    """Seleciona a cota de pares por região, de forma determinística e espalhada.

    A REGRA DE SELEÇÃO, declarada porque é decisão de desenho e não detalhe:

    1. aplicam-se os critérios de elegibilidade (ver `_eligibility_reason`);
    2. dentro de cada região, os falantes elegíveis são embaralhados com semente
       derivada de `(seed, região)`, e os pares de cada falante com semente
       derivada de `(seed, falante)`;
    3. a cota é preenchida em RODADAS: um par de cada falante por rodada, na
       ordem embaralhada, até fechar `n_items_per_region`.

    Por que rodada, e não "os primeiros N": o round-robin espalha a cota pelo
    maior número possível de falantes, o que importa porque o bootstrap da
    análise reamostra FALANTES — concentrar 40 itens em 5 falantes daria um IC
    largo por desenho. E por que embaralhar em vez de ordenar por `speaker_code`:
    o código do falante codifica estado e ordem de coleta, então varrer em ordem
    alfabética até a cota escolheria por estado.

    Por que embaralhar os pares DENTRO do falante: pegar sempre o primeiro par de
    cada janela ancoraria a cota no começo das entrevistas (o mesmo cuidado de
    `generate.select_context_windows`).
    """
    ordered = sorted(rows, key=lambda row: (row.window_id, row.ref_index, row.reference))
    ledger = ExclusionLedger(unit=PAIR_LEDGER_UNIT, total_in=len(ordered))

    eligible: dict[str, dict[str, list[ConfusionPair]]] = {}
    for row in ordered:
        window = windows.get(row.window_id)
        reason = _eligibility_reason(
            row,
            config=config,
            window=window,
            hypothesis_text=hypotheses.get(row.window_id),
            lexicon=lexicon,
            version=version,
        )
        if reason is not None:
            ledger.drop(reason)
            continue
        assert window is not None  # garantido por DROP_WINDOW_NOT_FOUND
        pair = _pair_from_row(
            row,
            window=window,
            hypothesis_text=hypotheses[row.window_id],
            lexicon=lexicon,
            version=version,
        )
        eligible.setdefault(pair.region, {}).setdefault(pair.speaker_code, []).append(pair)

    selected: list[ConfusionPair] = []
    selected_by_region: list[tuple[str, int]] = []
    eligible_by_region: list[tuple[str, int]] = []
    for region in config.regions:
        by_speaker = eligible.get(region, {})
        eligible_by_region.append((region, sum(len(v) for v in by_speaker.values())))
        speakers = _shuffled(
            sorted(by_speaker), derive_seed(config.seed, "confusion-speakers", region)
        )
        queues = {
            speaker: _shuffled(
                sorted(by_speaker[speaker], key=lambda p: p.sort_key),
                derive_seed(config.seed, "confusion-pairs", speaker),
            )
            for speaker in speakers
        }
        taken: list[ConfusionPair] = []
        round_index = 0
        while len(taken) < config.n_items_per_region:
            progressed = False
            for speaker in speakers:
                if len(taken) >= config.n_items_per_region:
                    break
                queue = queues[speaker]
                if round_index < len(queue):
                    taken.append(queue[round_index])
                    progressed = True
            if not progressed:
                # Região com menos pares elegíveis do que a cota. Não é para
                # compensar com a outra região: a comparação NE × SE depende de
                # as duas colunas serem o que o dado deu, e o relatório diz o
                # tamanho real de cada uma.
                break
            round_index += 1
        selected.extend(taken)
        selected_by_region.append((region, len(taken)))

    chosen = {(p.window_id, p.ref_index) for p in selected}
    for by_speaker in eligible.values():
        for pairs in by_speaker.values():
            for pair in pairs:
                if (pair.window_id, pair.ref_index) not in chosen:
                    ledger.drop(DROP_OVER_QUOTA)
    # Região fora de `config.regions` não tem cota e também não é "descartada por
    # critério": conta como fora da cota, que é o que ela é.
    ledger.kept = len(selected)
    ledger.assert_balanced()

    selected.sort(key=lambda p: p.sort_key)
    return SelectionOutcome(
        pairs=tuple(selected),
        ledger=ledger,
        eligible_by_region=tuple(eligible_by_region),
        selected_by_region=tuple(selected_by_region),
    )


# --------------------------------------------------------------------------- #
# Proveniência: o par existe NAQUELA posição DAQUELA janela?
# --------------------------------------------------------------------------- #
def substitutions_in_window(
    reference_text: str, hypothesis_text: str, *, version: str = NORMALIZER_VERSION
) -> dict[int, tuple[str, str]]:
    """Substituições do alinhamento daquela janela, indexadas por `ref_index`.

    Recalculada dos DOIS TEXTOS, e não lida do inventário: é o que transforma a
    proveniência do distrator de etiqueta em afirmação verificável. No mecanismo
    v1/v3 a proveniência era "este distrator veio da janela w06" e a prova era
    uma citação literal de w06. Aqui a proveniência é `(window_id, ref_index)` da
    PRÓPRIA janela, e a prova é esta: o alinhamento referência × hipótese daquela
    janela produz exatamente este par nesta posição.

    Pega a única mentira possível neste mecanismo, que é deriva: o parquet de
    pares ser de uma execução de ASR e as transcrições, de outra.
    """
    pairs = extract_edit_pairs(reference_text, hypothesis_text, version=version)
    return {
        pair.ref_index: (pair.reference, pair.hypothesis)
        for pair in pairs
        if pair.kind == "substitute"
    }


def pair_is_grounded(
    pair: ConfusionPair,
    *,
    reference_text: str,
    hypothesis_text: str,
    version: str = NORMALIZER_VERSION,
) -> bool:
    """O alinhamento daquela janela produz este par nesta posição?"""
    found = substitutions_in_window(reference_text, hypothesis_text, version=version).get(
        pair.ref_index
    )
    return found == (pair.reference, pair.hypothesis)


# --------------------------------------------------------------------------- #
# Validação da pergunta devolvida pelo gerador
# --------------------------------------------------------------------------- #
def validate_question(question: str, *, pair: ConfusionPair, min_stem: int) -> str | None:
    """Motivo de descarte da pergunta, ou `None` se ela serve.

    Duas checagens, e as duas são sobre VAZAMENTO, não sobre estilo:

    - pergunta vazia não é pergunta;
    - pergunta que contém a palavra da referência, a do ASR ou uma flexão de
      qualquer das duas entrega a resposta de graça. Com alternativas de uma
      palavra, essa é a pista lexical na sua forma mais crua: quem lê o enunciado
      acha a correta por sobreposição de palavra, sem ouvir nada. Sob a `mcq-v1`
      a sobreposição lexical foi medida e NÃO era a causa do vazamento (8,3%,
      abaixo dos 25% de acaso); não é para ela se tornar a causa agora.

    O limite de palavras do prompt (`max_question_words`) NÃO é conferido aqui:
    pergunta comprida é item pior, não item inválido, e derrubá-la depois de a
    chamada ter sido paga trocaria amostra por estilo. O comprimento do item vai
    ao relatório por `Item.length_chars`.
    """
    if not question.strip():
        return DROP_EMPTY_QUESTION
    tokens = normalize_for_quote_match(question).split()
    for word in (pair.reference, pair.hypothesis):
        folded = fold_accents(word)
        for token in tokens:
            if token == folded or is_inflection_of_same_stem(token, word, min_stem=min_stem):
                return DROP_QUESTION_GIVES_THE_ANSWER
    return None


# --------------------------------------------------------------------------- #
# Montagem do item
# --------------------------------------------------------------------------- #
def quote_around(tokens: Sequence[str], index: int, *, context_words: int) -> str:
    """Trecho literal de `tokens` em volta de `index`, com `context_words` de cada lado.

    É a citação que vai para a planilha de revisão: o revisor precisa ver a
    palavra no contexto em que foi dita (e, do lado do distrator, no contexto em
    que o ASR a escreveu) para julgar se o par faz sentido como item.
    """
    start = max(0, index - context_words)
    return " ".join(tokens[start : index + context_words + 1])


def build_confusion_item(
    pair: ConfusionPair,
    *,
    question: str,
    window: Window,
    hypothesis_text: str,
    index: int,
    generator_model: str,
    config: ConfusionConfig,
    version: str = NORMALIZER_VERSION,
) -> Item:
    """Monta o `Item` de duas alternativas a partir do par e da pergunta.

    A ordem canônica das duas alternativas é sorteada com semente derivada do
    `item_id`. Pôr sempre a correta em A seria determinístico e errado de outro
    jeito: a execução permuta as alternativas, mas a planilha de revisão mostra a
    ordem canônica, e um revisor humano que visse a correta sempre na primeira
    linha reviaria com essa expectativa.

    As duas alternativas declaram a MESMA janela em `source_window_id` — é o que
    o mecanismo novo significa. O que as distingue é de qual texto daquela janela
    vem a citação: a correta cita a REFERÊNCIA humana, o distrator cita a
    HIPÓTESE do ASR. Reusamos `Alternative` sem alterá-la, então é este docstring
    (e o relatório) que registra a convenção.
    """
    reference_norm, hypothesis_norm = normalize_pair(
        window.reference_text, hypothesis_text, version
    )
    reference_tokens = reference_norm.split()
    hypothesis_tokens = hypothesis_norm.split()
    correct = ParsedAlternative(
        text=pair.reference,
        is_correct=True,
        source_window_id=pair.window_id,
        source_quote=quote_around(
            reference_tokens, pair.ref_index, context_words=config.quote_context_words
        ),
    )
    distractor = ParsedAlternative(
        text=pair.hypothesis,
        is_correct=False,
        source_window_id=pair.window_id,
        source_quote=quote_around(
            hypothesis_tokens,
            hypothesis_tokens.index(pair.hypothesis),
            context_words=config.quote_context_words,
        ),
    )
    item_id = Item.make_id(window.window_id, index)
    first_is_correct = derive_seed(config.seed, "confusion-order", item_id) % 2 == 0
    alternatives = (correct, distractor) if first_is_correct else (distractor, correct)
    return build_item(
        ParsedItem(question=question.strip(), alternatives=alternatives),
        window=window,
        index=index,
        generator_model=generator_model,
    )


# --------------------------------------------------------------------------- #
# Sumário e orquestração
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegionPairStats:
    """Por região: quantos pares elegíveis, quantos na cota, quantos viraram item."""

    region: str
    n_eligible: int
    n_selected: int
    n_items: int
    n_speakers: int


@dataclass(frozen=True)
class ConfusionSummary:
    """Números da construção, prontos para o relatório e para o JSON de estágio."""

    generator_model_id: str
    generator_version: str
    prompt_version: str
    normalizer_version: str
    n_pairs_in: int
    n_pairs_eligible: int
    n_pairs_selected: int
    n_items: int
    pair_dropped: dict[str, int]
    item_dropped: dict[str, int]
    by_region: tuple[RegionPairStats, ...]
    n_alternatives: int
    chance: float
    seed: int
    min_word_letters: int
    min_stem_letters: int
    min_phonetic_similarity: float
    min_lexicon_count: int
    mean_phonetic_similarity: float
    length_cue: LengthCueStats
    n_cache_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator_model_id": self.generator_model_id,
            "generator_version": self.generator_version,
            "prompt_version": self.prompt_version,
            "normalizer_version": self.normalizer_version,
            "n_pairs_in": self.n_pairs_in,
            "n_pairs_eligible": self.n_pairs_eligible,
            "n_pairs_selected": self.n_pairs_selected,
            "n_items": self.n_items,
            "pair_dropped": dict(sorted(self.pair_dropped.items())),
            "item_dropped": dict(sorted(self.item_dropped.items())),
            "by_region": [
                {
                    "region": r.region,
                    "n_eligible": r.n_eligible,
                    "n_selected": r.n_selected,
                    "n_items": r.n_items,
                    "n_speakers": r.n_speakers,
                }
                for r in self.by_region
            ],
            "n_alternatives": self.n_alternatives,
            "chance": self.chance,
            "seed": self.seed,
            "min_word_letters": self.min_word_letters,
            "min_stem_letters": self.min_stem_letters,
            "min_phonetic_similarity": self.min_phonetic_similarity,
            "min_lexicon_count": self.min_lexicon_count,
            "mean_phonetic_similarity": self.mean_phonetic_similarity,
            "length_cue": self.length_cue.to_dict(),
            "n_cache_hits": self.n_cache_hits,
        }


@dataclass(frozen=True)
class ConfusionAttempt:
    """Trilha de uma chamada ao gerador, para auditoria da pergunta escrita."""

    window_id: str
    speaker_code: str
    ref_index: int
    reference: str
    hypothesis: str
    prompt: str
    raw_text: str
    question: str
    drop_reason: str
    error: str = ""


def _attempt_recorder(attempts: list[ConfusionAttempt], pair: ConfusionPair) -> Callable[..., None]:
    """Fecha sobre o par ATUAL e acrescenta uma tentativa à trilha.

    Função de fábrica (e não closure escrita dentro do laço) porque um closure
    sobre a variável de laço captura a variável, não o valor: ele registraria o
    último par em todas as linhas se a chamada fosse diferida.
    """

    def record(prompt: str, raw: str, question: str, reason: str, error: str = "") -> None:
        attempts.append(
            ConfusionAttempt(
                window_id=pair.window_id,
                speaker_code=pair.speaker_code,
                ref_index=pair.ref_index,
                reference=pair.reference,
                hypothesis=pair.hypothesis,
                prompt=prompt,
                raw_text=raw,
                question=question,
                drop_reason=reason,
                error=error,
            )
        )

    return record


@dataclass(frozen=True)
class ConfusionOutcome:
    """Saída completa: itens, as duas trilhas de exclusão, chamadas e sumário."""

    items: tuple[Item, ...]
    pair_ledger: ExclusionLedger
    item_ledger: ExclusionLedger
    attempts: tuple[ConfusionAttempt, ...]
    summary: ConfusionSummary
    pairs: tuple[ConfusionPair, ...]


def build_confusion_items(
    pairs: Sequence[ConfusionPair],
    *,
    model: TextQA,
    config: ConfusionConfig,
    windows: Mapping[str, Window],
    hypotheses: Mapping[str, str],
    pair_ledger: ExclusionLedger,
    eligible_by_region: Mapping[str, int] | None = None,
    selected_by_region: Mapping[str, int] | None = None,
    cache: GenerationCache | None = None,
    version: str = NORMALIZER_VERSION,
) -> ConfusionOutcome:
    """Pede a pergunta de cada par ao gerador e monta os itens.

    A trilha de itens fecha por construção: `total_in` é o nº de pares
    SELECIONADOS, e cada par termina em item retido ou em um motivo nomeado.

    A proveniência é conferida ANTES da chamada ao modelo, e não depois: um par
    que não se sustenta no alinhamento não deve custar uma chamada paga.
    """
    ordered = sorted(pairs, key=lambda p: p.sort_key)
    eligible_counts = dict(eligible_by_region or {})
    selected_counts = dict(selected_by_region or {})
    ledger = ExclusionLedger(unit=ITEM_LEDGER_UNIT, total_in=len(ordered))
    items: list[Item] = []
    attempts: list[ConfusionAttempt] = []

    # Índice do item dentro da janela: a posição do par entre os pares
    # selecionados daquela janela, 1-based. Derivado da ordem canônica, então o
    # `item_id` é estável entre execuções.
    index_in_window: dict[str, int] = {}
    for pair in ordered:
        index_in_window[pair.window_id] = index_in_window.get(pair.window_id, 0) + 1
        index = index_in_window[pair.window_id]
        window = windows[pair.window_id]
        hypothesis_text = hypotheses[pair.window_id]

        record = _attempt_recorder(attempts, pair)

        if not pair_is_grounded(
            pair,
            reference_text=window.reference_text,
            hypothesis_text=hypothesis_text,
            version=version,
        ):
            ledger.drop(DROP_PAIR_NOT_AT_POSITION)
            record("", "", "", DROP_PAIR_NOT_AT_POSITION)
            continue

        reference_norm, _ = normalize_pair(window.reference_text, hypothesis_text, version)
        prompt = render_confusion_question_prompt(
            window_id=pair.window_id,
            marked_transcript=mark_target_word(reference_norm.split(), pair.ref_index),
            max_question_words=config.max_question_words,
        )
        cache_key = GenerationCache.make_key(prompt, model) if cache is not None else ""
        cached = cache.get(cache_key) if cache is not None else None
        if cached is not None:
            result = QAResult(raw_text=cached, model_key=model.spec.key)
        else:
            result = model.answer(prompt)
            if cache is not None and not result.error:
                cache.put(cache_key, result.raw_text, window_id=pair.window_id)

        if result.error:
            ledger.drop(DROP_MODEL_ERROR)
            record(prompt, result.raw_text, "", DROP_MODEL_ERROR, result.error)
            continue
        payloads, envelope_reason = parse_generation_envelope(result.raw_text)
        if envelope_reason is not None:
            ledger.drop(envelope_reason)
            record(prompt, result.raw_text, "", envelope_reason)
            continue
        assert payloads is not None  # garantido por envelope_reason is None
        if not payloads:
            ledger.drop(DROP_MISSING_ITEM)
            record(prompt, result.raw_text, "", DROP_MISSING_ITEM)
            continue
        payload = payloads[0]
        if not isinstance(payload, dict):
            ledger.drop(DROP_BAD_ENVELOPE)
            record(prompt, result.raw_text, "", DROP_BAD_ENVELOPE)
            continue
        raw_question = payload.get("question")
        question = raw_question.strip() if isinstance(raw_question, str) else ""
        reason = validate_question(question, pair=pair, min_stem=config.min_stem_letters)
        if reason is not None:
            ledger.drop(reason)
            record(prompt, result.raw_text, question, reason)
            continue

        item = build_confusion_item(
            pair,
            question=question,
            window=window,
            hypothesis_text=hypothesis_text,
            index=index,
            generator_model=model.spec.model_id,
            config=config,
            version=version,
        )
        # A citação é construída em código, não pelo modelo — mas é conferida
        # igual: uma falha aqui é bug de fatiamento, e bug de fatiamento numa
        # citação viraria proveniência falsa na planilha de revisão.
        #
        # Conferida contra o texto NORMALIZADO, e não contra o cru, porque é dele
        # que a citação é uma fatia. Conferir contra o cru reprovaria citação boa:
        # o normalizador do WER tira marca de hesitação, tira marcação de
        # anotação e escreve número por extenso, então uma fatia que atravesse
        # qualquer dos três não ocorre no texto cru.
        reference_norm_final, hypothesis_norm_final = normalize_pair(
            window.reference_text, hypothesis_text, version
        )
        quotes_ok = all(
            quote_is_grounded(
                alt.source_quote or "",
                reference_norm_final if alt.is_correct else hypothesis_norm_final,
                min_words=config.quote_context_words,
            )
            for alt in item.alternatives
        )
        if not quotes_ok:
            ledger.drop(DROP_QUOTE_NOT_IN_WINDOW)
            record(prompt, result.raw_text, question, DROP_QUOTE_NOT_IN_WINDOW)
            continue

        items.append(item)
        record(prompt, result.raw_text, question, "")

    items.sort(key=lambda it: it.item_id)
    ledger.kept = len(items)
    ledger.assert_balanced()

    regions = {pair.window_id: pair.region for pair in ordered}
    items_by_region: dict[str, int] = {}
    speakers_by_region: dict[str, set[str]] = {}
    for item in items:
        region = regions.get(item.window_id, "desconhecida")
        items_by_region[region] = items_by_region.get(region, 0) + 1
        speakers_by_region.setdefault(region, set()).add(item.speaker_code)
    similarities = [pair.phonetic_similarity for pair in ordered]
    summary = ConfusionSummary(
        generator_model_id=model.spec.model_id,
        generator_version=model.spec.version,
        prompt_version=PROMPT_VERSION,
        normalizer_version=version,
        n_pairs_in=pair_ledger.total_in,
        n_pairs_eligible=pair_ledger.kept + pair_ledger.dropped.get(DROP_OVER_QUOTA, 0),
        n_pairs_selected=len(ordered),
        n_items=len(items),
        pair_dropped=dict(pair_ledger.dropped),
        item_dropped=dict(ledger.dropped),
        by_region=tuple(
            RegionPairStats(
                region=region,
                n_eligible=int(eligible_counts.get(region, 0)),
                n_selected=int(selected_counts.get(region, 0)),
                n_items=items_by_region.get(region, 0),
                n_speakers=len(speakers_by_region.get(region, set())),
            )
            for region in config.regions
        ),
        n_alternatives=config.n_alternatives,
        chance=1.0 / config.n_alternatives if config.n_alternatives else 0.0,
        seed=config.seed,
        min_word_letters=config.min_word_letters,
        min_stem_letters=config.min_stem_letters,
        min_phonetic_similarity=config.min_phonetic_similarity,
        min_lexicon_count=config.min_lexicon_count,
        mean_phonetic_similarity=(sum(similarities) / len(similarities) if similarities else 0.0),
        length_cue=length_cue_stats(
            items,
            region_by_speaker={pair.speaker_code: pair.region for pair in ordered},
            n_alternatives=config.n_alternatives,
        ),
        n_cache_hits=cache.n_hits if cache is not None else 0,
    )
    return ConfusionOutcome(
        items=tuple(items),
        pair_ledger=pair_ledger,
        item_ledger=ledger,
        attempts=tuple(attempts),
        summary=summary,
        pairs=tuple(ordered),
    )
