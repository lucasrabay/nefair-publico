"""Testes do mecanismo `mcq-v4`: o distrator é o que o ASR escreveu.

Três coisas precisam ser verdade para que estes itens signifiquem o que se
afirma deles, e cada uma tem seu grupo aqui:

1. **A seleção de pares rejeita o que não muda o sentido.** `treinado` →
   `treinada` são a mesma resposta em duas formas; `catorze` → `quatorze` é a
   mesma palavra em duas grafias; `blusinha` → `brusinha` tem um não-palavra do
   lado errado e quem sabe português elimina sem ouvir; `dessas` → `forma` não é
   confusão acústica, é artefato de alinhamento — e um distrator desses é o
   não-sequitur que derrubava os itens da `mcq-v1`. Os testes afirmam o
   MOTIVO literal de cada rejeição, porque a distribuição dos motivos é ela mesma
   um dado sobre o inventário de erros.
2. **A proveniência do distrator continua provando algo verificável.** No
   mecanismo v1/v3 era "este distrator veio da janela w06", provado por citação
   literal de w06. Aqui é `(window_id, ref_index)` da PRÓPRIA janela, provado
   recalculando o alinhamento referência × hipótese: se o par não aparece naquela
   posição, o item não existe.
3. **Nada se perde no round-trip.** A citação que sustenta a proveniência tem de
   sobreviver a `write_jsonl` → `item_from_dict`, senão ela existe no disco e não
   chega à planilha que o revisor humano usa para conferi-la.

Tudo offline: o gerador é `FakeTextQA`, e a config é a do repositório
(`configs/items.yaml`) — o que se testa aqui é o que vai rodar.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from nefair.config import ConfusionConfig, load_items_config
from nefair.items.confusion import (
    DROP_ALREADY_CLASSIFIED,
    DROP_GRAMMATICAL_WORD,
    DROP_HYPOTHESIS_IN_WINDOW,
    DROP_HYPOTHESIS_REPEATED,
    DROP_INFLECTION,
    DROP_LIKELY_TRUNCATION,
    DROP_NOT_SUBSTITUTION,
    DROP_OVER_QUOTA,
    DROP_REFERENCE_REPEATED,
    DROP_SAME_SPOKEN_FORM,
    DROP_SHORT_WORD,
    DROP_TOO_DISSIMILAR,
    DROP_UNATTESTED_WORD,
    PAIR_DROP_REASONS,
    ConfusionPair,
    PairRow,
    build_confusion_item,
    build_confusion_items,
    build_lexicon,
    is_inflection_of_same_stem,
    is_likely_truncation,
    pair_is_grounded,
    phonetic_similarity,
    quote_around,
    select_confusion_pairs,
    spoken_form,
    validate_question,
)
from nefair.items.filter import chance_pass_probability
from nefair.items.generate import (
    DROP_EMPTY_QUESTION,
    DROP_MODEL_ERROR,
    DROP_NOT_JSON,
    DROP_PAIR_NOT_AT_POSITION,
    DROP_QUESTION_GIVES_THE_ANSWER,
    GenerationCache,
    item_from_dict,
)
from nefair.models.base import FakeTextQA, QAResult, fake_spec
from nefair.models.prompts import PROMPT_VERSION, mark_target_word
from nefair.schema import ExclusionLedger, Window, read_jsonl, write_jsonl

CONFIG_PATH = "configs/items.yaml"

# Janela sintética cuja referência e cuja hipótese diferem em UMA palavra, na
# posição 4: a referência diz `insuportável`, o ASR escreveu `suportava`. Montada
# à mão para que o teste não dependa do inventário de pares.
REFERENCE_TEXT = "naquele tempo o calor era insuportavel e a gente dormia na varanda de casa"
HYPOTHESIS_TEXT = "naquele tempo o calor era suportava e a gente dormia na varanda de casa"
TARGET_INDEX = 5


@pytest.fixture(scope="module")
def config() -> ConfusionConfig:
    """Config real do repositório: duas alternativas, pisos declarados."""
    return load_items_config(CONFIG_PATH).confusion


def make_window(speaker_code: str, index: int, *, region: str = "NE", text: str = "") -> Window:
    return Window(
        window_id=Window.make_id(speaker_code, index),
        speaker_code=speaker_code,
        audio_name=f"{speaker_code}_audio",
        split="train",
        region=region,
        age=34,
        segment_file_paths=(f"train/{speaker_code}/{index:02d}.wav",),
        start_time=float(index * 40),
        end_time=float(index * 40 + 40),
        duration_s=40.0,
        n_segments=8,
        reference_text=text or REFERENCE_TEXT,
        position_index=index - 1,
        n_candidates_for_speaker=4,
    )


def make_row(
    *,
    speaker_code: str = "NE_A",
    index: int = 1,
    region: str = "NE",
    reference: str = "insuportavel",
    hypothesis: str = "suportava",
    ref_index: int = TARGET_INDEX,
    kind: str = "substitute",
    category: str = "nao_classificado",
) -> PairRow:
    return PairRow(
        window_id=Window.make_id(speaker_code, index),
        speaker_code=speaker_code,
        region=region,
        kind=kind,
        reference=reference,
        hypothesis=hypothesis,
        ref_index=ref_index,
        category=category,
    )


# Léxico de atestação com folga para as duas palavras do par-exemplo: a
# atestação é critério PRÓPRIO e tem teste PRÓPRIO, então ela não deve derrubar
# os casos que testam outros critérios.
LEXICON = {"insuportavel": 50, "suportava": 50}


def _select(rows, config, *, windows=None, hypotheses=None, lexicon=None):
    window = make_window("NE_A", 1)
    return select_confusion_pairs(
        rows,
        config=config,
        windows=windows if windows is not None else {window.window_id: window},
        hypotheses=(hypotheses if hypotheses is not None else {window.window_id: HYPOTHESIS_TEXT}),
        lexicon=LEXICON if lexicon is None else lexicon,
    )


# =========================================================================== #
# Seleção de pares — cada critério com seu motivo literal
# =========================================================================== #
def test_the_example_pair_of_the_dissertation_is_selected(config):
    """Caso-base: sem ele, um teste de rejeição não prova nada (tudo cairia)."""
    outcome = _select([make_row()], config)
    assert len(outcome.pairs) == 1
    pair = outcome.pairs[0]
    assert (pair.reference, pair.hypothesis) == ("insuportavel", "suportava")
    assert pair.ref_index == TARGET_INDEX
    assert outcome.ledger.dropped == {}
    assert pair.phonetic_similarity >= config.min_phonetic_similarity


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (make_row(kind="insert", reference="", hypothesis="nao"), DROP_NOT_SUBSTITUTION),
        (make_row(category="reducao_falada"), DROP_ALREADY_CLASSIFIED),
        (make_row(reference="sei", hypothesis="seu"), DROP_SHORT_WORD),
        (make_row(reference="isso", hypothesis="esse"), DROP_GRAMMATICAL_WORD),
        (make_row(reference="treinado", hypothesis="treinada"), DROP_INFLECTION),
        (make_row(reference="catorze", hypothesis="quatorze"), DROP_SAME_SPOKEN_FORM),
        (make_row(reference="dessas", hypothesis="forma"), DROP_TOO_DISSIMILAR),
    ],
)
def test_each_rejected_pair_has_its_own_named_reason(config, row, reason):
    """O motivo é afirmado LITERALMENTE: "caiu em algum critério" não diagnostica.

    Cada linha aqui é um fenômeno diferente do inventário de erros, e os quatro
    primeiros produziriam itens defeituosos de quatro maneiras diferentes:
    alinhamento sem par, artefato de grafia já classificado, palavra curta demais
    para responder qualquer coisa, e palavra gramatical como resposta.
    """
    outcome = _select([row], config)
    assert outcome.pairs == ()
    assert outcome.ledger.dropped == {reason: 1}


def test_a_hypothesis_the_speaker_did_say_elsewhere_is_refused(config):
    """Se o distrator foi dito na janela, as DUAS alternativas são verdadeiras.

    O item perderia a resposta única — e o modelo que lê a transcrição acertaria
    ou erraria por sorte, não por ter entendido a fala.
    """
    window = make_window("NE_A", 1, text="naquele tempo o calor era insuportavel e suportava")
    outcome = _select(
        [make_row()],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: HYPOTHESIS_TEXT},
    )
    assert outcome.ledger.dropped == {DROP_HYPOTHESIS_IN_WINDOW: 1}


def test_a_reference_word_said_twice_is_refused(config):
    """A pergunta aponta para UMA posição; com duas ocorrências não há como."""
    doubled = "o calor era insuportavel e depois era insuportavel de novo tambem"
    window = make_window("NE_A", 1, text=doubled)
    outcome = _select(
        [make_row(ref_index=3)],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: doubled.replace("insuportavel", "suportava", 1)},
    )
    assert outcome.ledger.dropped == {DROP_REFERENCE_REPEATED: 1}


def test_a_hypothesis_written_twice_leaves_the_quote_ambiguous(config):
    """A citação do distrator mostra UMA ocorrência; se houver duas, qual?"""
    hypothesis = "naquele tempo o calor era suportava e suportava a gente dormia na varanda"
    window = make_window("NE_A", 1)
    outcome = _select(
        [make_row()],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: hypothesis},
    )
    assert outcome.ledger.dropped == {DROP_HYPOTHESIS_REPEATED: 1}


def test_an_unattested_word_is_refused_because_it_is_eliminable(config):
    """`brusinha` não é palavra: quem sabe português elimina sem ouvir nada.

    É o vazamento que o controle textual mede, de volta em outra roupa, e por
    isso o critério existe — mas com piso em chave nomeada, porque ele tem falso
    negativo (palavra real e rara pode não estar atestada no léxico).
    """
    window = make_window("NE_A", 1, text="ela usava uma blusinha azul naquele dia de festa")
    outcome = _select(
        [make_row(reference="blusinha", hypothesis="brusinha", ref_index=3)],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: "ela usava uma brusinha azul naquele dia de festa"},
        lexicon={"blusinha": 11, "brusinha": 1},
    )
    assert outcome.ledger.dropped == {DROP_UNATTESTED_WORD: 1}


def test_a_spoken_fragment_has_its_own_reason_and_a_higher_floor(config):
    """`trin` → `trinta` é truncamento do falante, não confusão de palavra.

    O CORAA não marca o fragmento (não há hífen nem reticência na
    `normalized_text`), então o que o separa de uma palavra corrente é a
    frequência: o fragmento é raro, `nove` não. A categoria é própria
    para que o relatório não leia disfluência como palavra estranha.
    """
    window = make_window("NE_A", 1, text="eu tinha trin anos quando mudei para a cidade")
    outcome = _select(
        [make_row(reference="trin", hypothesis="trinta", ref_index=2)],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: "eu tinha trinta anos quando mudei para a cidade"},
        lexicon={"trin": 7, "trinta": 1027},
    )
    assert outcome.ledger.dropped == {DROP_LIKELY_TRUNCATION: 1}


def test_a_frequent_word_that_is_a_prefix_survives_the_truncation_floor(config):
    """`nove` → `noventa` é o par que o piso alto existe para NÃO matar.

    Número trocado é a falha semântica descrita por Jung et al. (2026): muda a
    resposta por completo e o WER quase não registra.

    O teste roda contra a config DO REPOSITÓRIO de propósito: a semelhança deste
    par é 0,429, e `min_phonetic_similarity: 0.4` foi escolhido para ela caber.
    Se alguém subir o piso, este teste cai — e é isso que se quer, porque subir o
    piso joga fora a família de confusão de número inteira.
    """
    window = make_window("NE_A", 1, text="eu nasci em mil novecentos e nove numa cidade pequena")
    outcome = _select(
        [make_row(reference="nove", hypothesis="noventa", ref_index=6)],
        config,
        windows={window.window_id: window},
        hypotheses={window.window_id: "eu nasci em mil novecentos e noventa numa cidade pequena"},
        lexicon={"nove": 798, "noventa": 797},
    )
    assert outcome.ledger.dropped == {}
    assert len(outcome.pairs) == 1


def test_the_pair_reasons_are_distinct_snake_case_keys_in_funnel_order():
    """As chaves viram seção de relatório: sem acento, sem maiúscula, sem repetir.

    A ordem é a do FUNIL, não a alfabética: lida de cima para baixo, a trilha de
    exclusão é a sequência de critérios aplicada.
    """
    assert len(PAIR_DROP_REASONS) == len(set(PAIR_DROP_REASONS)) == 15
    assert PAIR_DROP_REASONS[0] == DROP_NOT_SUBSTITUTION
    assert PAIR_DROP_REASONS[-1] == DROP_OVER_QUOTA
    for reason in PAIR_DROP_REASONS:
        assert reason.replace("_", "").isalnum() and reason.islower(), reason


# --------------------------------------------------------------------------- #
# Critérios de forma, isolados
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("treinado", "treinada"),  # gênero
        ("achavam", "achava"),  # pessoa
        ("ficava", "ficavam"),  # número
        ("andava", "andando"),  # exige cortar antes do prefixo comum máximo
        ("fazendo", "fazer"),
        ("marginal", "marginais"),  # plural de -l
        ("facil", "faceis"),  # plural de -il, que não é só l -> is
        ("fiquei", "fico"),  # radical alterna na GRAFIA, não no som
    ],
)
def test_inflection_of_the_same_word_is_recognized(first, second):
    """Par que não muda o sentido produz item sem resposta única."""
    assert is_inflection_of_same_stem(first, second, min_stem=2)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("insuportavel", "suportava"),
        ("nove", "noventa"),
        ("petista", "repetista"),
        ("largo", "lago"),
        ("roupa", "roubo"),
        ("caneca", "caneta"),
    ],
)
def test_a_real_lexical_swap_is_not_taken_for_inflection(first, second):
    """O critério erra para o lado de rejeitar, mas não a ponto de rejeitar tudo."""
    assert not is_inflection_of_same_stem(first, second, min_stem=2)


def test_the_cedilla_is_a_sound_and_not_an_accent():
    """`caiçara`/`caissara` é a MESMA palavra; decompor `ç` fazia dela duas.

    Jogar a cedilha fora como se fosse acento produzia `caikara`, e o par passava
    com 0,86 de semelhança — como se fosse confusão de palavra.
    """
    assert spoken_form("caiçara") == spoken_form("caissara")
    assert spoken_form("baço") != spoken_form("braço")


def test_the_same_spoken_form_means_not_even_the_audio_decides():
    """Duas grafias do mesmo som não dão item: nem um humano ouvindo escolheria."""
    assert spoken_form("catorze") == spoken_form("quatorze")
    assert spoken_form("chique") == spoken_form("xique")
    assert spoken_form("luís") == spoken_form("luiz")
    # A reducao de vogal e so FINAL: `manoel`/`manuel` NAO colapsa, e e residuo
    # declarado (reduzir vogal interna juntaria `mesa` e `missa`, que soam
    # diferente).
    assert spoken_form("manoel") != spoken_form("manuel")


def test_phonetic_similarity_separates_confusion_from_alignment_artifact():
    """É o número que decide se o par é confusão ou artefato de alinhamento."""
    assert phonetic_similarity("largo", "lago") > 0.7
    assert phonetic_similarity("caneca", "caneta") > 0.7
    assert phonetic_similarity("dessas", "forma") < 0.2
    assert phonetic_similarity("abc", "abc") == 1.0


def test_truncation_is_prefix_and_prefixation_is_suffix():
    """A assimetria do português: flexão e derivação no fim, prefixo no começo."""
    assert is_likely_truncation("trin", "trinta")
    assert is_likely_truncation("oiten", "oitenta")
    # Sufixo estrito é prefixação legítima — palavras diferentes de verdade.
    assert not is_likely_truncation("mundo", "imundo")
    assert not is_likely_truncation("petista", "repetista")
    assert not is_likely_truncation("mercado", "supermercado")


def test_the_lexicon_counts_types_with_the_wer_normalizer():
    """O léxico tem de falar a MESMA língua do inventário de pares.

    Se ele contasse tokens crus, `1985` entraria como `1985` e a palavra que o
    inventário vê (`mil novecentos e oitenta e cinco`) nunca estaria atestada.
    """
    lexicon = build_lexicon(["Em 1985, ele falou!", "ele falou de novo"])
    assert lexicon["falou"] == 2
    assert lexicon["oitenta"] == 1
    assert "1985" not in lexicon


# --------------------------------------------------------------------------- #
# Cota: determinística, balanceada e espalhada pelos falantes
# --------------------------------------------------------------------------- #
def _many_rows(n_speakers: int, n_pairs: int, region: str) -> tuple[list, dict, dict]:
    rows, windows, hypotheses = [], {}, {}
    for speaker in range(n_speakers):
        code = f"{region}_{speaker:02d}"
        for index in range(1, n_pairs + 1):
            window = make_window(code, index, region=region)
            windows[window.window_id] = window
            hypotheses[window.window_id] = HYPOTHESIS_TEXT
            rows.append(make_row(speaker_code=code, index=index, region=region))
    return rows, windows, hypotheses


def test_the_quota_is_filled_per_region_and_spread_over_speakers(config):
    """Round-robin: a cota pega um par de cada falante antes de voltar ao primeiro.

    Importa porque o bootstrap da análise reamostra FALANTES: concentrar a cota
    em poucos falantes daria um IC largo por desenho da amostra.
    """
    small = dataclasses.replace(config, n_items_per_region=6)
    rows_ne, windows_ne, hyp_ne = _many_rows(3, 5, "NE")
    rows_se, windows_se, hyp_se = _many_rows(3, 5, "SE")
    outcome = select_confusion_pairs(
        rows_ne + rows_se,
        config=small,
        windows={**windows_ne, **windows_se},
        hypotheses={**hyp_ne, **hyp_se},
        lexicon=LEXICON,
    )
    assert len(outcome.pairs) == 12
    assert dict(outcome.selected_by_region) == {"NE": 6, "SE": 6}
    per_speaker = {}
    for pair in outcome.pairs:
        per_speaker[pair.speaker_code] = per_speaker.get(pair.speaker_code, 0) + 1
    # 6 pares e 3 falantes por região: dois de cada, nunca 5 de um só.
    assert set(per_speaker.values()) == {2}


def test_a_region_short_of_the_quota_is_not_topped_up_by_the_other(config):
    """A comparação NE × SE precisa das duas colunas como o dado as deu.

    Compensar a falta de pares do NE com pares do SE produziria um n total
    bonito e uma comparação que não é a comparação do desenho.
    """
    small = dataclasses.replace(config, n_items_per_region=6)
    rows_ne, windows_ne, hyp_ne = _many_rows(1, 2, "NE")
    rows_se, windows_se, hyp_se = _many_rows(4, 4, "SE")
    outcome = select_confusion_pairs(
        rows_ne + rows_se,
        config=small,
        windows={**windows_ne, **windows_se},
        hypotheses={**hyp_ne, **hyp_se},
        lexicon=LEXICON,
    )
    assert dict(outcome.selected_by_region) == {"NE": 2, "SE": 6}
    assert dict(outcome.eligible_by_region) == {"NE": 2, "SE": 16}


def test_everything_eligible_and_outside_the_quota_is_counted(config):
    """Nada é dropado em silêncio: o par que não entrou na cota tem motivo.

    É o que fecha a trilha: entradas = retidas + descartadas, e `nao_sorteado
    _pela_cota` é a categoria dos pares bons que a cota não alcançou.
    """
    small = dataclasses.replace(config, n_items_per_region=2)
    rows, windows, hypotheses = _many_rows(2, 3, "NE")
    outcome = select_confusion_pairs(
        rows, config=small, windows=windows, hypotheses=hypotheses, lexicon=LEXICON
    )
    outcome.ledger.assert_balanced()
    assert outcome.ledger.kept == 2
    assert outcome.ledger.dropped == {DROP_OVER_QUOTA: 4}


def test_the_selection_is_reproducible_and_seed_dependent(config):
    """Duas execuções, a mesma cota; outra semente, outra cota."""
    small = dataclasses.replace(config, n_items_per_region=4)
    rows, windows, hypotheses = _many_rows(6, 3, "NE")
    args = {"windows": windows, "hypotheses": hypotheses, "lexicon": LEXICON}
    first = select_confusion_pairs(rows, config=small, **args)
    second = select_confusion_pairs(rows, config=small, **args)
    assert [p.sort_key for p in first.pairs] == [p.sort_key for p in second.pairs]
    other = select_confusion_pairs(
        rows, config=dataclasses.replace(small, seed=small.seed + 1), **args
    )
    assert [p.sort_key for p in other.pairs] != [p.sort_key for p in first.pairs]


# =========================================================================== #
# Proveniência: `(window_id, ref_index)` conferido no alinhamento
# =========================================================================== #
def _pair(**overrides) -> ConfusionPair:
    base = {
        "window_id": "NE_A__w01",
        "speaker_code": "NE_A",
        "region": "NE",
        "ref_index": TARGET_INDEX,
        "reference": "insuportavel",
        "hypothesis": "suportava",
        "phonetic_similarity": 0.67,
        "reference_count": 50,
        "hypothesis_count": 50,
    }
    base.update(overrides)
    return ConfusionPair(**base)  # type: ignore[arg-type]


def test_provenance_is_the_pair_recomputed_from_the_two_texts():
    """O que substitui a citação de outra janela da v3.

    A afirmação verificável deixou de ser "veio de w06" e passou a ser "o
    alinhamento desta janela produz este par nesta posição". Ela é recalculada
    dos dois textos, não lida do inventário — então pega a única mentira possível
    aqui, que é o parquet de pares ser de outra execução de ASR.
    """
    assert pair_is_grounded(_pair(), reference_text=REFERENCE_TEXT, hypothesis_text=HYPOTHESIS_TEXT)


@pytest.mark.parametrize(
    "pair",
    [
        _pair(ref_index=TARGET_INDEX + 1),  # posição errada
        _pair(hypothesis="aguentava"),  # o ASR não escreveu isso
        _pair(reference="insuportaveis"),  # a referência não diz isso
    ],
)
def test_a_pair_that_the_alignment_does_not_produce_is_refused(pair):
    assert not pair_is_grounded(
        pair, reference_text=REFERENCE_TEXT, hypothesis_text=HYPOTHESIS_TEXT
    )


def test_the_marked_transcript_points_at_the_position_not_at_the_word():
    """Marcar por posição, e não por busca, é o que torna a marcação correta."""
    tokens = REFERENCE_TEXT.split()
    marked = mark_target_word(tokens, TARGET_INDEX)
    assert "«insuportavel»" in marked
    assert marked.replace("«", "").replace("»", "") == REFERENCE_TEXT
    with pytest.raises(ValueError, match="fora da transcrição"):
        mark_target_word(tokens, len(tokens))


# --------------------------------------------------------------------------- #
# Validação da pergunta
# --------------------------------------------------------------------------- #
def test_a_question_that_contains_the_answer_is_refused():
    """Com alternativas de uma palavra, a pista lexical é crua: a palavra está lá."""
    assert (
        validate_question("O calor insuportavel durou quanto tempo?", pair=_pair(), min_stem=2)
        == DROP_QUESTION_GIVES_THE_ANSWER
    )


def test_a_question_that_contains_an_inflection_of_the_answer_is_refused():
    """ "insuportaveis" entrega "insuportável" do mesmo jeito."""
    assert (
        validate_question("Como eram os dias insuportaveis?", pair=_pair(), min_stem=2)
        == DROP_QUESTION_GIVES_THE_ANSWER
    )


def test_a_question_that_contains_the_distractor_is_also_refused():
    """A pista funciona nas duas direções: ela diria qual NÃO é a resposta."""
    assert (
        validate_question("O que ele suportava naquele tempo?", pair=_pair(), min_stem=2)
        == DROP_QUESTION_GIVES_THE_ANSWER
    )


def test_a_clean_question_passes():
    assert validate_question("Como era o calor naquele tempo?", pair=_pair(), min_stem=2) is None


def test_an_empty_question_is_counted_as_such():
    assert validate_question("   ", pair=_pair(), min_stem=2) == DROP_EMPTY_QUESTION


# =========================================================================== #
# Montagem do item e orquestração
# =========================================================================== #
def _responder(question: str = "Como era o calor naquele tempo?"):
    def respond(_prompt: str) -> str:
        return json.dumps({"items": [{"question": question}]}, ensure_ascii=False)

    return respond


def _model(question: str = "Como era o calor naquele tempo?") -> FakeTextQA:
    return FakeTextQA(
        spec=fake_spec(key="gerador", model_id="fake-gerador"),
        responder=_responder(question),
    )


def _build(config, *, model=None, pairs=None, cache=None):
    window = make_window("NE_A", 1)
    chosen = pairs if pairs is not None else [_pair()]
    ledger = ExclusionLedger(unit="pares", total_in=len(chosen), kept=len(chosen))
    return build_confusion_items(
        chosen,
        model=model or _model(),
        config=config,
        windows={window.window_id: window},
        hypotheses={window.window_id: HYPOTHESIS_TEXT},
        pair_ledger=ledger,
        cache=cache,
    )


def test_the_item_has_the_two_words_as_its_two_alternatives(config):
    """O coração do mecanismo: a correta é a referência, a incorreta é o ASR."""
    outcome = _build(config)
    assert len(outcome.items) == 1
    item = outcome.items[0]
    assert item.n_alternatives == 2
    assert item.prompt_version == PROMPT_VERSION == "mcq-v4"
    texts = {alt.text: alt.is_correct for alt in item.alternatives}
    assert texts == {"insuportavel": True, "suportava": False}
    # As duas declaram a MESMA janela: a proveniência deixou de ser "outra
    # janela" e passou a ser uma posição desta.
    assert {alt.source_window_id for alt in item.alternatives} == {"NE_A__w01"}
    # E cada uma cita o texto de onde veio: a correta, a referência humana; o
    # distrator, a hipótese do ASR.
    quotes = {alt.text: alt.source_quote for alt in item.alternatives}
    assert "insuportavel" in (quotes["insuportavel"] or "")
    assert "suportava" in (quotes["suportava"] or "")
    assert outcome.item_ledger.kept == 1
    assert outcome.item_ledger.dropped == {}


def test_the_canonical_order_of_the_two_alternatives_is_seeded(config):
    """A correta não fica sempre em A: a planilha de revisão mostra esta ordem.

    Um revisor que visse a correta sempre na primeira linha revisaria com essa
    expectativa — e a permutação da execução não o protege, porque ela é outra
    coisa, aplicada depois.
    """
    first = _build(config).items[0]
    other = _build(dataclasses.replace(config, seed=config.seed + 1)).items[0]
    assert first.correct_label in ("A", "B")
    # Mesma entrada, mesma ordem; outra semente, a ordem pode virar — o que não
    # pode é a ordem depender de algo que não seja a semente e o id.
    assert _build(config).items[0].correct_label == first.correct_label
    assert other.correct_label in ("A", "B")


def test_an_ungrounded_pair_never_reaches_the_model(config):
    """Proveniência é conferida ANTES da chamada: par quebrado não custa dinheiro."""
    model = _model()
    outcome = _build(config, model=model, pairs=[_pair(hypothesis="aguentava")])
    assert model.n_calls == 0
    assert outcome.items == ()
    assert outcome.item_ledger.dropped == {DROP_PAIR_NOT_AT_POSITION: 1}


def test_a_question_that_leaks_the_answer_is_counted_not_repaired(config):
    """Nada é consertado em silêncio: o motivo é contado e o item não existe."""
    outcome = _build(config, model=_model("Quanto tempo durou o calor insuportavel?"))
    assert outcome.items == ()
    assert outcome.item_ledger.dropped == {DROP_QUESTION_GIVES_THE_ANSWER: 1}


def test_a_broken_envelope_is_counted_as_such(config):
    bad = FakeTextQA(spec=fake_spec(key="gerador"), responder=lambda _p: "Desculpe, não posso.")
    outcome = _build(config, model=bad)
    assert outcome.item_ledger.dropped == {DROP_NOT_JSON: 1}


def test_a_provider_error_is_counted_as_such(config):
    @dataclasses.dataclass
    class Failing:
        spec: object = dataclasses.field(default_factory=lambda: fake_spec(key="gerador"))
        n_calls: int = 0

        def answer(self, _prompt: str) -> QAResult:
            self.n_calls += 1
            return QAResult(raw_text="", model_key="gerador", error="503 do provedor")

    outcome = _build(config, model=Failing())
    assert outcome.item_ledger.dropped == {DROP_MODEL_ERROR: 1}


def test_the_item_ledger_closes_over_the_selected_pairs(config):
    """Todo par selecionado termina em exatamente uma linha: item ou motivo."""
    pairs = [_pair(), _pair(ref_index=TARGET_INDEX + 1)]
    outcome = _build(config, pairs=pairs)
    outcome.item_ledger.assert_balanced()
    assert outcome.item_ledger.total_in == 2
    assert outcome.item_ledger.kept == 1
    assert outcome.item_ledger.dropped == {DROP_PAIR_NOT_AT_POSITION: 1}


def test_a_cache_hit_does_not_call_the_model(config, tmp_path):
    """Uma segunda execução não cobra de novo pelas mesmas perguntas."""
    path = tmp_path / "cache.jsonl"
    first_model = _model()
    _build(config, model=first_model, cache=GenerationCache.load(path))
    assert first_model.n_calls == 1

    cache = GenerationCache.load(path)
    second_model = _model()
    second = _build(config, model=second_model, cache=cache)
    assert second_model.n_calls == 0
    assert cache.n_hits == 1
    assert second.items[0].question == "Como era o calor naquele tempo?"


def test_the_quote_slice_keeps_the_target_in_the_middle():
    tokens = REFERENCE_TEXT.split()
    assert quote_around(tokens, TARGET_INDEX, context_words=2) == ("calor era insuportavel e a")
    # Perto da borda a fatia encurta em vez de estourar o índice.
    assert quote_around(tokens, 0, context_words=3) == "naquele tempo o calor"


def test_the_summary_reports_the_chance_baseline_of_two_alternatives(config):
    """Com duas alternativas o acaso é 50%, e isso tem de aparecer no relatório.

    É a consequência que o controle textual herda deste mecanismo: o critério `2-de-3` do
    `text_filter` derrubaria metade dos itens VÁLIDOS por azar.
    """
    summary = _build(config).summary
    assert summary.n_alternatives == 2
    assert summary.chance == pytest.approx(0.5)
    assert summary.prompt_version == "mcq-v4"
    assert dict(summary.to_dict()["length_cue"])["n_items"] == 1


# =========================================================================== #
# Round-trip: a citação não pode morrer no disco
# =========================================================================== #
def test_the_source_quote_survives_the_jsonl_round_trip(config, tmp_path):
    """Regressão real.

    `write_jsonl` gravava `source_quote` e `item_from_dict` não o lia, então a
    citação morria no primeiro round-trip e os scripts 04 e 05 — que releem por
    essa função — exportavam a planilha de revisão com `alt_X_source_quote`
    vazio. A proveniência verificável existia no disco e não chegava a quem
    precisava conferi-la.
    """
    original = _build(config).items[0]
    path = tmp_path / "itens.jsonl"
    write_jsonl(path, [original])
    recovered = item_from_dict(next(iter(read_jsonl(path))))
    assert recovered == original
    for alt in recovered.alternatives:
        assert alt.source_quote
    assert [alt.source_quote for alt in recovered.alternatives] == [
        alt.source_quote for alt in original.alternatives
    ]


def test_the_round_trip_also_preserves_a_missing_quote(config, tmp_path):
    """Citação ausente volta como `None`, não como a string "None"."""
    item = dataclasses.replace(
        _build(config).items[0],
        alternatives=tuple(
            dataclasses.replace(alt, source_quote=None)
            for alt in _build(config).items[0].alternatives
        ),
    )
    path = tmp_path / "itens.jsonl"
    write_jsonl(path, [item])
    recovered = item_from_dict(next(iter(read_jsonl(path))))
    assert all(alt.source_quote is None for alt in recovered.alternatives)


def test_build_confusion_item_is_pure(config):
    """Mesma entrada, mesmo item — é o que permite comparar artefatos byte a byte."""
    window = make_window("NE_A", 1)
    args = {
        "question": "Como era o calor naquele tempo?",
        "window": window,
        "hypothesis_text": HYPOTHESIS_TEXT,
        "index": 1,
        "generator_model": "fake-gerador",
        "config": config,
    }
    assert build_confusion_item(_pair(), **args) == build_confusion_item(_pair(), **args)


# =========================================================================== #
# Critério do controle textual sobre estes itens
# =========================================================================== #
def test_the_gate_criterion_restores_a_chance_baseline_comparable_to_the_pilot():
    """`3-de-3` existe porque o acaso mudou, não porque alguém preferiu 3.

    O `2-de-3` do bloco `text_filter` foi escolhido para QUATRO alternativas,
    onde vale 0,156. Herdá-lo sobre duas alternativas valeria 0,500 — o portão
    derrubaria metade dos itens VÁLIDOS por azar, e uma taxa de descarte de 50%
    não distinguiria "o mecanismo falhou" de "o critério está errado". O valor
    do YAML é o que devolve as duas taxas à mesma escala de leitura.
    """
    config = load_items_config(CONFIG_PATH)
    k_gate = config.confusion.text_filter_discard_if_correct_at_least
    n_runs = config.text_filter.n_runs
    n_alt = config.confusion.n_alternatives

    gate = chance_pass_probability(n_runs=n_runs, n_correct_at_least=k_gate, n_alternatives=n_alt)
    inherited = chance_pass_probability(
        n_runs=n_runs,
        n_correct_at_least=config.text_filter.discard_if_correct_at_least,
        n_alternatives=n_alt,
    )
    pilot = chance_pass_probability(n_runs=3, n_correct_at_least=2, n_alternatives=4)

    assert gate == pytest.approx(0.125)
    assert inherited == pytest.approx(0.500)
    # A comparabilidade é o ponto: o acaso do portão fica na vizinhança do acaso
    # do piloto, e não a quatro vezes dele.
    assert abs(gate - pilot) < 0.05
    # Cache próprio: os 120 itens da v1/v3 já vivem no outro arquivo, e uma
    # trilha misturada não seria auditável sozinha.
    assert config.confusion.text_filter_cache_path != config.text_filter.cache_path


def test_an_unreachable_gate_criterion_is_refused_instead_of_discarding_nothing():
    """`k > n_runs` descartaria 0% — o resultado mais convincente possível, sem medir nada.

    A validação é de `ItemsConfig` e não de `ConfusionConfig` porque depende dos
    DOIS blocos: o critério é contado sobre as execuções do `text_filter`.
    """
    config = load_items_config(CONFIG_PATH)
    with pytest.raises(ValueError, match="inalcançável"):
        dataclasses.replace(
            config,
            confusion=dataclasses.replace(
                config.confusion,
                text_filter_discard_if_correct_at_least=config.text_filter.n_runs + 1,
            ),
        )


def test_a_gate_criterion_below_one_is_refused():
    """`k < 1` esvaziaria o conjunto declarando um vazamento que ninguém mediu."""
    config = load_items_config(CONFIG_PATH).confusion
    with pytest.raises(ValueError, match="text_filter_discard_if_correct_at_least"):
        dataclasses.replace(config, text_filter_discard_if_correct_at_least=0)
