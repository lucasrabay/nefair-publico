"""Testes da recuperação de escolaridade a partir da narrativa — offline.

O que este módulo pode errar em silêncio não é o cálculo, é o **recorte**. Três
invariantes carregam a validade da variável construída, e duas delas já falharam
de verdade uma vez:

- **Cegamento para região.** `extract_passages` devolve só texto. Se vazasse
  `birth_state` ou `speaker_code`, o leitor poderia usar pista regional para
  adivinhar escolaridade, e o confundidor entraria embutido na própria variável
  que deveria controlá-lo.
- **Truncagem uniforme, não pelo começo.** Esta é a regressão que reprovou a
  primeira validação do protocolo: história de vida é contada em ordem
  cronológica, então ficar com os PRIMEIROS trechos sobre escola é ficar só com
  a infância. Em 28 de 31 falantes que estouravam o teto a menção de faculdade
  caía fora, e o leitor classificava para baixo quem tinha nível superior.
- **Indeterminado não é acerto nem erro.** `avaliar` tira os indeterminados do
  numerador E do denominador; contá-los como erro puniria exatamente a
  honestidade que o protocolo pede ao leitor.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from nefair.corpus.schooling import (
    INDETERMINADO,
    Codificacao,
    avaliar,
    extract_passages,
    parse_resposta,
    render_prompt,
)

_MAPA = {"none": ["nao estudei"], "elementary": ["primario"], "college": ["faculdade"]}


def _frame(textos: list[str], codigo: str = "NE_01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "speaker_code": [codigo] * len(textos),
            "normalized_text": textos,
            "audio_name": ["ent01"] * len(textos),
            "start_time": [float(i) for i in range(len(textos))],
            "birth_state": ["Bahia"] * len(textos),
        }
    )


def test_passages_never_leak_metadata():
    """O cegamento é estrutural: só sai texto, nunca região nem código."""
    frame = _frame(["eu estudei no primario", "e depois parei"])
    saida = extract_passages(frame, ["NE_01"])
    assert list(saida) == ["NE_01"]
    assert all(isinstance(t, str) for t in saida["NE_01"])
    assert not any("Bahia" in t for t in saida["NE_01"])


def test_passages_keep_the_neighbourhood_of_a_match():
    """A atribuição depende do entorno: sem contexto, não se sabe de quem é."""
    textos = ["abre", "minha filha", "fez faculdade", "fecha", "longe", "mais longe"]
    saida = extract_passages(frame := _frame(textos), ["NE_01"], context_segments=1)
    assert saida["NE_01"] == ["minha filha", "fez faculdade", "fecha"]
    assert len(frame) == 6  # o frame de entrada não é mutado


def test_truncation_spans_the_interview_instead_of_taking_the_head():
    """A regressão que reprovou a primeira validação.

    Com 10 menções em ordem cronológica e teto de 3, o recorte tem de alcançar o
    fim da entrevista. Ficar com as três primeiras seria ficar só com a infância.
    """
    textos = [f"estudei {i}" for i in range(10)]
    saida = extract_passages(_frame(textos), ["NE_01"], context_segments=0, max_segments=3)
    assert len(saida["NE_01"]) == 3
    assert saida["NE_01"][-1] != "estudei 2", "truncou pelo começo"
    assert saida["NE_01"][-1] == "estudei 9"


def test_speaker_without_any_marker_yields_an_empty_list():
    """Ausência de marcador é dado contado a montante, não exceção."""
    assert extract_passages(_frame(["bom dia", "tudo bem"]), ["NE_01"]) == {"NE_01": []}


def test_passages_refuse_a_frame_missing_a_column():
    frame = _frame(["estudei"]).drop(columns=["start_time"])
    with pytest.raises(ValueError, match="start_time"):
        extract_passages(frame, ["NE_01"])


def test_prompt_is_pure():
    """Mesma entrada ⇒ mesma string, porque ela entra na chave de cache."""
    assert render_prompt(["a", "b"], _MAPA) == render_prompt(["a", "b"], _MAPA)
    assert render_prompt(["a"], _MAPA) != render_prompt(["b"], _MAPA)


def test_prompt_states_the_attribution_problem_and_the_ambiguous_terms():
    texto = render_prompt(["x"], _MAPA)
    assert "indeterminado" in texto
    for termo in ("ginásio", "magistério", "supletivo"):
        assert termo in texto, f"o prompt não avisa sobre {termo}"


def test_parse_reads_a_well_formed_answer():
    cod = parse_resposta(
        json.dumps(
            {
                "nivel": "college",
                "declarado": True,
                "citacao": "eu fiz faculdade de direito",
                "frase_bruta": "faculdade",
                "confianca": "alta",
            }
        )
    )
    assert (cod.nivel, cod.declarado, cod.confianca) == ("college", True, "alta")
    assert cod.e_baixa is False


def test_parse_tolerates_prose_around_the_object():
    cod = parse_resposta(
        'Claro!\n{"nivel": "indeterminado", "declarado": false, '
        '"citacao": "", "frase_bruta": "", "confianca": "baixa"}\nEspero ajudar.'
    )
    assert cod.nivel == INDETERMINADO
    assert cod.e_baixa is None


@pytest.mark.parametrize(
    "payload",
    [
        '{"nivel": "college", "declarado": true, "citacao": "x"}',  # falta campo
        '{"nivel": "superior", "declarado": true, "citacao": "x", '
        '"frase_bruta": "", "confianca": "alta"}',  # nível fora da tabela
        '{"nivel": "college", "declarado": true, "citacao": "", '
        '"frase_bruta": "", "confianca": "alta"}',  # nível sem citação de apoio
        '{"nivel": "college", "declarado": true, "citacao": "x", '
        '"frase_bruta": "", "confianca": "certeza"}',  # confiança fora do vocabulário
        "sem json nenhum",
    ],
)
def test_parse_refuses_anything_off_contract(payload):
    """Imputar um default aqui viraria ajuste silenciosamente errado da lacuna."""
    with pytest.raises(ValueError):
        parse_resposta(payload)


def _cod(nivel: str) -> Codificacao:
    vazio = nivel == INDETERMINADO
    return Codificacao(
        nivel=nivel,
        declarado=True,
        citacao="" if vazio else "trecho",
        frase_bruta="",
        confianca="alta",
    )


def test_indeterminate_is_neither_hit_nor_miss():
    """Sai do numerador e do denominador: é ausência de medida, não erro."""
    conc = avaliar(
        {"a": _cod("college"), "b": _cod(INDETERMINADO)},
        {"a": "college", "b": "elementary"},
        {"a": "NE", "b": "NE"},
    )
    assert conc.n == 2
    assert conc.n_indeterminado == 1
    assert conc.acerto_binario == 1.0  # só `a` entra na taxa
    assert conc.frac_indeterminado == 0.5


def test_binary_agreement_collapses_the_six_levels():
    """`none` e `elementary` são o mesmo lado: trocar um pelo outro não é erro binário."""
    conc = avaliar({"a": _cod("none")}, {"a": "elementary"}, {"a": "SE"})
    assert conc.acerto_exato == 0.0
    assert conc.acerto_binario == 1.0


def test_regional_agreement_gap_is_reported():
    """O critério que, se esquecido, deixa passar uma variável diferencialmente ruidosa."""
    conc = avaliar(
        {"a": _cod("college"), "b": _cod("college")},
        {"a": "college", "b": "elementary"},
        {"a": "NE", "b": "SE"},
    )
    assert conc.acerto_binario_por_regiao == {"NE": 1.0, "SE": 0.0}
    assert conc.lacuna_regional == 1.0


def test_speakers_without_recorded_education_are_ignored_in_the_evaluation():
    """`unknown` não é verdade-terreno e não pode entrar na validação."""
    conc = avaliar({"a": _cod("college")}, {"a": "unknown"}, {"a": "NE"})
    assert conc.n == 0
