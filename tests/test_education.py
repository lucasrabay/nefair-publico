"""Testes do ajuste por escolaridade (análise) — offline, sem corpus.

A aritmética da padronização direta é simples; o que este módulo pode errar em
silêncio é mais sutil, e três coisas carregam o resultado:

- **O registro do corpus tem precedência sobre o recuperado.** Se a recuperação
  pudesse sobrescrever um registro existente, os 47 falantes com `education`
  deixariam de ser verdade-terreno e a validação do protocolo em
  `corpus/schooling.py` perderia o sentido.
- **Os pesos são a distribuição COMBINADA das duas regiões.** Usar a distribuição
  de uma delas não é padronização, é reponderar tudo para o perfil daquela
  região — e aí o número responde outra pergunta sem avisar.
- **Célula vazia numa reamostra renormaliza os pesos**, em vez de derrubar a
  reamostra. Derrubar enviesaria o IC ao remover justamente os sorteios que caem
  nas regiões pouco povoadas do desenho, que são as informativas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nefair.analysis.education import (
    ESTRATO_ALTO,
    ESTRATO_BAIXO,
    SEM_ESTRATO,
    build_final_education,
    standardize_gap,
    to_stratum,
)
from nefair.analysis.regression import make_speaker_resamples


def test_recorded_education_beats_recovered():
    """O registro do corpus é verdade-terreno e não pode ser sobrescrito."""
    final = build_final_education({"a": "college"}, {"a": "elementary"})
    assert final["a"] == ("college", "registrado")


def test_recovery_fills_only_the_unknowns():
    final = build_final_education(
        {"a": "unknown", "b": "", "c": "none"}, {"a": "college", "b": "high", "c": "phd"}
    )
    assert final["a"] == ("college", "recuperado")
    assert final["b"] == ("high", "recuperado")
    assert final["c"] == ("none", "registrado")


def test_speaker_indeterminate_in_both_sources_is_absent():
    """Ausente é ausente: não entra com rótulo inventado."""
    assert build_final_education({"a": "unknown"}, {"a": SEM_ESTRATO}) == {}


@pytest.mark.parametrize(
    ("nivel", "esperado"),
    [
        ("none", ESTRATO_BAIXO),
        ("elementary", ESTRATO_BAIXO),
        ("high", ESTRATO_ALTO),
        ("college", ESTRATO_ALTO),
        ("master", ESTRATO_ALTO),
        ("phd", ESTRATO_ALTO),
        (SEM_ESTRATO, SEM_ESTRATO),
    ],
)
def test_stratum_collapse(nivel, esperado):
    assert to_stratum(nivel) == esperado


def _frame(linhas: list[tuple[str, str, str, int, int]]) -> pd.DataFrame:
    """`(falante, região, estrato, erros_de_substituição, palavras)`."""
    return pd.DataFrame(
        {
            "speaker_code": [x[0] for x in linhas],
            "region": [x[1] for x in linhas],
            "stratum": [x[2] for x in linhas],
            "substitutions": [x[3] for x in linhas],
            "insertions": [0] * len(linhas),
            "deletions": [0] * len(linhas),
            "n_reference_words": [x[4] for x in linhas],
        }
    )


def _reamostras(frame: pd.DataFrame, n: int = 64):
    return make_speaker_resamples(
        frame[["speaker_code", "region"]].drop_duplicates(),
        n_resamples=n,
        seed=20261026,
        stratify_by="region",
    )


def test_standardization_removes_a_gap_that_is_pure_composition():
    """O caso que a padronização existe para resolver.

    Dentro de cada estrato as duas regiões têm taxa IDÊNTICA; a lacuna bruta vem
    só de o NE ter mais falantes no estrato de taxa alta. A padronizada tem de
    ser zero, e a bruta não.
    """
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 20, 100),
            ("ne2", "NE", ESTRATO_BAIXO, 20, 100),
            ("ne3", "NE", ESTRATO_ALTO, 10, 100),
            ("se1", "SE", ESTRATO_BAIXO, 20, 100),
            ("se2", "SE", ESTRATO_ALTO, 10, 100),
            ("se3", "SE", ESTRATO_ALTO, 10, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert g.crude_pp > 3.0
    assert g.standardized_pp == pytest.approx(0.0, abs=1e-9)


def test_standardization_keeps_a_gap_that_lives_inside_both_strata():
    """O caso oposto: composição igual, lacuna real nos dois estratos."""
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 20, 100),
            ("ne2", "NE", ESTRATO_ALTO, 15, 100),
            ("se1", "SE", ESTRATO_BAIXO, 10, 100),
            ("se2", "SE", ESTRATO_ALTO, 5, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert g.standardized_pp == pytest.approx(10.0, abs=1e-9)
    assert g.explained_pp == pytest.approx(0.0, abs=1e-9)


def test_ratio_scale_uses_the_same_standardized_rates():
    """A razão NE/SE sai das mesmas taxas padronizadas que dão a lacuna em pp.

    Pré-registro §4: os desfechos primários são lidos em pp e em razão, das mesmas
    reamostras. Com IC percentílico, o IC em pp exclui zero exatamente quando o da
    razão exclui 1, porque NE − SE > 0 e NE/SE > 1 são o mesmo evento.
    """
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 20, 100),
            ("ne2", "NE", ESTRATO_ALTO, 15, 100),
            ("se1", "SE", ESTRATO_BAIXO, 10, 100),
            ("se2", "SE", ESTRATO_ALTO, 5, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert g.standardized_ne_pct == pytest.approx(17.5, abs=1e-9)
    assert g.standardized_se_pct == pytest.approx(7.5, abs=1e-9)
    assert g.standardized_ne_pct - g.standardized_se_pct == pytest.approx(g.standardized_pp)
    assert g.ratio == pytest.approx(17.5 / 7.5)
    assert g.ratio_ci_lo <= g.ratio_ci_hi
    assert (g.ci_lo_pp > 0) == (g.ratio_ci_lo > 1)
    linha = g.as_row()
    assert linha["ratio"] == g.ratio
    assert (linha["ratio_ci_lo"], linha["ratio_ci_hi"]) == (g.ratio_ci_lo, g.ratio_ci_hi)


def test_weights_come_from_both_regions_combined():
    """Peso de um estrato é a fração dele no conjunto TODO, não numa região."""
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 1, 100),
            ("se1", "SE", ESTRATO_ALTO, 1, 100),
            ("se2", "SE", ESTRATO_ALTO, 1, 100),
            ("se3", "SE", ESTRATO_ALTO, 1, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert g.weights[ESTRATO_BAIXO] == pytest.approx(0.25)
    assert g.weights[ESTRATO_ALTO] == pytest.approx(0.75)


def test_cells_report_the_rate_of_each_stratum_by_region():
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 30, 100),
            ("se1", "SE", ESTRATO_BAIXO, 10, 100),
            ("ne2", "NE", ESTRATO_ALTO, 20, 100),
            ("se2", "SE", ESTRATO_ALTO, 5, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert g.cells[ESTRATO_BAIXO]["NE"] == pytest.approx(30.0)
    assert g.cells[ESTRATO_ALTO]["SE"] == pytest.approx(5.0)
    assert g.n_speakers[ESTRATO_BAIXO] == {"NE": 1, "SE": 1}


def test_resamples_from_other_speakers_are_refused():
    """Incompatibilidade silenciosa produziria um IC plausível e errado."""
    frame = _frame([("ne1", "NE", ESTRATO_BAIXO, 1, 100), ("se1", "SE", ESTRATO_ALTO, 1, 100)])
    outro = _frame([("ne9", "NE", ESTRATO_BAIXO, 1, 100), ("se9", "SE", ESTRATO_ALTO, 1, 100)])
    with pytest.raises(ValueError, match="não coincidem"):
        standardize_gap(frame, _reamostras(outro), field="S")


def test_duplicated_speaker_row_is_refused():
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 1, 100),
            ("ne1", "NE", ESTRATO_ALTO, 1, 100),
            ("se1", "SE", ESTRATO_ALTO, 1, 100),
        ]
    )
    with pytest.raises(ValueError, match="mais de uma linha"):
        standardize_gap(frame, _reamostras(frame), field="S")


def test_unstratified_resamples_are_refused():
    frame = _frame([("ne1", "NE", ESTRATO_BAIXO, 1, 100), ("se1", "SE", ESTRATO_ALTO, 1, 100)])
    cru = make_speaker_resamples(
        frame[["speaker_code", "region"]].drop_duplicates(),
        n_resamples=8,
        seed=1,
        stratify_by=None,
    )
    with pytest.raises(ValueError, match="estratificadas"):
        standardize_gap(frame, cru, field="S")


def test_unknown_field_is_refused():
    frame = _frame([("ne1", "NE", ESTRATO_BAIXO, 1, 100), ("se1", "SE", ESTRATO_ALTO, 1, 100)])
    with pytest.raises(ValueError, match="campo desconhecido"):
        standardize_gap(frame, _reamostras(frame), field="CER")


def test_empty_cell_renormalises_instead_of_dropping_the_resample():
    """Desenho em que um estrato existe em só uma das regiões.

    O NE não tem ninguém no estrato alto. A padronizada tem de sair definida
    (pelos pesos renormalizados sobre as células existentes), e nenhuma reamostra
    pode ser descartada por isso.
    """
    frame = _frame(
        [
            ("ne1", "NE", ESTRATO_BAIXO, 20, 100),
            ("ne2", "NE", ESTRATO_BAIXO, 20, 100),
            ("se1", "SE", ESTRATO_BAIXO, 10, 100),
            ("se2", "SE", ESTRATO_ALTO, 10, 100),
        ]
    )
    g = standardize_gap(frame, _reamostras(frame), field="S")
    assert np.isfinite(g.standardized_pp)
    assert g.n_undefined_resamples == 0
    assert g.n_resamples > 0
