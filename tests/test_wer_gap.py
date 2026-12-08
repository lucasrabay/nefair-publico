"""`analysis/wer_gap`: a extração de `region_rate_replicates` não mudou nenhum bit.

`gap_with_ci` produz os ICs publicados no capítulo (`outputs/wer_regional_v1.json`).
O miolo dela foi movido para `region_rate_replicates`, para que a
comparação entre sistemas de ASR use as mesmas reamostras. O teste que importa é o
primeiro: a versão nova tem de devolver EXATAMENTE o que a cópia congelada da
versão antiga devolve, em todos os campos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nefair.analysis.regression import make_speaker_resamples
from nefair.analysis.wer_gap import (
    RATE_FIELDS,
    _rate_from_totals,
    _speaker_totals,
    gap_with_ci,
    pooled_rates,
    region_rate_replicates,
)
from nefair.schema import WerRecord


def _gap_antigo(records, region_of, resamples, *, field="WER", ci_level=0.95):
    """Cópia congelada de `gap_with_ci` como estava antes da extração."""
    totals = _speaker_totals(records, resamples.speaker_codes)
    stratum = np.array(resamples.stratum_of)
    drawn_stratum = stratum[resamples.draws]
    masks = {region: (drawn_stratum == region) for region in ("NE", "SE")}
    per_region = {}
    for region, mask in masks.items():
        s, i, d, n = (array[resamples.draws] * mask for array in totals)
        per_region[region] = _rate_from_totals(
            s.sum(axis=1), i.sum(axis=1), d.sum(axis=1), n.sum(axis=1), field
        )
    gaps = 100.0 * (per_region["NE"] - per_region["SE"])
    observed = {
        region: pooled_rates([r for r in records if region_of[r.speaker_code] == region])
        for region in ("NE", "SE")
    }
    tail = (1.0 - ci_level) / 2.0
    return (
        observed["NE"].value_of(field),
        observed["SE"].value_of(field),
        100.0 * (observed["NE"].value_of(field) - observed["SE"].value_of(field)),
        float(np.quantile(gaps, tail, method="linear")),
        float(np.quantile(gaps, 1.0 - tail, method="linear")),
        float((gaps > 0).mean()),
    )


@pytest.fixture
def dados():
    rng = np.random.default_rng(7)
    registros, regiao_de = [], {}
    for regiao, n_falantes, base in (("NE", 9, 0.13), ("SE", 31, 0.10)):
        for k in range(n_falantes):
            falante = f"{regiao}{k:02d}"
            regiao_de[falante] = regiao
            for j in range(int(rng.integers(3, 8))):
                n = int(rng.integers(40, 160))
                registros.append(
                    WerRecord(
                        window_id=f"{falante}__w{j:02d}",
                        speaker_code=falante,
                        model_key="teste",
                        substitutions=int(rng.binomial(n, base * 0.4)),
                        insertions=int(rng.binomial(n, base * 0.15)),
                        deletions=int(rng.binomial(n, base * 0.45)),
                        n_reference_words=n,
                        normalizer_version="v1",
                    )
                )
    frame = pd.DataFrame(
        {"speaker_code": list(regiao_de), "region": [regiao_de[s] for s in regiao_de]}
    )
    reamostras = make_speaker_resamples(frame, n_resamples=500, seed=20261026)
    return registros, regiao_de, reamostras


@pytest.mark.parametrize("campo", RATE_FIELDS)
def test_gap_with_ci_identico_a_copia_congelada(dados, campo):
    registros, regiao_de, reamostras = dados
    novo = gap_with_ci(registros, regiao_de, reamostras, field=campo)
    antigo = _gap_antigo(registros, regiao_de, reamostras, field=campo)
    assert (
        novo.ne,
        novo.se,
        novo.gap_pp,
        novo.ci_lo_pp,
        novo.ci_hi_pp,
        novo.frac_positive,
    ) == antigo


def test_replicas_tem_uma_taxa_por_reamostra_e_regiao(dados):
    registros, _, reamostras = dados
    replicas = region_rate_replicates(registros, reamostras, field="S")
    assert set(replicas) == {"NE", "SE"}
    assert replicas["NE"].shape == replicas["SE"].shape == (reamostras.n_resamples,)


def test_mesmas_reamostras_dao_diferenca_pareada_nula_para_o_mesmo_sistema(dados):
    registros, _, reamostras = dados
    a = region_rate_replicates(registros, reamostras)
    b = region_rate_replicates(registros, reamostras)
    assert np.array_equal(a["NE"] - a["SE"], b["NE"] - b["SE"])


def test_replicas_validam_campo_e_estratificacao(dados):
    registros, _, reamostras = dados
    with pytest.raises(ValueError, match="campo desconhecido"):
        region_rate_replicates(registros, reamostras, field="XYZ")
