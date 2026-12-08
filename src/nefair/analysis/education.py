"""Escolaridade como covariável de ajuste da lacuna regional.

Por que isto existe. O campo `education` do CORAA-MUPE é `unknown` para 118 dos
165 falantes elegíveis, e por isso a escolaridade ficou fora das covariáveis do
modelo de regressão. Essa exclusão não é barata: entre os
47 falantes com registro, o desequilíbrio de composição entre as regiões era,
sozinho, suficiente para explicar a lacuna regional de WER inteira — e
`leal2025` publica, neste mesmo corpus, escolaridade com p < 0,01 e região NÃO
significativa. Sem a covariável não há como separar efeito de variedade de
efeito de escolaridade, e qualquer revisor que leia aquele artigo pergunta.

`corpus/schooling.py` recupera a variável da narrativa com protocolo validado
(cobertura final de 151 dos 165 falantes). Este módulo faz o ajuste.

**Por que padronização direta e não só um coeficiente.** A padronização direta
reponderada por estrato é transparente: ela mostra a taxa de cada célula
(estrato × região) e o leitor vê de onde o número saiu. Um coeficiente de
regressão esconde isso atrás da forma funcional. Como a pergunta aqui é "a
lacuna sobrevive quando a composição é igualada?", a célula é a unidade que
responde — e é ela que revelou que a lacuna existe nos DOIS estratos, o que o
coeficiente sozinho não mostraria.

**A direção do viés de medição, que precisa estar declarada.** A variável é
construída e portanto tem erro. Erro de medição numa covariável de ajuste atenua
a correção na direção do nulo: ela SUB-corrige, e a lacuna ajustada sai mais
parecida com a bruta do que deveria. Isso favorece a hipótese do estudo, logo é
a direção perigosa, e a ressalva acompanha todo número ajustado. Pelo
pré-registro (`docs/preregistro_familias_asr.md`, §4, item 3), a
lacuna nas CHAVES DE BUSCA com a escolaridade controlada é desfecho primário; as
demais lacunas padronizadas não estão entre os primários.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nefair.analysis.regression import SpeakerResamples
from nefair.analysis.wer_gap import RATE_FIELDS, _rate_from_totals

# Os dois lados da binária. `none` e `elementary` são o estrato baixo; o resto é
# o alto. A binária existe porque as seis categorias do corpus produzem células
# de tamanho 1 a 4 em várias combinações com região, e célula desse tamanho não
# sustenta reponderação.
NIVEIS_BAIXOS: tuple[str, ...] = ("none", "elementary")
ESTRATO_BAIXO = "baixa"
ESTRATO_ALTO = "alta"
SEM_ESTRATO = "indeterminado"

CONTAGENS: tuple[str, ...] = ("substitutions", "insertions", "deletions", "n_reference_words")


def build_final_education(
    recorded: Mapping[str, str], recovered: Mapping[str, str]
) -> dict[str, tuple[str, str]]:
    """Escolaridade final por falante, com a PROVENIÊNCIA ao lado.

    Devolve `{falante: (nivel, origem)}`, com origem em `registrado` ou
    `recuperado`. O registro do corpus tem precedência sempre: quando ele existe,
    a recuperação não é usada nem para desempatar. Isso mantém os 47 falantes com
    registro como verdade-terreno intacta, que é o que torna a validação do
    protocolo interpretável.
    """
    final: dict[str, tuple[str, str]] = {}
    for codigo in sorted(set(recorded) | set(recovered)):
        registrado = recorded.get(codigo)
        if isinstance(registrado, str) and registrado and registrado != "unknown":
            final[codigo] = (registrado, "registrado")
            continue
        recuperado = recovered.get(codigo)
        if isinstance(recuperado, str) and recuperado and recuperado != SEM_ESTRATO:
            final[codigo] = (recuperado, "recuperado")
    return final


def to_stratum(nivel: str, *, low_levels: Sequence[str] = NIVEIS_BAIXOS) -> str:
    """Colapsa um nível em um dos dois estratos da binária."""
    if nivel == SEM_ESTRATO or not nivel:
        return SEM_ESTRATO
    return ESTRATO_BAIXO if nivel in set(low_levels) else ESTRATO_ALTO


@dataclass(frozen=True)
class StandardizedGap:
    """Lacuna NE−SE antes e depois de igualar a composição por escolaridade."""

    field: str
    crude_pp: float
    standardized_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    frac_positive: float
    weights: dict[str, float]
    cells: dict[str, dict[str, float]]
    n_speakers: dict[str, dict[str, int]]
    n_resamples: int
    n_undefined_resamples: int
    # A mesma lacuna na escala de razão (pré-registro §4: pp e razão NE/SE, das
    # mesmas reamostras). As taxas padronizadas de cada região vêm em %, e o IC
    # da razão é percentílico sobre as mesmas reamostras que dão o IC em pp.
    standardized_ne_pct: float = float("nan")
    standardized_se_pct: float = float("nan")
    ratio: float = float("nan")
    ratio_ci_lo: float = float("nan")
    ratio_ci_hi: float = float("nan")

    @property
    def crosses_zero(self) -> bool:
        return self.ci_lo_pp <= 0.0 <= self.ci_hi_pp

    @property
    def explained_pp(self) -> float:
        """Quanto da lacuna bruta a composição de escolaridade responde por."""
        return self.crude_pp - self.standardized_pp

    def as_row(self) -> dict[str, object]:
        return {
            "field": self.field,
            "crude_pp": self.crude_pp,
            "standardized_pp": self.standardized_pp,
            "explained_pp": self.explained_pp,
            "ci_lo_pp": self.ci_lo_pp,
            "ci_hi_pp": self.ci_hi_pp,
            "crosses_zero": self.crosses_zero,
            "frac_positive": self.frac_positive,
            "weights": self.weights,
            "cells": self.cells,
            "n_speakers": self.n_speakers,
            "n_resamples": self.n_resamples,
            "n_undefined_resamples": self.n_undefined_resamples,
            "standardized_ne_pct": self.standardized_ne_pct,
            "standardized_se_pct": self.standardized_se_pct,
            "ratio": self.ratio,
            "ratio_ci_lo": self.ratio_ci_lo,
            "ratio_ci_hi": self.ratio_ci_hi,
        }


def _pooled(totais: np.ndarray, field: str) -> float:
    s, i, d, n = totais
    if n <= 0:
        return float("nan")
    return float(
        _rate_from_totals(np.array([s]), np.array([i]), np.array([d]), np.array([n]), field)[0]
    )


def standardize_gap(
    frame: pd.DataFrame,
    resamples: SpeakerResamples,
    *,
    field: str = "WER",
    ci_level: float = 0.95,
) -> StandardizedGap:
    """Padronização direta por estrato de escolaridade, com IC de bootstrap.

    `frame` tem uma linha POR FALANTE, com `speaker_code`, `region`, `stratum` e
    as quatro contagens. A unidade de reamostragem é o falante, estratificada por
    região, e `resamples` tem de vir de `make_speaker_resamples` sobre exatamente
    os mesmos falantes — a checagem é feita aqui e falha alto, porque uma
    incompatibilidade silenciosa produziria um IC plausível e errado.

    Os pesos são a distribuição de estratos dos falantes das DUAS regiões juntas:
    padrão externo neutro, o mesmo critério já usado na padronização por idade.

    Reamostra em que uma célula fica vazia tem os pesos RENORMALIZADOS sobre as
    células não vazias, e o número de reamostras em que isso aconteceu vai no
    resultado. A alternativa — descartar a reamostra — enviesaria o IC ao remover
    justamente os sorteios que caem nas regiões pouco povoadas do desenho.
    """
    if field not in RATE_FIELDS:
        raise ValueError(f"campo desconhecido: {field!r}. Use um de {RATE_FIELDS}.")
    if resamples.stratify_by != "region":
        raise ValueError(
            "reamostras têm de ser estratificadas por 'region'; "
            f"recebido {resamples.stratify_by!r}."
        )
    faltando = ({"speaker_code", "region", "stratum", *CONTAGENS}) - set(frame.columns)
    if faltando:
        raise ValueError(f"frame sem coluna(s) {sorted(faltando)}")
    if frame["speaker_code"].duplicated().any():
        raise ValueError("frame tem mais de uma linha para o mesmo falante")
    if set(frame["speaker_code"]) != set(resamples.speaker_codes):
        raise ValueError("falantes do frame e das reamostras não coincidem")

    ordem = {c: i for i, c in enumerate(resamples.speaker_codes)}
    base = frame.assign(_pos=frame["speaker_code"].map(ordem)).sort_values("_pos")
    totais = base[list(CONTAGENS)].to_numpy(dtype=np.int64).T  # (4, J)
    estrato = base["stratum"].to_numpy()
    regiao = base["region"].to_numpy()

    estratos = tuple(sorted(set(estrato)))
    pesos = {st: float((estrato == st).mean()) for st in estratos}
    celulas = {
        st: {
            rg: 100.0 * _pooled(totais[:, (estrato == st) & (regiao == rg)].sum(axis=1), field)
            for rg in ("NE", "SE")
        }
        for st in estratos
    }
    n_falantes = {
        st: {rg: int(((estrato == st) & (regiao == rg)).sum()) for rg in ("NE", "SE")}
        for st in estratos
    }

    def taxas(indices: np.ndarray) -> tuple[float, float]:
        """Taxas padronizadas (NE, SE) de UMA amostra de posições de falante."""
        est, reg = estrato[indices], regiao[indices]
        por_regiao: dict[str, float] = {}
        for rg in ("NE", "SE"):
            acumulado = peso_valido = 0.0
            for st in estratos:
                sel = (est == st) & (reg == rg)
                if not sel.any():
                    continue
                taxa = _pooled(totais[:, indices[sel]].sum(axis=1), field)
                if not np.isfinite(taxa):
                    continue
                acumulado += pesos[st] * taxa
                peso_valido += pesos[st]
            por_regiao[rg] = acumulado / peso_valido if peso_valido else float("nan")
        return por_regiao["NE"], por_regiao["SE"]

    def lacuna(par: tuple[float, float]) -> float:
        return 100.0 * (par[0] - par[1])

    todos = np.arange(len(base))
    bruta = 100.0 * (
        _pooled(totais[:, regiao == "NE"].sum(axis=1), field)
        - _pooled(totais[:, regiao == "SE"].sum(axis=1), field)
    )
    par_observado = taxas(todos)
    observada = lacuna(par_observado)

    pares = [taxas(resamples.draws[b]) for b in range(resamples.n_resamples)]
    difs = np.array([lacuna(par) for par in pares])
    validas = difs[np.isfinite(difs)]
    cauda = (1.0 - ci_level) / 2.0
    # Razão NE/SE das taxas padronizadas, nas MESMAS reamostras. Reamostra com a
    # taxa do SE em zero não tem razão definida e fica fora só do IC da razão.
    ne_rep = np.array([par[0] for par in pares])
    se_rep = np.array([par[1] for par in pares])
    com_razao = np.isfinite(ne_rep) & np.isfinite(se_rep) & (se_rep > 0)
    razoes = ne_rep[com_razao] / se_rep[com_razao]
    razao_observada = (
        par_observado[0] / par_observado[1]
        if np.isfinite(par_observado[1]) and par_observado[1] > 0
        else float("nan")
    )
    return StandardizedGap(
        field=field,
        crude_pp=bruta,
        standardized_pp=observada,
        ci_lo_pp=float(np.quantile(validas, cauda)),
        ci_hi_pp=float(np.quantile(validas, 1.0 - cauda)),
        frac_positive=float((validas > 0).mean()),
        weights=pesos,
        cells=celulas,
        n_speakers=n_falantes,
        n_resamples=int(len(validas)),
        n_undefined_resamples=int(len(difs) - len(validas)),
        standardized_ne_pct=100.0 * par_observado[0],
        standardized_se_pct=100.0 * par_observado[1],
        ratio=float(razao_observada),
        ratio_ci_lo=float(np.quantile(razoes, cauda)) if len(razoes) else float("nan"),
        ratio_ci_hi=float(np.quantile(razoes, 1.0 - cauda)) if len(razoes) else float("nan"),
    )
