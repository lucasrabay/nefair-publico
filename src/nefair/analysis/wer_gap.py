"""Lacuna de WER entre regiões, com IC por bootstrap de falantes.

Este módulo existe porque a lacuna de WER e a lacuna de acurácia da tarefa de
compreensão são estimandos diferentes que compartilham a mesma máquina de
incerteza. `analysis/regression.py` já constrói as reamostras de falantes
(`make_speaker_resamples`) para o logit `acerto ~ região + idade`; aqui elas são
reusadas para uma quantidade que não é um logit — uma razão de contagens.

**A unidade de reamostragem é o FALANTE, nunca a janela.** Um falante contribui
com até 10 janelas que compartilham voz, sotaque, microfone e estilo de
entrevista. Reamostrar janelas trataria ~10 observações correlacionadas como 10
unidades independentes e produziria um IC estreito demais — a forma mais comum de
significância espúria neste tipo de estudo.

**O bootstrap é estratificado por região.** São 33 falantes do NE e 132 do SE.
Num bootstrap não estratificado o número de falantes do NE por reamostra viraria
variável aleatória; essa variação não é incerteza sobre o efeito, é incerteza
sobre um desenho amostral que na prática é fixo. Estratificar sorteia 33 de 33 e
132 de 132 separadamente.

**A agregação é `pooled`, não `macro`.** `soma(S+I+D)/soma(N)`, a definição da
literatura de ASR. Ver o cabeçalho de `metrics/wer.py` para por que as duas
coexistem no relatório e por que só esta vai ao texto.

Nota de reprodutibilidade: as reamostras vêm de `numpy.random.default_rng`, via
`make_speaker_resamples`. O mesmo bootstrap com `random.Random` da biblioteca
padrão daria estimativas pontuais idênticas — elas não dependem do gerador —, mas
limites de IC diferentes na segunda casa decimal, porque os sorteios diferem.
Ambos seriam bootstraps percentílicos estratificados igualmente corretos; este é o
canônico por ser vetorizado, testado e estável entre máquinas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nefair.analysis.regression import SpeakerResamples
from nefair.schema import WerRecord

# Campos de taxa que este módulo sabe estimar. `WER` é o desfecho; `S`/`I`/`D`
# são a decomposição que mostra QUE TIPO de erro carrega a lacuna; `MER` é a
# taxa de erro de correspondência (match error rate).
RATE_FIELDS: tuple[str, ...] = ("WER", "S", "I", "D", "MER")


@dataclass(frozen=True)
class RateSet:
    """Taxas agregadas (`pooled`) de um conjunto de janelas.

    Todas as taxas têm o mesmo denominador `N` (palavras de referência), com uma
    exceção deliberada: o **MER** divide por `N + I`. A razão é que o WER pode
    passar de 100% — basta o modelo inserir mais palavras do que a referência
    tem — enquanto o MER é limitado a 1 por construção, porque o denominador
    conta as posições do alinhamento e não as palavras da referência. Como
    `hits = N - S - D`, o denominador do MER sai de `N` e `I` sem dado novo:
    `(N - S - D) + S + D + I = N + I`.
    """

    substitution: float
    insertion: float
    deletion: float
    wer: float
    mer: float
    n_reference_words: int
    n_windows: int
    n_speakers: int

    def value_of(self, field: str) -> float:
        match field:
            case "WER":
                return self.wer
            case "S":
                return self.substitution
            case "I":
                return self.insertion
            case "D":
                return self.deletion
            case "MER":
                return self.mer
            case _:
                raise ValueError(f"campo desconhecido: {field!r}. Use um de {RATE_FIELDS}.")


@dataclass(frozen=True)
class GapEstimate:
    """Lacuna NE−SE de uma taxa, em pontos percentuais, com IC percentílico.

    `frac_positive` é a fração de reamostras com lacuna > 0. Ela é reportada ao
    lado do IC porque responde a uma pergunta diferente: o IC diz se zero é
    plausível, e esta fração diz com que frequência o sinal se manteve. Um IC que
    encosta em zero com 97,8% das reamostras positivas conta uma história
    distinta de um que encosta em zero com 52%.
    """

    field: str
    ne: float
    se: float
    gap_pp: float
    ci_lo_pp: float
    ci_hi_pp: float
    frac_positive: float
    n_resamples: int

    @property
    def crosses_zero(self) -> bool:
        return self.ci_lo_pp <= 0.0 <= self.ci_hi_pp

    def as_row(self) -> dict[str, object]:
        return {
            "field": self.field,
            "ne_pct": 100 * self.ne,
            "se_pct": 100 * self.se,
            "gap_pp": self.gap_pp,
            "ci_lo_pp": self.ci_lo_pp,
            "ci_hi_pp": self.ci_hi_pp,
            "crosses_zero": self.crosses_zero,
            "frac_positive": self.frac_positive,
            "n_resamples": self.n_resamples,
        }


def pooled_rates(records: Sequence[WerRecord]) -> RateSet:
    """Taxas `pooled` de um conjunto de `WerRecord`.

    Levanta `ValueError` em conjunto vazio em vez de devolver `nan`: um conjunto
    vazio aqui significa que um filtro a montante removeu tudo, e silenciá-lo com
    `nan` propagaria o erro para dentro de uma tabela de resultados.
    """
    if not records:
        raise ValueError("pooled_rates recebeu conjunto vazio.")
    s = sum(r.substitutions for r in records)
    i = sum(r.insertions for r in records)
    d = sum(r.deletions for r in records)
    n = sum(r.n_reference_words for r in records)
    if n == 0:
        raise ValueError("Soma de palavras de referência é zero; taxas indefinidas.")
    return RateSet(
        substitution=s / n,
        insertion=i / n,
        deletion=d / n,
        wer=(s + i + d) / n,
        mer=(s + i + d) / (n + i),
        n_reference_words=n,
        n_windows=len(records),
        n_speakers=len({r.speaker_code for r in records}),
    )


def _speaker_totals(
    records: Sequence[WerRecord], speaker_codes: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Soma S, I, D e N por falante, na ORDEM canônica de `speaker_codes`.

    A ordem vem de `SpeakerResamples`, cujos `draws` são índices nessa mesma
    tupla. Alinhar aqui é o que permite que o bootstrap seja indexação de matriz
    em vez de busca em dicionário dentro do laço.
    """
    position = {code: j for j, code in enumerate(speaker_codes)}
    j_count = len(speaker_codes)
    s = np.zeros(j_count, dtype=np.int64)
    i = np.zeros(j_count, dtype=np.int64)
    d = np.zeros(j_count, dtype=np.int64)
    n = np.zeros(j_count, dtype=np.int64)
    for record in records:
        j = position.get(record.speaker_code)
        if j is None:
            # Falante fora do conjunto reamostrado: não é descarte silencioso,
            # é erro de montagem — as reamostras e os registros têm de vir do
            # mesmo recorte de falantes.
            raise ValueError(
                f"Falante {record.speaker_code!r} tem registro mas não está nas reamostras."
            )
        s[j] += record.substitutions
        i[j] += record.insertions
        d[j] += record.deletions
        n[j] += record.n_reference_words
    return s, i, d, n


def _rate_from_totals(
    s: np.ndarray, i: np.ndarray, d: np.ndarray, n: np.ndarray, field: str
) -> np.ndarray:
    """Taxa vetorizada a partir de totais já somados por reamostra."""
    match field:
        case "WER":
            return (s + i + d) / n
        case "S":
            return s / n
        case "I":
            return i / n
        case "D":
            return d / n
        case "MER":
            return (s + i + d) / (n + i)
        case _:
            raise ValueError(f"campo desconhecido: {field!r}. Use um de {RATE_FIELDS}.")


def region_rate_replicates(
    records: Sequence[WerRecord],
    resamples: SpeakerResamples,
    *,
    field: str = "WER",
) -> dict[str, np.ndarray]:
    """A taxa `field` de cada região em cada reamostra: `{"NE": (B,), "SE": (B,)}`.

    É o miolo de `gap_with_ci`, exposto para que a comparação ENTRE sistemas de
    ASR possa usar as mesmas reamostras: com o mesmo conjunto de falantes e a mesma
    semente, a reamostra b de um sistema e a reamostra b de outro sorteiam os
    mesmos falantes, e a diferença das lacunas sai pareada. `gap_with_ci` chama
    esta função, então os ICs dos dois caminhos são idênticos até o último bit.

    `resamples` tem de ter sido construído estratificando por região sobre
    exatamente os mesmos falantes que aparecem em `records` — a checagem é feita
    aqui e falha alto, porque uma incompatibilidade silenciosa produziria um IC
    plausível e errado.

    O cálculo é todo indexação de matriz: `draws` é `(B, J)` de índices de
    falante, e as somas por reamostra saem de uma máscara por estrato. Nenhum
    laço em Python sobre as B reamostras.
    """
    if field not in RATE_FIELDS:
        raise ValueError(f"campo desconhecido: {field!r}. Use um de {RATE_FIELDS}.")
    if resamples.stratify_by != "region":
        raise ValueError(
            "gap_with_ci exige reamostras estratificadas por 'region'; "
            f"recebido stratify_by={resamples.stratify_by!r}."
        )
    if set(resamples.strata) != {"NE", "SE"}:
        raise ValueError(f"Estratos esperados {{'NE','SE'}}; recebidos {set(resamples.strata)}.")

    totals = _speaker_totals(records, resamples.speaker_codes)
    stratum = np.array(resamples.stratum_of)
    # Estrato do falante SORTEADO em cada célula — deduzido do índice, não da
    # ordem dos blocos em `draws`, que é detalhe interno de `make_speaker_resamples`.
    drawn_stratum = stratum[resamples.draws]
    masks = {region: (drawn_stratum == region) for region in ("NE", "SE")}

    per_region: dict[str, np.ndarray] = {}
    for region, mask in masks.items():
        s, i, d, n = (array[resamples.draws] * mask for array in totals)
        per_region[region] = _rate_from_totals(
            s.sum(axis=1), i.sum(axis=1), d.sum(axis=1), n.sum(axis=1), field
        )
    return per_region


def gap_with_ci(
    records: Sequence[WerRecord],
    region_of: dict[str, str],
    resamples: SpeakerResamples,
    *,
    field: str = "WER",
    ci_level: float = 0.95,
) -> GapEstimate:
    """Lacuna NE−SE de `field`, em pontos percentuais, com IC percentílico.

    As reamostras vêm de `region_rate_replicates`, que valida `field` e as
    reamostras; ver a docstring dela.
    """
    per_region = region_rate_replicates(records, resamples, field=field)
    gaps = 100.0 * (per_region["NE"] - per_region["SE"])

    observed = {
        region: pooled_rates([r for r in records if region_of[r.speaker_code] == region])
        for region in ("NE", "SE")
    }
    tail = (1.0 - ci_level) / 2.0
    return GapEstimate(
        field=field,
        ne=observed["NE"].value_of(field),
        se=observed["SE"].value_of(field),
        gap_pp=100.0 * (observed["NE"].value_of(field) - observed["SE"].value_of(field)),
        ci_lo_pp=float(np.quantile(gaps, tail, method="linear")),
        ci_hi_pp=float(np.quantile(gaps, 1.0 - tail, method="linear")),
        frac_positive=float((gaps > 0).mean()),
        n_resamples=resamples.n_resamples,
    )
