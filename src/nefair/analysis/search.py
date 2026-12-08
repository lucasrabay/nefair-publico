"""Busca lexical sobre as transcrições: o documento certo é encontrado?

O que está fixado e por quê vive em `docs/preregistro_busca.md`; os parâmetros, em
`configs/search.yaml`. Este módulo é a máquina: um índice BM25, a construção das
consultas A PARTIR DA REFERÊNCIA, a avaliação contra um índice qualquer e a medida
por região com o bootstrap de falantes do resto do estudo.

Três propriedades que o código garante e os testes conferem:

- **A consulta nasce só da referência.** `montar_consultas` não recebe hipótese de
  ASR. O conjunto que ela devolve tem impressão digital (`impressao_digital`), e é
  ela que o `scripts/25` congela e o `scripts/26` confere antes de ler um ASR.
- **No índice da referência o desfecho primário não falha.** Um termo com df ≤ k
  devolve todos os documentos que o contêm entre os k primeiros, por construção.
  Logo toda falha medida num índice de ASR é do ASR.
- **Determinismo.** Toda iteração é em ordem fixa, o desempate do ranqueamento é
  pelo identificador do documento, e a soma das pontuações segue a ordem dos termos.
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nefair.analysis.regression import SpeakerResamples
from nefair.analysis.retrieval_keys import conjunto_de_chaves, limiar_por_massa
from nefair.metrics.normalize import normalize
from nefair.schema import ExclusionLedger

REGIOES = ("NE", "SE")

FORA_ORIGEM_NAO_E_PRIMEIRA = "janela de origem não é a 1ª no índice da referência"
FORA_EMPATE_NO_TOPO = "empate no 1º lugar no índice da referência"


# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConfigBusca:
    versao: str
    quantil_de_massa: float
    guarda: bool
    chaves_sha256: str
    k1: float
    b: float
    tolerancia_de_empate: float
    df_max: int
    top_k: int
    item_conhecido_df: int
    item_conhecido_top_k: tuple[int, ...]
    dois_termos_n: int
    dois_termos_max_por_janela: int
    dois_termos_top_k: tuple[int, ...]
    falante_df_max: int
    falante_top_k: int
    tolerante_df_max: int
    tolerante_top_k: int
    n_documentos: int
    ancora_min: float
    ancora_max: float
    piso_de_falha_agregada: float


def _exigir(bloco: Mapping, chave: str, caminho: Path) -> object:
    if not isinstance(bloco, Mapping) or chave not in bloco:
        raise ValueError(f"{caminho}: chave obrigatória ausente: {chave!r}.")
    return bloco[chave]


def carregar_config(caminho: Path) -> ConfigBusca:
    """Lê `configs/search.yaml`. Chave ausente é erro: não há default escondido."""
    caminho = Path(caminho)
    bruto = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    chaves = _exigir(bruto, "chaves", caminho)
    motor = _exigir(bruto, "motor", caminho)
    primario = _exigir(bruto, "primario", caminho)
    sec = _exigir(bruto, "secundarios", caminho)
    conhecido = _exigir(sec, "item_conhecido", caminho)
    dois = _exigir(sec, "dois_termos", caminho)
    falante = _exigir(sec, "documento_falante", caminho)
    tolerante = _exigir(sec, "analisador_tolerante", caminho)
    portao = _exigir(bruto, "portao", caminho)
    if _exigir(motor, "nome", caminho) != "bm25_okapi":
        raise ValueError(f"{caminho}: motor desconhecido: {motor['nome']!r}.")
    return ConfigBusca(
        versao=str(_exigir(bruto, "versao", caminho)),
        quantil_de_massa=float(_exigir(chaves, "quantil_de_massa", caminho)),
        guarda=bool(_exigir(chaves, "guarda", caminho)),
        chaves_sha256=str(_exigir(chaves, "sha256", caminho)),
        k1=float(_exigir(motor, "k1", caminho)),
        b=float(_exigir(motor, "b", caminho)),
        tolerancia_de_empate=float(_exigir(motor, "tolerancia_de_empate", caminho)),
        df_max=int(_exigir(primario, "df_max", caminho)),
        top_k=int(_exigir(primario, "top_k", caminho)),
        item_conhecido_df=int(_exigir(conhecido, "df", caminho)),
        item_conhecido_top_k=tuple(int(k) for k in _exigir(conhecido, "top_k", caminho)),
        dois_termos_n=int(_exigir(dois, "termos_por_consulta", caminho)),
        dois_termos_max_por_janela=int(_exigir(dois, "max_consultas_por_janela", caminho)),
        dois_termos_top_k=tuple(int(k) for k in _exigir(dois, "top_k", caminho)),
        falante_df_max=int(_exigir(falante, "df_max", caminho)),
        falante_top_k=int(_exigir(falante, "top_k", caminho)),
        tolerante_df_max=int(_exigir(tolerante, "df_max", caminho)),
        tolerante_top_k=int(_exigir(tolerante, "top_k", caminho)),
        n_documentos=int(_exigir(portao, "n_documentos", caminho)),
        ancora_min=float(_exigir(portao, "ancora_min", caminho)),
        ancora_max=float(_exigir(portao, "ancora_max", caminho)),
        piso_de_falha_agregada=float(_exigir(portao, "piso_de_falha_agregada", caminho)),
    )


# --------------------------------------------------------------------------- #
# A referência: janelas, tokens e o conjunto de chaves
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Referencia:
    """As janelas NE/SE em ordem de `window_id`, com a referência em tokens."""

    janelas: pd.DataFrame
    tokens: dict[str, list[str]]
    falante_de: dict[str, str]
    regiao_de_falante: dict[str, str]

    @property
    def regiao_de(self) -> dict[str, str]:
        return {w: self.regiao_de_falante[s] for w, s in self.falante_de.items()}


def carregar_referencia(caminho: Path, versao: str) -> Referencia:
    """Lê `windows.parquet` e normaliza a referência com a versão dada do normalizador."""
    janelas = pd.read_parquet(caminho)
    janelas = janelas[janelas["region"].isin(REGIOES)].sort_values("window_id")
    janelas = janelas.reset_index(drop=True)
    tokens = {
        w: normalize(str(t), versao).split()
        for w, t in zip(janelas["window_id"], janelas["reference_text"], strict=True)
    }
    return Referencia(
        janelas=janelas,
        tokens=tokens,
        falante_de=dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True)),
        regiao_de_falante=dict(zip(janelas["speaker_code"], janelas["region"], strict=False)),
    )


def chaves_conferidas(tokens: Mapping[str, Sequence[str]], config: ConfigBusca) -> frozenset[str]:
    """O conjunto de chaves do `scripts/11`, com a impressão digital exigida no config."""
    frequencias: Counter[str] = Counter()
    for lista in tokens.values():
        frequencias.update(lista)
    corte = limiar_por_massa(frequencias, config.quantil_de_massa)
    chaves, _ = conjunto_de_chaves(frequencias, corte, com_guarda=config.guarda)
    obtido = hashlib.sha256("\n".join(sorted(chaves)).encode("utf-8")).hexdigest()
    if obtido != config.chaves_sha256:
        raise AssertionError(
            f"conjunto de chaves com impressão digital {obtido}; o pré-registro exige "
            f"{config.chaves_sha256}. A referência ou o normalizador mudaram?"
        )
    return chaves


# --------------------------------------------------------------------------- #
# Índice e BM25
# --------------------------------------------------------------------------- #
class Indice:
    """Índice invertido de uma coleção `{id: tokens}`, com BM25 Okapi.

    Documento vazio entra na contagem de documentos e no comprimento médio, e nunca
    é devolvido: não tem termo nenhum.
    """

    def __init__(self, documentos: Mapping[str, Sequence[str]]) -> None:
        self.ids: tuple[str, ...] = tuple(sorted(documentos))
        self.comprimento: dict[str, int] = {d: len(documentos[d]) for d in self.ids}
        self.n_docs = len(self.ids)
        total = sum(self.comprimento.values())
        self.avgdl = total / self.n_docs if self.n_docs else 0.0
        self.postings: dict[str, dict[str, int]] = {}
        for d in self.ids:
            for termo, tf in sorted(Counter(documentos[d]).items()):
                self.postings.setdefault(termo, {})[d] = tf

    def df(self, termo: str) -> int:
        return len(self.postings.get(termo, ()))

    def documentos_com(self, termo: str) -> tuple[str, ...]:
        return tuple(sorted(self.postings.get(termo, ())))

    def idf(self, termo: str) -> float:
        df = self.df(termo)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def buscar(self, termos: Sequence[str], *, k1: float, b: float) -> list[tuple[str, float]]:
        """Ranqueamento completo: pontuação decrescente, depois id crescente.

        Só entram documentos com ao menos um termo da consulta. Termo repetido na
        consulta conta uma vez, e a soma segue a ordem alfabética dos termos, para
        que a pontuação em ponto flutuante não dependa da ordem da consulta.
        """
        pontos: dict[str, float] = {}
        for termo in sorted(set(termos)):
            lista = self.postings.get(termo)
            if not lista:
                continue
            idf = self.idf(termo)
            for d, tf in lista.items():
                norma = k1 * (1.0 - b + b * self.comprimento[d] / self.avgdl)
                pontos[d] = pontos.get(d, 0.0) + idf * tf * (k1 + 1.0) / (tf + norma)
        return sorted(pontos.items(), key=lambda par: (-par[1], par[0]))


def posicao(ranking: Sequence[tuple[str, float]], documento: str) -> int | None:
    """Posição (a partir de 1) do documento no ranqueamento; `None` se não foi devolvido."""
    for i, (d, _) in enumerate(ranking, 1):
        if d == documento:
            return i
    return None


# --------------------------------------------------------------------------- #
# Analisador tolerante (S4)
# --------------------------------------------------------------------------- #
def sem_acento(texto: str) -> str:
    """A mesma função `_sem_acento` do `scripts/09_error_pairs.py`."""
    decomposto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in decomposto if unicodedata.category(c) != "Mn")


def forma_tolerante(token: str) -> str:
    """Sem acento e sem `s` final: a regra de `diacritico` e `plural_s` do `scripts/09`."""
    return sem_acento(token).rstrip("s")


def analisar_tolerante(tokens: Iterable[str]) -> list[str]:
    """Aplica `forma_tolerante` e descarta o token que fica vazio."""
    return [forma for token in tokens if (forma := forma_tolerante(token))]


# --------------------------------------------------------------------------- #
# Consultas — só da referência
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Par:
    """Um par (termo, documento relevante), com o df do termo na referência."""

    termo: str
    documento: str
    df: int


@dataclass(frozen=True)
class ConsultaComposta:
    """Consulta de mais de um termo, com o documento de origem (item conhecido)."""

    termos: tuple[str, ...]
    documento: str


def pares_de_um_termo(indice_ref: Indice, termos: Iterable[str], df_max: int) -> list[Par]:
    """Todo (termo, documento relevante) com 1 ≤ df ≤ `df_max` no índice da referência.

    Relevante = o documento contém o termo na referência. Ordem: termo, documento.
    """
    pares: list[Par] = []
    for termo in sorted(set(termos)):
        df = indice_ref.df(termo)
        if 1 <= df <= df_max:
            pares.extend(Par(termo, d, df) for d in indice_ref.documentos_com(termo))
    return pares


def _ordem_por_hash(documento: str, termo: str) -> str:
    return hashlib.sha256(f"{documento}|{termo}".encode()).hexdigest()


def consultas_compostas(
    indice_ref: Indice,
    pares: Sequence[Par],
    *,
    n_termos: int,
    max_por_documento: int,
    k1: float,
    b: float,
    tolerancia: float,
) -> tuple[list[ConsultaComposta], ExclusionLedger, dict[str, int]]:
    """Consultas de `n_termos` termos por documento, elegíveis no índice da referência.

    Os termos elegíveis de cada documento (os de `pares`) são ordenados pelo sha256
    de `"<documento>|<termo>"`; as consultas são os grupos consecutivos e disjuntos,
    no máximo `max_por_documento`. Fica a consulta em que o documento de origem é o
    1º no índice da referência com pontuação estritamente maior que a do 2º.

    Devolve as consultas elegíveis, a trilha das candidatas e o número de candidatas
    de cada documento. Documento com menos de `n_termos` termos elegíveis não rende
    candidata e fica fora desse dicionário.
    """
    termos_de: dict[str, list[str]] = {}
    for par in pares:
        termos_de.setdefault(par.documento, []).append(par.termo)
    trilha = ExclusionLedger(unit="consulta composta candidata")
    elegiveis: list[ConsultaComposta] = []
    candidatas_de: dict[str, int] = {}
    for documento in sorted(termos_de):
        ordenados = sorted(termos_de[documento], key=lambda t: _ordem_por_hash(documento, t))
        grupos = [
            tuple(ordenados[i : i + n_termos])
            for i in range(0, len(ordenados) - n_termos + 1, n_termos)
        ][:max_por_documento]
        if grupos:
            candidatas_de[documento] = len(grupos)
        for grupo in grupos:
            trilha.total_in += 1
            ranking = indice_ref.buscar(grupo, k1=k1, b=b)
            if ranking[0][0] != documento:
                trilha.drop(FORA_ORIGEM_NAO_E_PRIMEIRA)
            elif len(ranking) > 1 and ranking[0][1] - ranking[1][1] <= tolerancia:
                trilha.drop(FORA_EMPATE_NO_TOPO)
            else:
                elegiveis.append(ConsultaComposta(grupo, documento))
                trilha.kept += 1
    trilha.assert_balanced()
    return elegiveis, trilha, candidatas_de


@dataclass(frozen=True)
class Consultas:
    """Tudo o que se busca, derivado só da referência, mais os índices da referência."""

    indice_ref: Indice
    indice_ref_falante: Indice
    indice_ref_tolerante: Indice
    p1: tuple[Par, ...]
    s2: tuple[ConsultaComposta, ...]
    s2_trilha: ExclusionLedger
    s2_candidatas_por_janela: dict[str, int]
    s3: tuple[Par, ...]
    s4: tuple[Par, ...]

    def linhas(self) -> list[tuple[str, str, str]]:
        """`(conjunto, termos, documento)` de toda consulta, para a impressão digital."""
        linhas = [("P1", p.termo, p.documento) for p in self.p1]
        linhas += [("S2", " ".join(c.termos), c.documento) for c in self.s2]
        linhas += [("S3", p.termo, p.documento) for p in self.s3]
        linhas += [("S4", p.termo, p.documento) for p in self.s4]
        return linhas


def impressao_digital(linhas: Iterable[tuple[str, str, str]]) -> str:
    """sha256 das linhas `conjunto<TAB>termos<TAB>documento`, ordenadas."""
    texto = "\n".join(sorted("\t".join(linha) for linha in linhas))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def documentos_por_falante(
    tokens: Mapping[str, Sequence[str]], falante_de: Mapping[str, str]
) -> dict[str, list[str]]:
    """As janelas de cada falante concatenadas em ordem de `window_id` (S3)."""
    saida: dict[str, list[str]] = {}
    for window_id in sorted(tokens):
        saida.setdefault(falante_de[window_id], []).extend(tokens[window_id])
    return saida


def montar_consultas(
    tokens_ref: Mapping[str, Sequence[str]],
    falante_de: Mapping[str, str],
    chaves: frozenset[str],
    config: ConfigBusca,
) -> Consultas:
    """Constrói P1, S2, S3 e S4 a partir da referência normalizada, e só dela."""
    indice_ref = Indice(tokens_ref)
    p1 = pares_de_um_termo(indice_ref, chaves, config.df_max)
    s2, trilha, candidatas_de = consultas_compostas(
        indice_ref,
        p1,
        n_termos=config.dois_termos_n,
        max_por_documento=config.dois_termos_max_por_janela,
        k1=config.k1,
        b=config.b,
        tolerancia=config.tolerancia_de_empate,
    )
    indice_falante = Indice(documentos_por_falante(tokens_ref, falante_de))
    s3 = pares_de_um_termo(indice_falante, chaves, config.falante_df_max)
    indice_tolerante = Indice({d: analisar_tolerante(t) for d, t in tokens_ref.items()})
    s4 = pares_de_um_termo(indice_tolerante, analisar_tolerante(chaves), config.tolerante_df_max)
    return Consultas(
        indice_ref=indice_ref,
        indice_ref_falante=indice_falante,
        indice_ref_tolerante=indice_tolerante,
        p1=tuple(p1),
        s2=tuple(s2),
        s2_trilha=trilha,
        s2_candidatas_por_janela=candidatas_de,
        s3=tuple(s3),
        s4=tuple(s4),
    )


# --------------------------------------------------------------------------- #
# Avaliação contra um índice
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AvaliacaoDePares:
    """Posição de cada par no índice avaliado, na ordem de `pares`."""

    posicoes: tuple[int | None, ...]
    # Consultas em que o k-ésimo e o (k+1)-ésimo empatam: o corte é decidido pelo id.
    empates_na_borda: dict[int, int] = field(default_factory=dict)

    def falhas(self, k: int) -> list[bool]:
        return [p is None or p > k for p in self.posicoes]


def avaliar_pares(
    indice: Indice,
    pares: Sequence[Par],
    *,
    k1: float,
    b: float,
    cortes: Sequence[int],
    tolerancia: float,
) -> AvaliacaoDePares:
    """Busca cada termo uma vez e devolve a posição de cada documento relevante."""
    posicoes: list[int | None] = []
    empates = dict.fromkeys(cortes, 0)
    cache: dict[str, dict[str, int]] = {}
    for par in pares:
        if par.termo not in cache:
            ranking = indice.buscar((par.termo,), k1=k1, b=b)
            cache[par.termo] = {d: i for i, (d, _) in enumerate(ranking, 1)}
            for k in cortes:
                if len(ranking) > k and ranking[k - 1][1] - ranking[k][1] <= tolerancia:
                    empates[k] += 1
        posicoes.append(cache[par.termo].get(par.documento))
    return AvaliacaoDePares(posicoes=tuple(posicoes), empates_na_borda=empates)


def avaliar_compostas(
    indice: Indice, consultas: Sequence[ConsultaComposta], *, k1: float, b: float
) -> tuple[int | None, ...]:
    """Posição do documento de origem para cada consulta composta."""
    return tuple(posicao(indice.buscar(c.termos, k1=k1, b=b), c.documento) for c in consultas)


def intrusos(
    indice: Indice, indice_ref: Indice, termos: Iterable[str], *, top_k: int, k1: float, b: float
) -> list[tuple[str, str]]:
    """`(termo, documento)` devolvido entre os `top_k` sem ter o termo na referência (S5)."""
    saida: list[tuple[str, str]] = []
    for termo in sorted(set(termos)):
        relevantes = set(indice_ref.documentos_com(termo))
        for documento, _ in indice.buscar((termo,), k1=k1, b=b)[:top_k]:
            if documento not in relevantes:
                saida.append((termo, documento))
    return saida


# --------------------------------------------------------------------------- #
# Medida por região, com o bootstrap de falantes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Medida:
    """Taxa `soma(numerador)/soma(denominador)` por região, lacuna e razão NE/SE.

    As taxas são frações (não percentuais). `rep_ne` e `rep_se` são as réplicas do
    bootstrap, guardadas para comparações pareadas nas mesmas reamostras.
    """

    ne: float
    se: float
    lacuna: float
    lacuna_ic: tuple[float, float]
    frac_positiva: float
    razao: float
    razao_ic: tuple[float, float]
    n_reamostras: int
    n_reamostras_sem_razao: int
    rep_ne: np.ndarray = field(repr=False, compare=False)
    rep_se: np.ndarray = field(repr=False, compare=False)

    def linha(self, *, escala: float = 100.0) -> dict[str, object]:
        """Dicionário serializável. `escala=100` dá taxas em % e lacuna em pp."""
        return {
            "ne": escala * self.ne,
            "se": escala * self.se,
            "lacuna": escala * self.lacuna,
            "lacuna_ic": [escala * self.lacuna_ic[0], escala * self.lacuna_ic[1]],
            "nivel_lacuna": nivel(self.lacuna, self.lacuna_ic[0], 0.0),
            "frac_positiva": self.frac_positiva,
            "razao": self.razao,
            "razao_ic": list(self.razao_ic),
            "nivel_razao": nivel(self.razao, self.razao_ic[0], 1.0),
            "n_reamostras": self.n_reamostras,
            "n_reamostras_sem_razao": self.n_reamostras_sem_razao,
        }


def nivel(estimativa: float, limite_inferior: float, nulo: float) -> str:
    """Critério de replicação do pré-registro (o mesmo do `scripts/22`)."""
    if not estimativa > nulo:
        return "nao_replica"
    return "replica" if limite_inferior > nulo else "consistente"


def quantis(x: np.ndarray, nivel_ic: float) -> tuple[float, float]:
    cauda = (1.0 - nivel_ic) / 2.0
    return (
        float(np.quantile(x, cauda, method="linear")),
        float(np.quantile(x, 1.0 - cauda, method="linear")),
    )


def medir(
    numerador: Mapping[str, float],
    denominador: Mapping[str, float],
    reamostras: SpeakerResamples,
    *,
    ci_level: float,
) -> Medida:
    """Lacuna NE−SE e razão NE/SE de uma razão de somas por falante, com IC percentílico.

    `numerador` e `denominador` são indexados por `speaker_code`; falante ausente
    vale zero. Falante que não está nas reamostras é erro de montagem. As reamostras
    têm de ser estratificadas por região, e são usadas como estão: com o mesmo
    conjunto de falantes e a mesma semente, os sorteios são os de `gap_with_ci`.
    """
    if reamostras.stratify_by != "region":
        raise ValueError(
            f"reamostras têm de ser estratificadas por 'region'; "
            f"recebido {reamostras.stratify_by!r}."
        )
    if set(reamostras.strata) != set(REGIOES):
        raise ValueError(f"Estratos esperados {set(REGIOES)}; recebidos {set(reamostras.strata)}.")
    conhecidos = set(reamostras.speaker_codes)
    estranhos = (set(numerador) | set(denominador)) - conhecidos
    if estranhos:
        raise ValueError(f"Falante(s) fora das reamostras: {sorted(estranhos)[:3]}.")

    num = np.array([float(numerador.get(c, 0.0)) for c in reamostras.speaker_codes])
    den = np.array([float(denominador.get(c, 0.0)) for c in reamostras.speaker_codes])
    estrato = np.array(reamostras.stratum_of)
    sorteado = estrato[reamostras.draws]

    observado: dict[str, float] = {}
    replicas: dict[str, np.ndarray] = {}
    for regiao in REGIOES:
        mascara_obs = estrato == regiao
        observado[regiao] = float(num[mascara_obs].sum() / den[mascara_obs].sum())
        mascara = sorteado == regiao
        with np.errstate(divide="ignore", invalid="ignore"):
            replicas[regiao] = (num[reamostras.draws] * mascara).sum(axis=1) / (
                den[reamostras.draws] * mascara
            ).sum(axis=1)

    diferencas = replicas["NE"] - replicas["SE"]
    validas = diferencas[np.isfinite(diferencas)]
    if len(validas) != len(diferencas):
        raise ValueError(
            f"{len(diferencas) - len(validas)} reamostra(s) com denominador zero numa região; "
            "o desfecho não tem unidades suficientes por falante para este bootstrap."
        )
    com_razao = np.isfinite(replicas["NE"]) & (replicas["SE"] > 0)
    razoes = replicas["NE"][com_razao] / replicas["SE"][com_razao]
    razao = observado["NE"] / observado["SE"] if observado["SE"] > 0 else float("nan")
    return Medida(
        ne=observado["NE"],
        se=observado["SE"],
        lacuna=observado["NE"] - observado["SE"],
        lacuna_ic=quantis(validas, ci_level),
        frac_positiva=float((validas > 0).mean()),
        razao=float(razao),
        razao_ic=quantis(razoes, ci_level) if len(razoes) else (float("nan"), float("nan")),
        n_reamostras=reamostras.n_resamples,
        n_reamostras_sem_razao=int(len(diferencas) - len(razoes)),
        rep_ne=replicas["NE"],
        rep_se=replicas["SE"],
    )


def somar_por_falante(
    valores: Iterable[float], documentos: Iterable[str], falante_de: Mapping[str, str]
) -> dict[str, float]:
    """Soma `valores` por falante, dado o documento de cada valor."""
    saida: dict[str, float] = {}
    for valor, documento in zip(valores, documentos, strict=True):
        falante = falante_de[documento]
        saida[falante] = saida.get(falante, 0.0) + float(valor)
    return saida
