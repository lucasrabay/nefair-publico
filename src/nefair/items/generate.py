"""Geração dos itens de múltipla escolha.

O que este módulo faz, em uma frase: pega uma janela-alvo, entrega ao LLM gerador
a transcrição dela **mais** trechos de outras janelas da mesma entrevista, e
transforma a resposta num `Item` — ou numa linha contada na trilha de exclusão.

Três compromissos de projeto governam o código:

1. **Proveniência do distrator é verificada, não prometida.** O texto do TCC
   afirma que os distratores são "extraídos de outros trechos da mesma
   entrevista". Sem `Alternative.source_window_id` apontando para uma janela que
   de fato entrou no prompt, essa afirmação é não verificável. Com
   `require_provenance: true`, distrator sem proveniência — ou com proveniência
   inventada — torna o item malformado.
2. **Nada é reparado em silêncio.** Não há tentativa de "consertar" uma resposta
   do gerador (completar uma alternativa que faltou, desempatar duas corretas).
   Cada motivo de rejeição é uma categoria própria da `ExclusionLedger`, e o
   relatório mostra a distribuição dos motivos — que é, ela mesma, um dado sobre
   a qualidade do gerador.
3. **O gerador chega por injeção de dependência.** Este módulo conhece
   apenas o `Protocol` `TextQA`; quem constrói o cliente é o script. Isso é o que
   permite rodar a geração inteira sem chave de API, com `FakeTextQA`, e é o
   que impede que um SDK de provedor seja importado aqui.

Chave da entrevista: usamos `speaker_code`. A auditoria do corpus mostrou que, para
informantes, `speaker_code` distingue exatamente os mesmos falantes que
`speaker_code + audio_name` — ou seja, um informante corresponde a uma entrevista,
mesmo quando ela foi gravada em mais de um arquivo de áudio.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from nefair.config import ItemsConfig, PilotConfig
from nefair.models.base import QAResult, TextQA
from nefair.models.prompts import (
    GENERATION_RESPONSE_ROOT_KEY,
    PROMPT_VERSION,
    labels_for,
    render_generation_prompt,
)
from nefair.schema import (
    Alternative,
    ExclusionLedger,
    Item,
    Window,
    append_jsonl,
    read_jsonl,
    stable_hash,
)

# --------------------------------------------------------------------------- #
# Categorias da trilha de exclusão.
#
# Cada motivo é uma constante, e não uma string solta, por dois motivos: o teste
# afirma a categoria exata (e não "caiu em alguma"), e o relatório lista os
# motivos em ordem estável. Um motivo novo exige uma constante nova — o que
# obriga a pensar se ele é mesmo distinto dos que já existem.
# --------------------------------------------------------------------------- #
DROP_MODEL_ERROR = "erro_do_modelo"
DROP_EMPTY_RESPONSE = "resposta_vazia"
DROP_NOT_JSON = "resposta_nao_e_json"
DROP_BAD_ENVELOPE = "envelope_json_invalido"
DROP_MISSING_ITEM = "item_faltando_na_resposta"
DROP_EMPTY_QUESTION = "pergunta_vazia"
DROP_WRONG_N_ALTERNATIVES = "n_alternativas_incorreto"
DROP_NOT_EXACTLY_ONE_CORRECT = "corretas_diferente_de_uma"
DROP_EMPTY_ALTERNATIVE = "alternativa_vazia"
DROP_DUPLICATE_ALTERNATIVE = "alternativas_duplicadas"
DROP_MISSING_PROVENANCE = "distrator_sem_proveniencia"
DROP_UNKNOWN_PROVENANCE = "proveniencia_desconhecida"
DROP_NO_CONTEXT_WINDOWS = "sem_janelas_de_contexto"
# A citação declarada não aparece na janela declarada (ou é curta demais para
# ancorar qualquer coisa). Categoria separada de `proveniencia_desconhecida`
# porque diz outra coisa: ali o gerador aponta uma janela que não existe; aqui
# ele aponta uma janela real e atribui a ela um texto que ela não contém.
DROP_QUOTE_NOT_IN_WINDOW = "citacao_fora_da_janela"
# Os dois motivos abaixo nascem com a `mcq-v4` (`items/confusion.py`) e vivem
# aqui, com os outros, porque `DROP_REASONS` é o vocabulário ÚNICO de motivos do
# bloco de itens: é dele que sai a ordem das colunas do relatório, e dois
# vocabulários paralelos fariam o mesmo relatório listar motivos em duas ordens.
#
# `par_fora_da_posicao` é a proveniência do distrator no mecanismo novo. Ela não
# aponta mais para OUTRA janela (v1/v3): aponta para `(window_id, ref_index)` da
# PRÓPRIA janela, e o que se prova é que o alinhamento referência × hipótese
# daquela janela de fato produz aquele par naquela posição — recalculado dos dois
# textos, não lido do inventário. Pega deriva entre o parquet de pares e as
# transcrições, que é a única forma de a proveniência mentir aqui.
DROP_PAIR_NOT_AT_POSITION = "par_fora_da_posicao"
# A pergunta devolvida contém a palavra da referência, a palavra do ASR ou uma
# flexão de qualquer das duas. Com alternativas de UMA palavra, isso é pista
# lexical direta: quem lê o enunciado acha a resposta sem ouvir nada.
DROP_QUESTION_GIVES_THE_ANSWER = "pergunta_entrega_a_resposta"

# Ordem canônica dos motivos no relatório (estável, independente de dicionário).
DROP_REASONS: tuple[str, ...] = (
    DROP_MODEL_ERROR,
    DROP_EMPTY_RESPONSE,
    DROP_NOT_JSON,
    DROP_BAD_ENVELOPE,
    DROP_MISSING_ITEM,
    DROP_EMPTY_QUESTION,
    DROP_WRONG_N_ALTERNATIVES,
    DROP_NOT_EXACTLY_ONE_CORRECT,
    DROP_EMPTY_ALTERNATIVE,
    DROP_DUPLICATE_ALTERNATIVE,
    DROP_MISSING_PROVENANCE,
    DROP_UNKNOWN_PROVENANCE,
    DROP_NO_CONTEXT_WINDOWS,
    DROP_QUOTE_NOT_IN_WINDOW,
    DROP_PAIR_NOT_AT_POSITION,
    DROP_QUESTION_GIVES_THE_ANSWER,
)

LEDGER_UNIT = "itens (tentativas de geração)"


# --------------------------------------------------------------------------- #
# Semente derivada (usada aqui e no filtro textual)
# --------------------------------------------------------------------------- #
def derive_seed(*parts: object) -> int:
    """Semente inteira derivada deterministicamente de `parts`.

    Toda aleatoriedade do bloco de itens passa por aqui. Nunca usamos o RNG
    global de `random` nem `np.random.seed`: a permutação de um item precisa
    depender só da identidade do item, do modelo e da execução — e não da ordem
    em que os itens foram processados, nem de quantos testes rodaram antes.
    """
    return int(stable_hash([str(part) for part in parts])[:16], 16)


# --------------------------------------------------------------------------- #
# Seleção dos trechos de contexto (distratores da mesma entrevista)
# --------------------------------------------------------------------------- #
def select_context_windows(
    target: Window,
    interview_windows: Sequence[Window],
    *,
    n_context_windows: int,
    seed: int,
) -> tuple[Window, ...]:
    """Escolhe até `n_context_windows` OUTRAS janelas da mesma entrevista.

    A escolha é aleatória (com semente derivada da janela-alvo), e não "as `n`
    primeiras", porque pegar sempre as primeiras ancoraria todos os distratores
    no começo da entrevista: o conteúdo dos distratores passaria a correlacionar
    com a posição na entrevista, e a dificuldade do item deixaria de ser
    comparável entre janelas.

    O retorno vem ordenado por `window_id` para que o prompt seja byte a byte
    reprodutível independentemente da ordem sorteada.
    """
    pool = [w for w in interview_windows if w.window_id != target.window_id]
    pool.sort(key=lambda w: w.window_id)
    if not pool or n_context_windows <= 0:
        return ()
    take = min(n_context_windows, len(pool))
    rng = np.random.default_rng(derive_seed(seed, "context", target.window_id))
    chosen_idx = rng.choice(len(pool), size=take, replace=False)
    chosen = [pool[int(i)] for i in chosen_idx]
    chosen.sort(key=lambda w: w.window_id)
    return tuple(chosen)


def group_windows_by_interview(windows: Iterable[Window]) -> dict[str, list[Window]]:
    """Agrupa janelas por entrevista (`speaker_code`), em ordem estável."""
    grouped: dict[str, list[Window]] = {}
    for window in windows:
        grouped.setdefault(window.speaker_code, []).append(window)
    for bucket in grouped.values():
        bucket.sort(key=lambda w: w.window_id)
    return grouped


# --------------------------------------------------------------------------- #
# Piloto
# --------------------------------------------------------------------------- #
def select_pilot_speakers(
    windows: Sequence[Window], pilot: PilotConfig
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Sorteia `n_speakers_per_region` falantes por região, dentro da faixa etária.

    Devolve `(falantes, disponíveis_por_região)`. O segundo item existe porque um
    piloto com menos falantes do que o pedido numa das regiões não é um detalhe:
    o gate compara taxas NE × SE, e comparar 6 contra 3 é outra coisa.

    O sorteio é semeado por `(pilot.seed, região)` e feito sobre a lista ordenada
    de falantes elegíveis, então é reprodutível e independente da ordem em que as
    janelas chegaram.
    """
    by_region: dict[str, set[str]] = {}
    for window in windows:
        if window.region not in pilot.regions:
            continue
        if not pilot.age_min <= window.age <= pilot.age_max:
            continue
        by_region.setdefault(window.region, set()).add(window.speaker_code)

    available = {region: len(codes) for region, codes in sorted(by_region.items())}
    selected: list[str] = []
    for region in pilot.regions:
        codes = sorted(by_region.get(region, set()))
        if not codes:
            continue
        take = min(pilot.n_speakers_per_region, len(codes))
        rng = np.random.default_rng(derive_seed(pilot.seed, "pilot", region))
        chosen = rng.choice(len(codes), size=take, replace=False)
        selected.extend(codes[int(i)] for i in chosen)
    return tuple(sorted(selected)), available


# --------------------------------------------------------------------------- #
# Validação da resposta do gerador
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParsedAlternative:
    """Alternativa como o gerador a devolveu, antes de virar `Alternative`."""

    text: str
    is_correct: bool
    source_window_id: str | None
    source_quote: str | None = None


@dataclass(frozen=True)
class ParsedItem:
    """Item como o gerador o devolveu, já validado contra o schema estrito."""

    question: str
    alternatives: tuple[ParsedAlternative, ...]


def parse_generation_envelope(raw_text: str) -> tuple[list[Any] | None, str | None]:
    """Extrai a lista de itens da resposta bruta do gerador.

    Devolve `(itens, None)` ou `(None, motivo)`. Nenhuma tentativa de reparo:
    um JSON quebrado é um JSON quebrado, e o número de vezes que isso acontece é
    um dado sobre o gerador que o relatório precisa mostrar.

    A única tolerância é a cerca de código (```json ... ```), que vários modelos
    adicionam mesmo quando instruídos a não adicionar. Removê-la não muda o
    conteúdo; não removê-la transformaria um item válido numa exclusão.
    """
    text = (raw_text or "").strip()
    if not text:
        return None, DROP_EMPTY_RESPONSE
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return None, DROP_NOT_JSON
    if not isinstance(payload, dict):
        return None, DROP_BAD_ENVELOPE
    items = payload.get(GENERATION_RESPONSE_ROOT_KEY)
    if not isinstance(items, list):
        return None, DROP_BAD_ENVELOPE
    return items, None


def normalize_for_quote_match(text: str) -> str:
    """Forma canônica para comparar citação e transcrição.

    Transcrição de fala espontânea não sobrevive a um `in` literal: o gerador
    recopia o trecho com outra pontuação, outra caixa ou um acento que o
    transcritor não pôs. Comparar as duas pontas nesta forma -- minúsculas, sem
    acento, sem pontuação, espaços colapsados -- é o que faz a verificação medir
    proveniência em vez de medir fidelidade de digitação.

    Ser permissiva aqui é seguro: o risco de aceitar uma citação levemente
    reescrita é muito menor do que o de rejeitar um item bom e fazer o gerador
    parecer pior do que é. Quem impede a citação vazia é `min_quote_words`.
    """
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[0-9a-z]+", stripped))


def quote_is_grounded(quote: str, window_text: str, *, min_words: int) -> bool:
    """A citação aparece na janela declarada e é longa o bastante para ancorar?

    As duas condições juntas numa função só porque separá-las convidaria a
    checar uma e esquecer a outra: citação de duas palavras ("o pai") ocorre em
    qualquer transcrição e não prova proveniência nenhuma.
    """
    normalized = normalize_for_quote_match(quote)
    if len(normalized.split()) < min_words:
        return False
    return normalized in normalize_for_quote_match(window_text)


def validate_item_payload(
    payload: Any,
    *,
    n_alternatives: int,
    target_window_id: str,
    allowed_source_ids: frozenset[str],
    require_provenance: bool,
    window_texts: Mapping[str, str] | None = None,
    require_source_quote: bool = False,
    min_quote_words: int = 0,
) -> tuple[ParsedItem | None, str | None]:
    """Valida UM item contra o schema estrito. Devolve `(item, None)` ou `(None, motivo)`.

    A ordem das checagens é deliberada: o motivo reportado é o primeiro problema
    encontrado, e queremos que problemas estruturais (nº de alternativas, nº de
    corretas) apareçam antes de problemas de conteúdo. Assim a distribuição de
    motivos no relatório diz "o gerador erra a estrutura" ou "o gerador erra a
    proveniência", e não uma mistura dos dois.

    A verificação da citação vem DEPOIS da de proveniência e pressupõe ela: só
    faz sentido conferir o texto contra uma janela depois de saber que a janela
    declarada é legítima. `window_texts` mapeia id -> `reference_text` e precisa
    incluir a janela-alvo, porque a alternativa correta também cita.
    """
    if not isinstance(payload, dict):
        return None, DROP_BAD_ENVELOPE

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return None, DROP_EMPTY_QUESTION

    raw_alternatives = payload.get("alternatives")
    if not isinstance(raw_alternatives, list) or len(raw_alternatives) != n_alternatives:
        return None, DROP_WRONG_N_ALTERNATIVES

    parsed: list[ParsedAlternative] = []
    for raw in raw_alternatives:
        if not isinstance(raw, dict):
            return None, DROP_BAD_ENVELOPE
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, DROP_EMPTY_ALTERNATIVE
        source = raw.get("source_window_id")
        if source is not None and not isinstance(source, str):
            return None, DROP_BAD_ENVELOPE
        quote = raw.get("source_quote")
        if quote is not None and not isinstance(quote, str):
            return None, DROP_BAD_ENVELOPE
        parsed.append(
            ParsedAlternative(
                text=text.strip(),
                is_correct=bool(raw.get("is_correct", False)),
                source_window_id=(source.strip() or None) if isinstance(source, str) else None,
                source_quote=(quote.strip() or None) if isinstance(quote, str) else None,
            )
        )

    n_correct = sum(1 for alt in parsed if alt.is_correct)
    if n_correct != 1:
        return None, DROP_NOT_EXACTLY_ONE_CORRECT

    # Duplicata é comparada sem caixa e sem espaço nas bordas: "São Paulo" e
    # "são paulo " são a mesma alternativa para quem responde.
    normalized = [alt.text.strip().casefold() for alt in parsed]
    if len(set(normalized)) != len(normalized):
        return None, DROP_DUPLICATE_ALTERNATIVE

    if require_provenance:
        for alt in parsed:
            if alt.source_window_id is None:
                return None, DROP_MISSING_PROVENANCE
            expected = {target_window_id} if alt.is_correct else allowed_source_ids
            if alt.source_window_id not in expected:
                # Proveniência inventada é pior do que proveniência ausente: o
                # item pareceria auditável e não seria. Categoria própria.
                return None, DROP_UNKNOWN_PROVENANCE

        if require_source_quote:
            texts = dict(window_texts or {})
            for alt in parsed:
                assert alt.source_window_id is not None  # garantido acima
                window_text = texts.get(alt.source_window_id)
                if window_text is None or not alt.source_quote:
                    return None, DROP_QUOTE_NOT_IN_WINDOW
                if not quote_is_grounded(alt.source_quote, window_text, min_words=min_quote_words):
                    return None, DROP_QUOTE_NOT_IN_WINDOW

    return ParsedItem(question=question.strip(), alternatives=tuple(parsed)), None


def build_item(
    parsed: ParsedItem,
    *,
    window: Window,
    index: int,
    generator_model: str,
) -> Item:
    """Converte um `ParsedItem` validado em `Item`, na ordem canônica.

    Os rótulos A, B, C… são atribuídos na ordem em que o gerador devolveu as
    alternativas. Essa é a ordem CANÔNICA do item: toda reordenação posterior
    (filtro textual, execução) é uma permutação registrada à parte, e nunca
    sobrescreve esta.
    """
    labels = labels_for(len(parsed.alternatives))
    alternatives = tuple(
        Alternative(
            label=label,
            text=alt.text,
            is_correct=alt.is_correct,
            source_window_id=alt.source_window_id,
            source_quote=alt.source_quote,
        )
        for label, alt in zip(labels, parsed.alternatives, strict=True)
    )
    return Item(
        item_id=Item.make_id(window.window_id, index),
        window_id=window.window_id,
        speaker_code=window.speaker_code,
        question=parsed.question,
        alternatives=alternatives,
        generator_model=generator_model,
        prompt_version=PROMPT_VERSION,
    )


def item_from_dict(payload: Mapping[str, Any]) -> Item:
    """Reconstrói um `Item` a partir do dicionário lido de um JSONL.

    Contraparte de `schema.write_jsonl`: geração, filtro e revisão trocam itens
    por arquivo, e cada script precisa recuperar a dataclass sem adivinhar campos.

    `source_quote` precisa ser lido aqui. `write_jsonl` grava o campo; se esta
    função reconstruísse a `Alternative` sem ele, a citação morreria no primeiro
    round-trip e os scripts 04 e 05, que releem por aqui, exportariam a planilha
    de revisão com `alt_X_source_quote` vazio — a proveniência verificável do
    distrator existiria no disco e não chegaria a quem precisa conferi-la. O
    teste de round-trip em `tests/test_items.py` protege contra essa regressão.
    """
    alternatives = tuple(
        Alternative(
            label=str(alt["label"]),
            text=str(alt["text"]),
            is_correct=bool(alt["is_correct"]),
            source_window_id=(
                None if alt.get("source_window_id") is None else str(alt["source_window_id"])
            ),
            source_quote=(None if alt.get("source_quote") is None else str(alt["source_quote"])),
        )
        for alt in payload["alternatives"]
    )
    minutes = payload.get("review_minutes")
    return Item(
        item_id=str(payload["item_id"]),
        window_id=str(payload["window_id"]),
        speaker_code=str(payload["speaker_code"]),
        question=str(payload["question"]),
        alternatives=alternatives,
        generator_model=str(payload["generator_model"]),
        prompt_version=str(payload["prompt_version"]),
        filter_status=str(payload.get("filter_status", "pending")),
        filter_reason=str(payload.get("filter_reason", "")),
        review_status=str(payload.get("review_status", "pending")),
        review_reason=str(payload.get("review_reason", "")),
        review_minutes=None if minutes is None else float(minutes),
    )


# --------------------------------------------------------------------------- #
# Orquestração
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenerationAttempt:
    """Trilha de uma chamada ao gerador, para auditoria da geração.

    Guardamos o prompt e a resposta bruta porque, quando o gerador começa a
    produzir itens malformados, a única forma de saber se o problema é o prompt
    ou o modelo é olhar as duas coisas lado a lado.
    """

    window_id: str
    speaker_code: str
    prompt: str
    raw_text: str
    n_requested: int
    n_accepted: int
    drop_reasons: tuple[str, ...]
    context_window_ids: tuple[str, ...]
    error: str = ""


@dataclass(frozen=True)
class RegionCount:
    """Contagem por região, em ordem estável (o relatório reporta por região)."""

    region: str
    n_items: int


@dataclass(frozen=True)
class RegionLengthCue:
    """Pista de comprimento numa região: quantos itens, e em quantos a correta
    é a mais longa."""

    region: str
    n_items: int
    n_correct_longest: int

    @property
    def rate(self) -> float:
        return self.n_correct_longest / self.n_items if self.n_items else 0.0


@dataclass(frozen=True)
class LengthCueStats:
    """Com que frequência a alternativa correta é a mais longa do item.

    É a pista de formato que a Regra 5 do prompt proíbe: um modelo que não
    recebeu o áudio nem a transcrição acerta escolhendo a alternativa mais
    detalhada. Medida no piloto gerado sob `mcq-v1`: 55 de 120 (45,8%) contra
    25% de acaso, binomial p = 6e-07 — foi o que motivou o `mcq-v2`.

    **Medida, nunca motivo de descarte.** Quem decide respondibilidade é o filtro
    textual, que mede a propriedade diretamente em vez de por este proxy;
    descartar aqui criaria dois filtros sobrepostos e encolheria a amostra por
    uma aproximação. Este número existe para que a violação apareça no relatório
    de toda execução, em vez de ser descoberta por inspeção manual uma vez só.

    Empates no topo (duas alternativas com o mesmo comprimento máximo) são
    contados à parte: não há "a mais longa", então não há pista inequívoca.
    """

    n_items: int
    n_correct_longest: int
    n_ties: int
    chance: float
    by_region: tuple[RegionLengthCue, ...]

    @property
    def rate(self) -> float:
        return self.n_correct_longest / self.n_items if self.n_items else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "n_correct_longest": self.n_correct_longest,
            "n_ties": self.n_ties,
            "chance": self.chance,
            "by_region": [
                {
                    "region": r.region,
                    "n_items": r.n_items,
                    "n_correct_longest": r.n_correct_longest,
                }
                for r in self.by_region
            ],
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> LengthCueStats:
        return LengthCueStats(
            n_items=int(payload["n_items"]),
            n_correct_longest=int(payload["n_correct_longest"]),
            n_ties=int(payload["n_ties"]),
            chance=float(payload["chance"]),
            by_region=tuple(
                RegionLengthCue(
                    region=str(r["region"]),
                    n_items=int(r["n_items"]),
                    n_correct_longest=int(r["n_correct_longest"]),
                )
                for r in payload["by_region"]
            ),
        )


def length_cue_stats(
    items: Sequence[Item],
    *,
    region_by_speaker: Mapping[str, str] | None = None,
    n_alternatives: int,
) -> LengthCueStats:
    """Conta em quantos itens a alternativa correta é ESTRITAMENTE a mais longa.

    Função pura sobre os itens já construídos: não chama modelo, não lê disco e
    não depende da ordem de entrada. A linha de base de acaso é `1/n_alternatives`
    — com quatro alternativas, 25%.
    """
    regions = dict(region_by_speaker or {})
    per_region: dict[str, list[int]] = {}
    n_correct_longest = 0
    n_ties = 0

    for item in items:
        lengths = [(len(alt.text), alt.is_correct) for alt in item.alternatives]
        if not lengths:
            continue
        longest = max(length for length, _ in lengths)
        at_top = [is_correct for length, is_correct in lengths if length == longest]
        tied = len(at_top) > 1
        hit = bool(at_top[0]) and not tied
        if tied:
            n_ties += 1
        if hit:
            n_correct_longest += 1
        region = regions.get(item.speaker_code, "desconhecida")
        bucket = per_region.setdefault(region, [0, 0])
        bucket[0] += 1
        bucket[1] += int(hit)

    return LengthCueStats(
        n_items=len(items),
        n_correct_longest=n_correct_longest,
        n_ties=n_ties,
        chance=1.0 / n_alternatives if n_alternatives else 0.0,
        by_region=tuple(
            RegionLengthCue(region=region, n_items=counts[0], n_correct_longest=counts[1])
            for region, counts in sorted(per_region.items())
        ),
    )


@dataclass
class GenerationCache:
    """Cache append-only das respostas do gerador, para tornar a geração retomável.

    A geração do piloto são 120 chamadas sequenciais em ~30 minutos; sem cache,
    uma queda no item 119 joga fora o tempo E o dinheiro já gastos. O desenho
    espelha o de `AsrPhase` (`nefair/run/runner.py`), que é o precedente mais
    simples do repositório.

    A chave é o hash do **prompt inteiro** mais o fingerprint do gerador. Hashear
    o prompt cobre de uma vez janela-alvo, trechos de contexto, nº de
    alternativas, exigência de proveniência e versão do template — qualquer
    mudança em qualquer um deles reescreve o prompt e, portanto, a chave. Nenhum
    campo para esquecer de enumerar.

    Resposta com `error` **não** entra: falha de provedor tem de ser retentada na
    próxima execução, não registrada como trabalho concluído. É a mesma política
    de `RunCache.put`.
    """

    path: Path | None = None
    responses: dict[str, str] = field(default_factory=dict)
    n_loaded: int = 0
    n_hits: int = 0
    n_duplicates: int = 0

    @staticmethod
    def make_key(prompt: str, model: TextQA) -> str:
        return stable_hash({"prompt": prompt, "generator": model.spec.fingerprint()})

    @classmethod
    def load(cls, path: str | Path | None, *, enabled: bool = True) -> GenerationCache:
        cache = cls(path=Path(path) if path is not None else None)
        if not enabled or cache.path is None or not cache.path.is_file():
            return cache
        for payload in read_jsonl(cache.path):
            key = str(payload["key"])
            if key in cache.responses:
                cache.n_duplicates += 1
            cache.responses[key] = str(payload.get("raw_text", ""))
            cache.n_loaded += 1
        return cache

    def get(self, key: str) -> str | None:
        hit = self.responses.get(key)
        if hit is not None:
            self.n_hits += 1
        return hit

    def put(self, key: str, raw_text: str, *, window_id: str) -> None:
        self.responses[key] = raw_text
        if self.path is not None:
            append_jsonl(self.path, {"key": key, "window_id": window_id, "raw_text": raw_text})


def _require_length_cue(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """A ausência de `length_cue` é artefato velho, não valor ausente.

    Preencher com zeros faria o relatório afirmar "0% de pista de comprimento"
    sobre um conjunto em que ela nunca foi medida — exatamente a leitura errada
    que este número existe para impedir.
    """
    cue = payload.get("length_cue")
    if cue is None:
        raise ValueError(
            "Sumário de geração sem `length_cue`: foi escrito antes do `mcq-v2`, "
            "quando a pista de comprimento ainda não era medida. Rode a geração "
            "de novo (`scripts/03_generate_items.py`) em vez de reaproveitar o "
            "sumário antigo."
        )
    return cue


@dataclass(frozen=True)
class GenerationSummary:
    """Números da geração, prontos para o relatório e para o JSON de estágio."""

    generator_model_id: str
    generator_version: str
    prompt_version: str
    n_speakers: int
    n_windows: int
    n_requested: int
    n_items: int
    n_windows_without_context: int
    n_windows_with_partial_context: int
    dropped: dict[str, int]
    by_region: tuple[RegionCount, ...]
    distractors_source: str
    require_provenance: bool
    n_context_windows: int
    n_alternatives: int
    n_items_per_window: int
    seed: int
    length_cue: LengthCueStats
    n_cache_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "generator_model_id": self.generator_model_id,
            "generator_version": self.generator_version,
            "prompt_version": self.prompt_version,
            "n_speakers": self.n_speakers,
            "n_windows": self.n_windows,
            "n_requested": self.n_requested,
            "n_items": self.n_items,
            "n_windows_without_context": self.n_windows_without_context,
            "n_windows_with_partial_context": self.n_windows_with_partial_context,
            "dropped": dict(sorted(self.dropped.items())),
            "by_region": [{"region": r.region, "n_items": r.n_items} for r in self.by_region],
            "distractors_source": self.distractors_source,
            "require_provenance": self.require_provenance,
            "n_context_windows": self.n_context_windows,
            "n_alternatives": self.n_alternatives,
            "n_items_per_window": self.n_items_per_window,
            "seed": self.seed,
            "length_cue": self.length_cue.to_dict(),
            "n_cache_hits": self.n_cache_hits,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> GenerationSummary:
        return GenerationSummary(
            generator_model_id=str(payload["generator_model_id"]),
            generator_version=str(payload["generator_version"]),
            prompt_version=str(payload["prompt_version"]),
            n_speakers=int(payload["n_speakers"]),
            n_windows=int(payload["n_windows"]),
            n_requested=int(payload["n_requested"]),
            n_items=int(payload["n_items"]),
            n_windows_without_context=int(payload["n_windows_without_context"]),
            n_windows_with_partial_context=int(payload["n_windows_with_partial_context"]),
            dropped={str(k): int(v) for k, v in payload["dropped"].items()},
            by_region=tuple(
                RegionCount(region=str(r["region"]), n_items=int(r["n_items"]))
                for r in payload["by_region"]
            ),
            distractors_source=str(payload["distractors_source"]),
            require_provenance=bool(payload["require_provenance"]),
            n_context_windows=int(payload["n_context_windows"]),
            n_alternatives=int(payload["n_alternatives"]),
            n_items_per_window=int(payload["n_items_per_window"]),
            seed=int(payload["seed"]),
            length_cue=LengthCueStats.from_dict(_require_length_cue(payload)),
            n_cache_hits=int(payload.get("n_cache_hits", 0)),
        )


@dataclass(frozen=True)
class GenerationOutcome:
    """Saída completa da geração: itens, trilha de exclusão e trilha de chamadas."""

    items: tuple[Item, ...]
    ledger: ExclusionLedger
    attempts: tuple[GenerationAttempt, ...]
    summary: GenerationSummary


def generate_items(
    windows: Sequence[Window],
    *,
    model: TextQA,
    config: ItemsConfig,
    region_by_speaker: Mapping[str, str] | None = None,
    cache: GenerationCache | None = None,
) -> GenerationOutcome:
    """Gera `n_items_per_window` itens por janela, com contexto da mesma entrevista.

    `model` é qualquer coisa que satisfaça `TextQA` — o `FakeTextQA` nos testes,
    um adaptador de provedor quando houver credencial. Este módulo nunca
    instancia um cliente: é isso que mantém a geração executável offline.

    A trilha de exclusão fecha por construção: `total_in` é o nº de itens
    PEDIDOS (janelas × `n_items_per_window`), e cada pedido termina em item
    retido ou em uma categoria de descarte.
    """
    ordered = sorted(windows, key=lambda w: w.window_id)
    by_interview = group_windows_by_interview(ordered)
    regions = dict(region_by_speaker or {})

    n_per_window = config.n_items_per_window
    ledger = ExclusionLedger(unit=LEDGER_UNIT, total_in=len(ordered) * n_per_window)

    items: list[Item] = []
    attempts: list[GenerationAttempt] = []
    n_without_context = 0
    n_partial_context = 0

    for window in ordered:
        interview = by_interview.get(window.speaker_code, [window])
        context = select_context_windows(
            window,
            interview,
            n_context_windows=config.distractors.n_context_windows,
            seed=config.seed,
        )
        if not context:
            n_without_context += 1
        elif len(context) < config.distractors.n_context_windows:
            n_partial_context += 1

        # Sem nenhuma outra janela da entrevista não há de onde extrair distrator
        # ancorado na mesma entrevista. Descartar aqui é mais honesto do que pedir ao gerador um
        # distrator que ele inventaria e declararia como proveniente da própria
        # janela-alvo.
        if not context and config.distractors.require_provenance:
            ledger.drop(DROP_NO_CONTEXT_WINDOWS, n_per_window)
            attempts.append(
                GenerationAttempt(
                    window_id=window.window_id,
                    speaker_code=window.speaker_code,
                    prompt="",
                    raw_text="",
                    n_requested=n_per_window,
                    n_accepted=0,
                    drop_reasons=(DROP_NO_CONTEXT_WINDOWS,) * n_per_window,
                    context_window_ids=(),
                )
            )
            continue

        prompt = render_generation_prompt(
            target_window_id=window.window_id,
            target_transcript=window.reference_text,
            context_excerpts=tuple((w.window_id, w.reference_text) for w in context),
            n_alternatives=config.n_alternatives,
            n_items=n_per_window,
            require_provenance=config.distractors.require_provenance,
            require_source_quote=config.distractors.require_source_quote,
            min_quote_words=config.distractors.min_quote_words,
        )
        # Cache antes da chamada: a resposta guardada vale exatamente para este
        # prompt e este gerador, então reusá-la é reproduzir a execução, não
        # aproximá-la. Erro nunca está em cache (ver `GenerationCache.put`), logo
        # um acerto é sempre uma chamada que deu certo.
        cache_key = GenerationCache.make_key(prompt, model) if cache is not None else ""
        cached = cache.get(cache_key) if cache is not None else None
        if cached is not None:
            result = QAResult(raw_text=cached, model_key=model.spec.key)
        else:
            result = model.answer(prompt)
            if cache is not None and not result.error:
                cache.put(cache_key, result.raw_text, window_id=window.window_id)

        reasons: list[str] = []
        accepted = 0
        if result.error:
            reasons = [DROP_MODEL_ERROR] * n_per_window
        else:
            payloads, envelope_reason = parse_generation_envelope(result.raw_text)
            if envelope_reason is not None:
                reasons = [envelope_reason] * n_per_window
            else:
                allowed = frozenset(w.window_id for w in context)
                # Inclui a janela-alvo: a alternativa CORRETA também cita, e
                # citá-la é o que impede o gerador de inventar a resposta.
                window_texts = {window.window_id: window.reference_text}
                window_texts.update({w.window_id: w.reference_text for w in context})
                assert payloads is not None  # garantido por envelope_reason is None
                for slot in range(n_per_window):
                    if slot >= len(payloads):
                        reasons.append(DROP_MISSING_ITEM)
                        continue
                    parsed, reason = validate_item_payload(
                        payloads[slot],
                        n_alternatives=config.n_alternatives,
                        target_window_id=window.window_id,
                        allowed_source_ids=allowed,
                        require_provenance=config.distractors.require_provenance,
                        window_texts=window_texts,
                        require_source_quote=config.distractors.require_source_quote,
                        min_quote_words=config.distractors.min_quote_words,
                    )
                    if reason is not None or parsed is None:
                        reasons.append(reason or DROP_BAD_ENVELOPE)
                        continue
                    items.append(
                        build_item(
                            parsed,
                            window=window,
                            index=slot + 1,
                            generator_model=model.spec.model_id,
                        )
                    )
                    accepted += 1

        for reason in reasons:
            ledger.drop(reason)
        attempts.append(
            GenerationAttempt(
                window_id=window.window_id,
                speaker_code=window.speaker_code,
                prompt=prompt,
                raw_text=result.raw_text,
                n_requested=n_per_window,
                n_accepted=accepted,
                drop_reasons=tuple(reasons),
                context_window_ids=tuple(w.window_id for w in context),
                error=result.error,
            )
        )

    items.sort(key=lambda it: it.item_id)
    ledger.kept = len(items)
    ledger.assert_balanced()

    by_region: dict[str, int] = {}
    for item in items:
        region = regions.get(item.speaker_code, "desconhecida")
        by_region[region] = by_region.get(region, 0) + 1

    summary = GenerationSummary(
        generator_model_id=model.spec.model_id,
        generator_version=model.spec.version,
        prompt_version=PROMPT_VERSION,
        n_speakers=len(by_interview),
        n_windows=len(ordered),
        n_requested=ledger.total_in,
        n_items=len(items),
        n_windows_without_context=n_without_context,
        n_windows_with_partial_context=n_partial_context,
        dropped=dict(ledger.dropped),
        by_region=tuple(RegionCount(region=r, n_items=n) for r, n in sorted(by_region.items())),
        distractors_source=config.distractors.source,
        require_provenance=config.distractors.require_provenance,
        n_context_windows=config.distractors.n_context_windows,
        n_alternatives=config.n_alternatives,
        n_items_per_window=n_per_window,
        seed=config.seed,
        length_cue=length_cue_stats(
            items, region_by_speaker=regions, n_alternatives=config.n_alternatives
        ),
        n_cache_hits=cache.n_hits if cache is not None else 0,
    )
    return GenerationOutcome(
        items=tuple(items),
        ledger=ledger,
        attempts=tuple(attempts),
        summary=summary,
    )


def with_filter_status(item: Item, *, status: str, reason: str = "") -> Item:
    """Devolve uma cópia do item com a trilha do filtro preenchida.

    `Item` é frozen de propósito: a trilha de vida do item (`filter_status`,
    `review_status`) só muda por substituição explícita, nunca por mutação em
    algum ponto distante do pipeline.
    """
    return replace(item, filter_status=status, filter_reason=reason)
