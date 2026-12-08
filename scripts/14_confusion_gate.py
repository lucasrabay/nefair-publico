#!/usr/bin/env python
"""Portão de fumaça do controle textual sobre os itens `mcq-v4`.

Uso:
    uv run scripts/14_confusion_gate.py --config configs/items.yaml \
        --models configs/models.yaml --fake
    uv run scripts/14_confusion_gate.py --config configs/items.yaml \
        --models configs/models.yaml

O QUE ESTE PORTÃO DECIDE. Os três modelos de texto recebem a pergunta e as duas
alternativas **sem áudio e sem transcrição**. Item que o modelo acerta nessas
condições não mede compreensão de fala: mede conhecimento prévio ou pista de
formato. A taxa de descarte é, portanto, a medida de quanto o mecanismo de
distrator vazou — e é ela, não o resultado final, que diz se a `mcq-v4` presta.

OS TRÊS NÚMEROS QUE SE LEEM LADO A LADO:

- **90,8%** — taxa de descarte da `mcq-v1` (109 de 120 itens do piloto). O
  distrator vinha de outra janela e virava não-sequitur: quem lia a pergunta o
  eliminava sem ouvir nada. É o desastre a bater.
- **12,5%** — a linha de base de ACASO deste portão, CALCULADA por
  `items.filter.chance_pass_probability` e não repetida como constante. Com duas
  alternativas e o critério `3-de-3`, um item que de fato exige a fala cai por
  puro azar com probabilidade 0,125. É a fração irredutível de perda, e sem ela
  ao lado a taxa observada não é interpretável. (A `mcq-v1` tinha 0,156, com
  quatro alternativas e `2-de-3` — por isso as duas taxas se comparam.)
- **a taxa nova.** Perto de 12,5% o mecanismo funcionou; perto de 90,8% falhou
  como as duas tentativas anteriores.

POR QUE O CRITÉRIO É `3-de-3` E NÃO O `2-de-3` DO BLOCO `text_filter`. O `2` foi
escolhido para quatro alternativas. Com duas ele vale 0,500: o portão passaria a
derrubar metade dos itens VÁLIDOS por azar, e uma taxa de 50% não distinguiria
"o mecanismo falhou" de "o critério está errado". O valor vive em
`items.confusion.text_filter_discard_if_correct_at_least`. As mesmas respostas
decidem os dois critérios, então o relatório traz os **dois** — o segundo é de
graça e mostra o quanto o veredito depende dessa escolha.

O que este script NÃO faz: não mede `Delta_ASR`, não roda o runner da trilha de
compreensão.
Ele entrega o número do portão e o CUSTO PROJETADO daquela medição, para que a
decisão do próximo passo seja tomada com os dois na mão.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nefair.config import (  # noqa: E402
    ItemsConfig,
    assert_no_placeholders,
    load_dotenv,
    load_items_config,
    load_models_config,
    validate_cross_config,
)
from nefair.items.filter import (  # noqa: E402
    FilterCache,
    FilterOutcome,
    ItemFilterDecision,
    apply_text_filter,
    chance_pass_probability,
)
from nefair.items.generate import item_from_dict, length_cue_stats  # noqa: E402
from nefair.models.base import ModelSpec, QAResult, TextQA  # noqa: E402
from nefair.models.prompts import PROMPT_VERSION, render_answer_prompt  # noqa: E402
from nefair.schema import Item, read_jsonl, write_jsonl  # noqa: E402

GATE_FILENAME = "confusion_gate_v4.json"
RUNS_FILENAME = "confusion_gate_runs_v4.jsonl"
GATED_ITEMS_FILENAME = "confusion_items_gated_v4.jsonl"

# As duas taxas de referência, do piloto `mcq-v1`. São constantes porque são
# resultado já medido, não parâmetro: o número que este script calcula é outro.
# O detalhamento por modelo e por região entra junto porque é com ele que o
# diagnóstico novo se compara.
MCQ_V1_DISCARD_RATE = 109 / 120
MCQ_V1_BY_MODEL: Mapping[str, float] = {
    "google_text": 0.758,
    "openai_text": 0.700,
    "qwen_text": 0.650,
}
MCQ_V1_BY_REGION: Mapping[str, float] = {"NE": 0.883, "SE": 0.933}
# Pista de comprimento: `mcq-v1` 45,8% sobre 25% de acaso; a `mcq-v3` corrigiu
# para 25,0%. Com duas alternativas o acaso passa a ser 50%.
MCQ_V1_LENGTH_CUE_RATE = 0.458
MCQ_V3_LENGTH_CUE_RATE = 0.250

# Preço de tabela por milhão de tokens, por `model_id`. **DECLARADO, não
# medido**: o único número que os artefatos deste script provam é a contagem de
# tokens, que vem do `usage` do próprio provedor. O valor em dólar é essa
# contagem vezes a tabela abaixo, e a fatura é a autoridade final.
#
# `None` significa "preço não verificado", e NUNCA é tratado como
# zero: o total em dólar sai parcial e o relatório nomeia os modelos que
# ficaram de fora. Um zero silencioso aqui transformaria orçamento desconhecido
# em orçamento gratuito, que é o erro de leitura mais caro possível.
PRICES_USD_PER_MILLION: Mapping[str, Mapping[str, float | None]] = {
    # Preço de tabela da OpenAI para este snapshot, estável desde o lançamento.
    "gpt-4o-2024-11-20": {"input": 2.50, "output": 10.00},
    # Preço não verificado: não foi conferido contra o painel do provedor e por
    # isso não é afirmado aqui. Preencher com a tabela da Google AI Studio / da
    # Novita antes de citar dólar no texto.
    "gemini-3.8-flash": {"input": None, "output": None},
    "qwen/qwen3-omni-30b-a3b-thinking": {"input": None, "output": None},
}


# --------------------------------------------------------------------------- #
# Contabilidade de consumo
# --------------------------------------------------------------------------- #
@dataclass
class MeteredTextQA:
    """Envelope que CONTA o consumo de um `TextQA` sem alterar o que ele faz.

    `items/filter.py` é reusado inteiro e sem alteração, e ele não persiste
    `usage` — o `FilterRun` guarda a resposta, não a fatura. Em vez de mexer no
    filtro (que é a base dos números já publicados do piloto v1/v3), o consumo é
    medido na borda: cada chamada passa por aqui, o `QAResult` é devolvido
    intacto e os totais ficam neste objeto.

    `spec` é uma propriedade que devolve o spec do cliente de dentro, e isso é
    load-bearing: `FilterCache.make_key` hasheia `model.spec.fingerprint()`, e um
    spec diferente faria o envelope invalidar o cache do filtro — a execução
    pagaria de novo por tudo só por estar sendo medida.

    `n_prompt_chars` existe para a PROJEÇÃO: com os caracteres enviados e os
    tokens de entrada cobrados, a razão caracteres/token deste provedor sai
    medida, e a projeção do `Delta_ASR` (cujo prompt carrega a transcrição e é
    ~2x maior) deixa de ser chute.

    O que este contador NÃO vê: a chamada servida pelo cache nunca chega aqui.
    Isso é correto para "quanto esta execução pagou" — acerto de cache é de graça
    — mas significa que uma reexecução com cache cheio mede zero. O relatório
    carrega `n_cache_hits` ao lado, para que um zero nunca se leia como "saiu de
    graça" quando foi "já tinha sido pago".
    """

    inner: TextQA
    n_calls: int = 0
    n_prompt_chars: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Chamadas em que o provedor não reportou contagem: sem isto, um provedor
    # mudo faria o custo medido parecer baixo em vez de parecer incompleto.
    n_missing_usage: int = 0
    finish_reasons: Counter[str] = field(default_factory=Counter)

    @property
    def spec(self) -> ModelSpec:
        return self.inner.spec

    def answer(self, prompt: str) -> QAResult:
        result = self.inner.answer(prompt)
        self.n_calls += 1
        self.n_prompt_chars += len(prompt)
        usage = dict(result.usage)
        if "input_tokens" in usage or "output_tokens" in usage:
            self.input_tokens += int(usage.get("input_tokens", 0))
            self.output_tokens += int(usage.get("output_tokens", 0))
        else:
            self.n_missing_usage += 1
        self.finish_reasons[result.finish_reason or "(vazio)"] += 1
        return result

    @property
    def chars_per_input_token(self) -> float | None:
        """Razão MEDIDA caracteres/token de entrada, ou `None` sem amostra."""
        if self.n_calls == 0 or self.input_tokens == 0:
            return None
        return self.n_prompt_chars / self.input_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "n_calls_pagas": self.n_calls,
            "n_prompt_chars": self.n_prompt_chars,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "n_sem_usage": self.n_missing_usage,
            "chars_por_token_de_entrada": self.chars_per_input_token,
            "output_tokens_por_chamada": (
                self.output_tokens / self.n_calls if self.n_calls else None
            ),
            "finish_reasons": dict(sorted(self.finish_reasons.items())),
        }


def usd_cost(model_id: str, *, input_tokens: int, output_tokens: int) -> float | None:
    """Custo em dólar, ou `None` quando o preço do modelo não foi verificado.

    `None` propaga de propósito: o chamador soma só o que é somável e nomeia o
    resto. Ver a nota de `PRICES_USD_PER_MILLION`.
    """
    price = PRICES_USD_PER_MILLION.get(model_id)
    if price is None or price.get("input") is None or price.get("output") is None:
        return None
    return (
        input_tokens * float(price["input"]) + output_tokens * float(price["output"])
    ) / 1_000_000


# --------------------------------------------------------------------------- #
# Estratos de pergunta (diagnóstico)
# --------------------------------------------------------------------------- #
# Dois formatos de enunciado saíram do gerador `mcq-v4`, e a previsão deixada
# pela construção dos itens é que o vazamento residual se concentre no primeiro:
# quando a pergunta cita os VIZINHOS da palavra-alvo e esses vizinhos formam
# colocação (`pão` antes de `francês`), o conhecimento de mundo entrega a
# resposta sem a fala.
#
# A classificação é HEURÍSTICA e feita aqui por expressão regular: não existe
# campo `formato` no item, e inferi-lo depois é o que há. Os dois padrões são
# declarados abaixo para que a contagem seja refazível e contestável.
STRATUM_ANCHOR = "ancora_de_vizinho"
STRATUM_CLOZE = "moldura_cloze_sem_ancora"
STRATUM_CONTENT = "conteudo"
QUESTION_STRATA: tuple[str, ...] = (STRATUM_ANCHOR, STRATUM_CLOZE, STRATUM_CONTENT)

# "logo depois de X", "imediatamente antes de Y": o enunciado dá a posição.
# `antes`/`depois` SOZINHOS não contam -- eles aparecem como conectivo narrativo
# em pergunta de conteúdo ("o que a família fez depois de se mudar?"),
# e contá-los classificaria 8 perguntas de conteúdo como posicionais.
_RE_ANCHOR = re.compile(r"\b(logo|imediatamente)\s+(depois|apos|após|antes)\b", re.IGNORECASE)
# "que palavra o falante usa...": moldura de lacuna, sem citar vizinho.
_RE_CLOZE = re.compile(r"\b(que|qual)\s+(palavra|termo|express)", re.IGNORECASE)


def classify_question(question: str) -> str:
    """Estrato do enunciado: âncora de vizinho, moldura cloze ou conteúdo."""
    if _RE_ANCHOR.search(question):
        return STRATUM_ANCHOR
    if _RE_CLOZE.search(question):
        return STRATUM_CLOZE
    return STRATUM_CONTENT


def discard_by_question_stratum(
    items: Sequence[Item], decisions: Sequence[ItemFilterDecision]
) -> list[dict[str, Any]]:
    """Taxa de descarte por estrato de enunciado, na ordem fixa de `QUESTION_STRATA`."""
    discarded = {d.item_id: d.discarded for d in decisions}
    counts: dict[str, list[int]] = {s: [0, 0] for s in QUESTION_STRATA}
    for item in items:
        bucket = counts[classify_question(item.question)]
        bucket[0] += 1
        bucket[1] += int(bool(discarded.get(item.item_id)))
    return [
        {
            "estrato": stratum,
            "n_items": counts[stratum][0],
            "n_descartados": counts[stratum][1],
            "taxa_de_descarte": (
                counts[stratum][1] / counts[stratum][0] if counts[stratum][0] else None
            ),
        }
        for stratum in QUESTION_STRATA
    ]


# --------------------------------------------------------------------------- #
# Entradas
# --------------------------------------------------------------------------- #
def load_region_by_speaker(path: Path) -> dict[str, str]:
    """`speaker_code` → região, do JSON de pares selecionados do script 13.

    A região NÃO vem de `items_stage_summaries.json` (que é do piloto v1/v3, com
    outros 12 falantes): usar aquele mapa deixaria os 62 falantes da `mcq-v4` em
    `desconhecida` e a taxa de descarte por região — uma das ameaças ao desenho
    que este portão existe para medir — sairia vazia.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["speaker_code"]): str(row["region"]) for row in payload}


def load_transcripts(windows_path: Path, hypotheses_path: Path) -> dict[str, dict[str, str]]:
    """`window_id` → {`reference`, `asr`}, para dimensionar o prompt da avaliação.

    Só os TAMANHOS destes textos importam aqui: eles são o que faz o prompt da
    avaliação ser ~2x o do portão, e projetar o `Delta_ASR` com o prompt do portão
    subestimaria o orçamento pela metade.
    """
    import pandas as pd

    frame = pd.read_parquet(windows_path, columns=["window_id", "reference_text"])
    out: dict[str, dict[str, str]] = {
        str(row["window_id"]): {"reference": str(row["reference_text"]), "asr": ""}
        for row in frame.to_dict("records")
    }
    for line in hypotheses_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            window_id = str(payload["window_id"])
            if window_id in out:
                out[window_id]["asr"] = str(payload["text"])
    return out


def load_build_filter_models() -> Any:
    """Reusa `build_filter_models` de `scripts/04_text_only_filter.py`.

    Via `importlib` porque o nome do arquivo começa com dígito e não é
    identificador de módulo válido. Copiar a função para cá seria pior: ela
    carrega a decisão de SOBRESCREVER a temperatura do `models.yaml` pela do
    `items.yaml` (o controle textual precisa de amostragem; a avaliação roda a
    temperatura 0),
    e duas cópias dessa decisão podem divergir sem que teste nenhum perceba — é
    o mesmo argumento pelo qual `items/filter.py` reusa o `call_with_retry` do
    runner em vez de ter a segunda política de retry.
    """
    path = Path(__file__).resolve().parent / "04_text_only_filter.py"
    spec = importlib.util.spec_from_file_location("nefair_script_04_text_only_filter", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Não foi possível carregar {path} para reusar `build_filter_models`.")
    module = importlib.util.module_from_spec(spec)
    # Registrar ANTES de executar não é cerimônia: `@dataclass` resolve as
    # anotações consultando `sys.modules[cls.__module__]`, e sem a entrada o
    # módulo carregado assim estoura com `AttributeError: 'NoneType'` no primeiro
    # dataclass de topo. O `04` hoje não tem nenhum, então o erro só apareceria
    # no dia em que alguém acrescentasse um -- longe daqui e sem relação aparente.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build_filter_models


# --------------------------------------------------------------------------- #
# Projeção do custo da avaliação sobre os itens
# --------------------------------------------------------------------------- #
def project_delta_asr(
    kept: Sequence[Item],
    meters: Mapping[str, MeteredTextQA],
    *,
    eval_model_keys: Sequence[str],
    conditions: Sequence[str],
    transcripts: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any]:
    """Custo projetado da medição completa do `Delta_ASR`, em dois níveis.

    `n_calls` é direto: itens sobreviventes × modelos pareados × condições.

    O custo por chamada **não** é: o prompt da avaliação carrega a transcrição
    (hipótese do ASR na condição `asr`, referência humana na `reference`), e o do
    portão não carrega nada. Projetar com o consumo do portão subestimaria o
    orçamento por volta da metade. Então a projeção sai nas duas formas:

    - `ingenua` — itens × modelos × condições × consumo medido por chamada do
      portão. É PISO, e está aqui porque é a conta mais direta;
    - `com_transcricao` — os prompts reais da avaliação são montados para cada item
      sobrevivente em cada condição, e os caracteres resultantes são convertidos
      em tokens pela razão caracteres/token MEDIDA de cada provedor nesta
      execução. Depende das janelas e das transcrições do ASR; sem elas sai `None`
      com o motivo nomeado, nunca um número inventado.

    Os tokens de saída são projetados pela média medida por chamada do mesmo
    modelo: a tarefa é a mesma (devolver uma letra) nas duas etapas.
    """
    n_calls_per_model = len(kept) * len(conditions)
    naive: dict[str, Any] = {}
    detailed: dict[str, Any] = {}
    missing_price: list[str] = []

    for key in sorted(eval_model_keys):
        meter = meters.get(key)
        if meter is None or meter.n_calls == 0:
            naive[key] = {
                "n_calls": n_calls_per_model,
                "motivo": "sem consumo medido nesta execucao",
            }
            detailed[key] = dict(naive[key])
            continue
        model_id = meter.spec.model_id
        in_per_call = meter.input_tokens / meter.n_calls
        out_per_call = meter.output_tokens / meter.n_calls
        # Registrado AQUI, e não só no ramo detalhado: o modelo sem preço
        # verificado tem de ser nomeado mesmo quando a projeção com transcrição
        # não sai, senão uma soma parcial passaria por total.
        if usd_cost(model_id, input_tokens=1, output_tokens=1) is None:
            missing_price.append(f"{key} ({model_id})")

        naive_in = round(in_per_call * n_calls_per_model)
        naive_out = round(out_per_call * n_calls_per_model)
        naive[key] = {
            "model_id": model_id,
            "n_calls": n_calls_per_model,
            "input_tokens": naive_in,
            "output_tokens": naive_out,
            "usd": usd_cost(model_id, input_tokens=naive_in, output_tokens=naive_out),
        }

        ratio = meter.chars_per_input_token
        if transcripts is None or ratio is None:
            detailed[key] = {
                "model_id": model_id,
                "n_calls": n_calls_per_model,
                "input_tokens": None,
                "output_tokens": None,
                "usd": None,
                "motivo": (
                    "sem janelas e transcricoes do ASR para montar o prompt com transcricao"
                    if transcripts is None
                    else "provedor nao reportou tokens de entrada; sem razao chars/token"
                ),
            }
            continue

        chars = 0
        n_without_transcript = 0
        for item in kept:
            texts = transcripts.get(item.window_id)
            for condition in conditions:
                transcript = (texts or {}).get(condition, "")
                if not transcript:
                    n_without_transcript += 1
                chars += len(
                    render_answer_prompt(
                        question=item.question,
                        alternative_texts=[alt.text for alt in item.alternatives],
                        transcript=transcript,
                        audio_provided=False,
                    )
                )
        projected_in = round(chars / ratio)
        projected_out = round(out_per_call * n_calls_per_model)
        detailed[key] = {
            "model_id": model_id,
            "n_calls": n_calls_per_model,
            "n_prompt_chars": chars,
            "chars_por_token_medido": ratio,
            "input_tokens": projected_in,
            "output_tokens": projected_out,
            "usd": usd_cost(model_id, input_tokens=projected_in, output_tokens=projected_out),
            "n_calls_sem_transcricao": n_without_transcript,
        }

    def _sum_usd(block: Mapping[str, Any]) -> float | None:
        values = [row.get("usd") for row in block.values() if row.get("usd") is not None]
        return sum(values) if values else None

    return {
        "modelos_avaliados": sorted(eval_model_keys),
        "condicoes": list(conditions),
        "n_items_sobreviventes": len(kept),
        "n_calls_total": n_calls_per_model * len(eval_model_keys),
        "ingenua": naive,
        "com_transcricao": detailed,
        "usd_parcial_ingenua": _sum_usd(naive),
        "usd_parcial_com_transcricao": _sum_usd(detailed),
        # Nomeados em vez de somados como zero: ver `PRICES_USD_PER_MILLION`.
        "modelos_sem_preco_verificado": sorted(set(missing_price)),
    }


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #
def gate_payload(
    *,
    config: ItemsConfig,
    primary: FilterOutcome,
    secondary: FilterOutcome,
    items_measured: Sequence[Item],
    n_items_available: int,
    regions: Mapping[str, str],
    meters: Mapping[str, MeteredTextQA],
    n_cache_hits_primary: int,
    projection: Mapping[str, Any],
    sources: Mapping[str, str],
) -> dict[str, Any]:
    """Tudo que o portão decidiu, num dicionário pronto para `json.dump`.

    Sem campo de relógio: a convenção do repositório é que o JSON de sumário
    seja comparável byte a byte entre execuções e que o carimbo de tempo viva só
    no relatório em markdown. O que de fato varia entre duas execuções é o
    consumo (a segunda não paga nada), e isso está declarado em
    `custo.observacao`.
    """
    confusion = config.confusion
    n_runs = config.text_filter.n_runs
    k_primary = confusion.text_filter_discard_if_correct_at_least
    k_secondary = config.text_filter.discard_if_correct_at_least
    n_alternatives = confusion.n_alternatives

    cue = length_cue_stats(items_measured, region_by_speaker=regions, n_alternatives=n_alternatives)

    def _criterion(outcome: FilterOutcome, k: int) -> dict[str, Any]:
        summary = outcome.summary
        chance = chance_pass_probability(
            n_runs=n_runs, n_correct_at_least=k, n_alternatives=n_alternatives
        )
        return {
            "discard_if_correct_at_least": k,
            "n_runs": n_runs,
            "n_alternatives": n_alternatives,
            "acaso_calculado": chance,
            "n_items": summary.n_items_in,
            "n_retidos": summary.n_kept,
            "n_descartados": summary.n_discarded,
            "taxa_de_descarte": summary.discard_rate,
            # Quanto da taxa observada excede o que o azar explica. Negativo
            # significa que o portão descartou MENOS do que o acaso derrubaria.
            "excesso_sobre_o_acaso_pp": 100.0 * (summary.discard_rate - chance),
            "por_modelo": [
                {
                    "model_key": row.model_key,
                    "n_items": row.n_items,
                    "n_derrubaria": row.n_triggering,
                    "taxa": row.trigger_rate,
                    "taxa_mcq_v1": MCQ_V1_BY_MODEL.get(row.model_key),
                }
                for row in summary.by_model
            ],
            "por_regiao": [
                {
                    "region": row.region,
                    "n_items": row.n_items,
                    "n_descartados": row.n_discarded,
                    "taxa": row.discard_rate,
                    "taxa_mcq_v1": MCQ_V1_BY_REGION.get(row.region),
                }
                for row in summary.by_region
            ],
            "por_estrato_de_pergunta": discard_by_question_stratum(
                items_measured, outcome.decisions
            ),
        }

    by_region = {row.region: row for row in primary.summary.by_region}
    gap_pp = None
    if {"NE", "SE"} <= set(by_region):
        gap_pp = 100.0 * (by_region["NE"].discard_rate - by_region["SE"].discard_rate)

    custo_medido = {
        "por_modelo": {key: meters[key].to_dict() for key in sorted(meters)},
        "n_calls_pagas": sum(m.n_calls for m in meters.values()),
        "n_cache_hits": n_cache_hits_primary,
        "input_tokens": sum(m.input_tokens for m in meters.values()),
        "output_tokens": sum(m.output_tokens for m in meters.values()),
        "usd_parcial": None,
        "modelos_sem_preco_verificado": [],
        "observacao": (
            "Custo desta EXECUÇÃO. Chamada servida pelo cache não passa pelo contador, "
            "então uma reexecução com cache cheio mede zero -- `n_cache_hits` ao lado "
            "diz se o zero é 'saiu de graça' ou 'já tinha sido pago'. Os tokens vêm do "
            "`usage` do provedor; o dólar vem da tabela declarada em "
            "`PRICES_USD_PER_MILLION` e a fatura é a autoridade final."
        ),
    }
    usd_values: list[float] = []
    missing: list[str] = []
    for key, meter in sorted(meters.items()):
        value = usd_cost(
            meter.spec.model_id,
            input_tokens=meter.input_tokens,
            output_tokens=meter.output_tokens,
        )
        if value is None:
            missing.append(f"{key} ({meter.spec.model_id})")
        else:
            usd_values.append(value)
    custo_medido["usd_parcial"] = sum(usd_values) if usd_values else None
    custo_medido["modelos_sem_preco_verificado"] = missing

    return {
        "prompt_version": PROMPT_VERSION,
        "fontes": dict(sorted(sources.items())),
        "cobertura": {
            "n_items_disponiveis": n_items_available,
            "n_items_medidos": len(items_measured),
            "n_items_de_fora": n_items_available - len(items_measured),
            "selecao": (
                "todos os itens entraram"
                if n_items_available == len(items_measured)
                else "primeiros N por `item_id` em ordem estável (`--max-items`)"
            ),
        },
        "modelos_do_portao": list(config.text_filter.models),
        "temperatura": config.text_filter.temperature,
        "seed": config.text_filter.seed,
        "any_model_discards": config.text_filter.any_model_discards,
        "shuffle_alternatives": config.text_filter.shuffle_alternatives,
        # O veredito. `criterio_primario` é o do YAML (`3-de-3`); o secundário é
        # o valor pensado para quatro alternativas, mostrado para que se veja o
        # quanto o número depende dessa escolha.
        "criterio_primario": _criterion(primary, k_primary),
        "criterio_secundario": _criterion(secondary, k_secondary),
        "comparacao": {
            "mcq_v1_taxa_de_descarte": MCQ_V1_DISCARD_RATE,
            "mcq_v1_n_items": 120,
            "mcq_v1_n_descartados": 109,
            "mcq_v1_acaso": chance_pass_probability(
                n_runs=3, n_correct_at_least=2, n_alternatives=4
            ),
            "mcq_v4_acaso": chance_pass_probability(
                n_runs=n_runs, n_correct_at_least=k_primary, n_alternatives=n_alternatives
            ),
            "mcq_v4_taxa_de_descarte": primary.summary.discard_rate,
        },
        "lacuna_regional_pp": gap_pp,
        "execucoes": {
            "n_total": primary.summary.n_total_runs,
            "n_nao_interpretaveis": primary.summary.n_unparsed_runs,
            "n_falhas_de_provedor": primary.summary.n_error_runs,
            # Contadas À PARTE e jamais imputadas: `run_filter_for_item` conta
            # `is_correct=None` como "não acertou" para efeito do critério (o
            # filtro é conservador, na dúvida mantém o item), mas o número fica
            # visível aqui porque é ele que diz se um veredito está incompleto.
            "nao_interpretaveis_por_modelo": {
                key: sum(1 for r in primary.runs if r.model_key == key and r.parsed_label is None)
                for key in sorted(config.text_filter.models)
            },
            "falhas_por_modelo": {
                key: sum(1 for r in primary.runs if r.model_key == key and r.error)
                for key in sorted(config.text_filter.models)
            },
        },
        "pista_de_comprimento": {
            "n_items": cue.n_items,
            "n_correta_mais_longa": cue.n_correct_longest,
            "n_empates": cue.n_ties,
            "taxa": cue.rate,
            "acaso": cue.chance,
            "taxa_mcq_v1": MCQ_V1_LENGTH_CUE_RATE,
            "taxa_mcq_v3": MCQ_V3_LENGTH_CUE_RATE,
            "por_regiao": [
                {
                    "region": r.region,
                    "n_items": r.n_items,
                    "n_correta_mais_longa": r.n_correct_longest,
                }
                for r in cue.by_region
            ],
        },
        "custo_medido": custo_medido,
        "custo_projetado_delta_asr": dict(projection),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Portão de fumaça do controle textual (mcq-v4).")
    parser.add_argument("--config", required=True, type=Path, help="YAML de itens.")
    parser.add_argument("--models", required=True, type=Path, help="YAML de modelos.")
    parser.add_argument(
        "--items", type=Path, default=None, help="Default: `items.confusion.items_path`."
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path("outputs/confusion_pairs_v4.json"),
        help="Pares selecionados do script 13; fonte do mapa falante → região.",
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
    )
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--fake", action="store_true", help="LLMs falsos determinísticos.")
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help=(
            "Teto de itens medidos, para caber no orçamento. O corte é os "
            "primeiros N por `item_id` em ordem estável, e o nº de itens de fora "
            "vai declarado no artefato -- truncagem silenciosa se leria como "
            "cobertura total."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignora o cache do portão e rechama os modelos (volta a MEDIR o custo).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env)
    items_config = load_items_config(args.config)
    models_config = load_models_config(args.models)
    validate_cross_config(items_config, models_config)
    confusion = items_config.confusion
    if not args.fake:
        assert_no_placeholders(
            {
                f"models.specs.{key}": models_config.specs[key]
                for key in items_config.text_filter.models
            }
        )

    out = Path(args.outputs)
    items_path = args.items or Path(confusion.items_path)
    if not items_path.is_file():
        raise SystemExit(
            f"Itens não encontrados em {items_path}. Rode `scripts/13_build_confusion_items.py`."
        )
    if not args.pairs.is_file():
        raise SystemExit(
            f"Pares não encontrados em {args.pairs}: sem eles não há mapa falante → região, "
            "e a taxa de descarte por região sairia toda em `desconhecida`."
        )

    all_items = tuple(
        sorted((item_from_dict(row) for row in read_jsonl(items_path)), key=lambda it: it.item_id)
    )
    if not all_items:
        raise SystemExit(f"{items_path} está vazio: não há o que filtrar.")
    n_available = len(all_items)
    items = all_items[: args.max_items] if args.max_items else all_items
    regions = load_region_by_speaker(args.pairs)

    n_alternatives = {it.n_alternatives for it in items}
    if n_alternatives != {confusion.n_alternatives}:
        raise SystemExit(
            f"Itens com {sorted(n_alternatives)} alternativa(s), mas "
            f"`items.confusion.n_alternatives` = {confusion.n_alternatives}. A linha de "
            "base de acaso do portão depende desse número; medir com um e reportar o "
            "outro produziria uma taxa ininterpretável."
        )

    # O controle textual destes itens roda com CRITÉRIO E CACHE próprios (ver o bloco
    # `confusion` do YAML). Todo o resto -- modelos, temperatura, nº de execuções,
    # semente, embaralhamento -- é o mesmo `text_filter` do piloto, de propósito:
    # é o que faz as duas taxas se compararem.
    gate_filter = replace(
        items_config.text_filter,
        discard_if_correct_at_least=confusion.text_filter_discard_if_correct_at_least,
        cache_path=confusion.text_filter_cache_path,
    )
    chance = chance_pass_probability(
        n_runs=gate_filter.n_runs,
        n_correct_at_least=gate_filter.discard_if_correct_at_least,
        n_alternatives=confusion.n_alternatives,
    )
    # O critério herdado do bloco `text_filter` (pensado para 4 alternativas),
    # reportado ao lado para que o quanto o veredito depende dessa escolha fique
    # visível em vez de ficar implícito.
    k_secondary = items_config.text_filter.discard_if_correct_at_least
    chance_secondary = chance_pass_probability(
        n_runs=gate_filter.n_runs,
        n_correct_at_least=k_secondary,
        n_alternatives=confusion.n_alternatives,
    )
    n_calls = len(items) * len(items_config.text_filter.models) * gate_filter.n_runs
    print(
        f"[info] {len(items)} de {n_available} item(ns) | "
        f"{len(items_config.text_filter.models)} modelo(s) x {gate_filter.n_runs} execuções "
        f"= {n_calls} chamada(s) no máximo (o cache abate as já pagas)"
    )
    print(
        f"[info] critério {gate_filter.discard_if_correct_at_least}-de-{gate_filter.n_runs} "
        f"com {confusion.n_alternatives} alternativas: acaso calculado = {chance:.6f} "
        f"(mcq-v1: 0,156 de acaso e {MCQ_V1_DISCARD_RATE:.3f} de descarte observado)"
    )

    if args.fake:
        # A taxa do caminho falso NÃO é previsão da taxa real, e a diferença é
        # grande o bastante para merecer aviso. `FakeTextQA` é determinístico no
        # PROMPT; com duas alternativas só existem dois prompts por item (as
        # duas ordens), então as três execuções correlacionam fortemente em vez
        # de serem três amostras. A conta: o modelo falso passa no `3-de-3`
        # quando acerta as duas ordens (1/4) ou quando acerta uma e as três
        # permutações caem nela (1/2 x 1/8), ou seja ~0,31 por modelo -- contra
        # os 0,125 de um respondente de fato aleatório. Com três modelos isso
        # vira ~0,67 de descarte sem vazamento nenhum.
        print(
            "[ATENCAO] `--fake` exercita o caminho, não estima o portão: o modelo falso é "
            "determinístico no prompt e com 2 alternativas as 3 execuções correlacionam, "
            "inflando a taxa de ~0,125 para ~0,31 por modelo. Não cite este número."
        )
    # `n_alternatives` do config é 4 (mecanismo v1/v3); aqui são 2. Sem o
    # `replace`, no caminho `--fake` os modelos falsos sorteariam entre quatro
    # rótulos, responderiam `C`/`D` a um item de duas alternativas e o filtro
    # contaria tudo como não interpretável -- um caminho de desenvolvimento que
    # nunca descarta nada e portanto nunca testa o portão.
    build_filter_models = load_build_filter_models()
    raw_models = build_filter_models(
        replace(items_config, n_alternatives=confusion.n_alternatives),
        models_config,
        fake=args.fake,
    )
    meters = {key: MeteredTextQA(inner=model) for key, model in raw_models.items()}

    # O cache vive sob `--outputs`, e não no caminho literal do YAML, pela mesma
    # convenção de `scripts/04_text_only_filter.py`. Não é detalhe: sem isto uma
    # execução `--fake` apontada para outra pasta ainda escreveria no arquivo de
    # produção. As respostas falsas não seriam LIDAS como verdadeiras (o
    # `fingerprint` do spec falso entra na chave e nenhuma bate), mas poluiriam
    # com 693 linhas o artefato que registra o que foi realmente pago.
    cache_path = out / Path(gate_filter.cache_path).name
    cache = FilterCache.load(cache_path, enabled=not args.no_resume)
    primary = apply_text_filter(items, meters, gate_filter, region_by_speaker=regions, cache=cache)
    n_cache_hits_primary = cache.n_hits
    n_calls_paid = sum(m.n_calls for m in meters.values())

    # SEGUNDA PASSADA, de graça: as MESMAS respostas decidem o critério `2-de-3`
    # herdado do bloco `text_filter`. Ela roda pelo `apply_text_filter` em vez de
    # recontar o veredito à mão para que exista uma só implementação da regra de
    # descarte -- recontá-la aqui é como as duas se tornariam diferentes. O cache
    # já está em memória, então nenhuma chamada nova é feita, e isso é conferido
    # abaixo em vez de ser suposto.
    secondary = apply_text_filter(
        items,
        meters,
        replace(gate_filter, discard_if_correct_at_least=k_secondary),
        region_by_speaker=regions,
        cache=cache,
    )
    # Chamada nova na segunda passada só acontece por um motivo: a chamada
    # correspondente FALHOU na primeira e, por política do `FilterCache`, não
    # entrou no cache — justamente para que a retomada a retente. Então isto é
    # AVISO, e não erro fatal: morrer aqui jogaria fora os artefatos de uma
    # passada inteira já paga por causa de um 429. O número vai para o relatório
    # porque ele muda a leitura do custo medido.
    n_calls_extra = sum(m.n_calls for m in meters.values()) - n_calls_paid
    if n_calls_extra:
        print(
            f"[ATENCAO] a segunda passada fez {n_calls_extra} chamada(s) nova(s): são as que "
            "falharam na primeira e por isso não entraram no cache. O custo medido inclui as "
            "duas tentativas, e os vereditos desses itens estão incompletos."
        )

    transcripts: dict[str, dict[str, str]] | None = None
    if args.windows.is_file() and args.transcriptions.is_file():
        transcripts = load_transcripts(args.windows, args.transcriptions)
    else:
        print(
            f"[ATENCAO] {args.windows} ou {args.transcriptions} ausente: a projeção do "
            "Delta_ASR sai só na forma ingênua (piso), porque sem as transcrições não há "
            "como dimensionar o prompt da avaliação."
        )

    # Modelos que de fato entram na decomposição `Delta_ASR`: a ponta de cascata
    # de cada família PAREADA. A OpenAI saiu do pareamento (nenhum modelo dela
    # cobre áudio e texto), então ela não aparece aqui mesmo tendo entrado no
    # portão como controle textual.
    eval_model_keys = [pair.cascade for pair in models_config.paired]
    projection = project_delta_asr(
        primary.kept_items,
        meters,
        eval_model_keys=eval_model_keys,
        conditions=("asr", "reference"),
        transcripts=transcripts,
    )

    payload = gate_payload(
        config=items_config,
        primary=primary,
        secondary=secondary,
        items_measured=items,
        n_items_available=n_available,
        regions=regions,
        meters=meters,
        n_cache_hits_primary=n_cache_hits_primary,
        projection=projection,
        sources={
            "itens": str(items_path),
            "pares": str(args.pairs),
            "janelas": str(args.windows) if transcripts is not None else "(ausente)",
            "hipoteses": str(args.transcriptions) if transcripts is not None else "(ausente)",
            "modelos": str(args.models),
        },
    )

    write_jsonl(out / RUNS_FILENAME, primary.runs)
    write_jsonl(out / GATED_ITEMS_FILENAME, primary.items)
    gate_path = out / GATE_FILENAME
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(
        json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n".join(primary.ledger.to_markdown()))
    print(
        f"[PORTAO] taxa de descarte = {primary.summary.discard_rate:.4f} "
        f"({primary.summary.n_discarded}/{primary.summary.n_items_in}) | "
        f"acaso = {chance:.4f} | mcq-v1 = {MCQ_V1_DISCARD_RATE:.4f}"
    )
    print(
        f"[info] critério alternativo {k_secondary}-de-{gate_filter.n_runs}: "
        f"{secondary.summary.discard_rate:.4f} (acaso {chance_secondary:.4f})"
    )
    for row in primary.summary.by_model:
        print(
            f"[info] {row.model_key}: derrubaria {row.n_triggering}/{row.n_items} "
            f"({row.trigger_rate:.3f}); mcq-v1 = {MCQ_V1_BY_MODEL.get(row.model_key)}"
        )
    for row in primary.summary.by_region:
        print(
            f"[info] {row.region}: {row.n_discarded}/{row.n_items} descartado(s) "
            f"({row.discard_rate:.3f}); mcq-v1 = {MCQ_V1_BY_REGION.get(row.region)}"
        )
    if primary.summary.n_unparsed_runs or primary.summary.n_error_runs:
        print(
            f"[info] {primary.summary.n_unparsed_runs} execução(ões) não interpretável(is) e "
            f"{primary.summary.n_error_runs} falha(s) de provedor, contadas à parte e nunca "
            "imputadas como acerto ou erro."
        )
    if primary.summary.n_error_runs:
        print(
            "[ATENCAO] há falha de provedor: os vereditos desses itens estão INCOMPLETOS. "
            "Rode de novo -- o cache evita pagar as chamadas que deram certo."
        )
    print(
        f"[info] custo medido nesta execução: {n_calls_paid} chamada(s) paga(s), "
        f"{n_cache_hits_primary} acerto(s) de cache, "
        f"{sum(m.input_tokens for m in meters.values())} token(s) de entrada e "
        f"{sum(m.output_tokens for m in meters.values())} de saída"
    )
    print(f"[ok] portão em {gate_path}")
    print(
        f"[ok] {len(primary.kept_items)} item(ns) sobrevivente(s) em {out / GATED_ITEMS_FILENAME}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
