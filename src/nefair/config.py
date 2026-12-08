"""Loader do YAML de configuração e utilitário mínimo de `.env`.

Sem dependências além de `pyyaml`: o `.env` é lido por um parser simples de
linhas `CHAVE=VALOR` para não introduzir `python-dotenv` (deps mínimas).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    """Identificação e escopo do dataset a auditar."""

    id: str
    revision: str | None
    splits: tuple[str, ...]


@dataclass(frozen=True)
class CorpusAuditConfig:
    """Configuração completa da auditoria de metadados do corpus."""

    dataset: DatasetConfig
    audio_columns: tuple[str, ...]
    region_map: dict[str, str]
    age_bucket_edges: tuple[int, ...]

    @property
    def dataset_id(self) -> str:
        return self.dataset.id


def load_dotenv(path: str | Path = ".env") -> None:
    """Carrega pares CHAVE=VALOR de um `.env` no ambiente (sem sobrescrever).

    Silencioso se o arquivo não existir. Não sobrescreve variáveis já definidas
    no ambiente, para que o ambiente do processo tenha precedência.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path) -> CorpusAuditConfig:
    """Lê e valida o YAML de configuração da auditoria."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config inválido em {path}: esperado mapa no topo.")

    dataset_raw = raw.get("dataset")
    if not isinstance(dataset_raw, dict):
        raise ValueError("Config inválido: seção 'dataset' ausente ou malformada.")

    splits = dataset_raw.get("splits")
    if not isinstance(splits, list) or not splits:
        raise ValueError("Config inválido: 'dataset.splits' deve ser lista não vazia.")

    dataset = DatasetConfig(
        id=str(dataset_raw["id"]),
        revision=dataset_raw.get("revision"),
        splits=tuple(str(s) for s in splits),
    )

    region_map_raw = raw.get("region_map")
    if not isinstance(region_map_raw, dict) or not region_map_raw:
        raise ValueError("Config inválido: 'region_map' deve ser mapa não vazio.")
    region_map = {str(k): str(v) for k, v in region_map_raw.items()}

    audio_columns = tuple(str(c) for c in raw.get("audio_columns", ["audio"]))

    age_buckets_raw = raw.get("age_buckets", {})
    edges = age_buckets_raw.get("edges", []) if isinstance(age_buckets_raw, dict) else []
    age_bucket_edges = tuple(int(e) for e in edges)

    return CorpusAuditConfig(
        dataset=dataset,
        audio_columns=audio_columns,
        region_map=region_map,
        age_bucket_edges=age_bucket_edges,
    )


# --------------------------------------------------------------------------- #
# Configs do janelamento em diante
#
# Cada decisão metodológica é uma CHAVE nomeada aqui, nunca um default escondido
# no meio da lógica. A carga valida o que consegue validar sozinha e o relatório
# de cada etapa ecoa o valor efetivamente usado.
#
# `base_config` amarra toda etapa nova ao mesmo `configs/corpus_audit.yaml`, de
# modo que a revisão (SHA) do dataset e o mapa de região tenham uma única fonte
# de verdade e não possam divergir entre a auditoria do corpus e as seguintes.
# --------------------------------------------------------------------------- #
import hashlib  # noqa: E402
from typing import Any  # noqa: E402

from nefair.models.base import ModelSpec  # noqa: E402
from nefair.schema import CONDITIONS  # noqa: E402


def config_sha(path: str | Path) -> str:
    """SHA-256 do arquivo de config, gravado na proveniência dos artefatos."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config inválido em {path}: esperado mapa no topo.")
    return raw


def _require(raw: dict[str, Any], key: str, path: str | Path) -> Any:
    """Lê uma chave obrigatória, falhando com o arquivo e a chave no erro.

    Preferimos falhar na carga a assumir um default: uma decisão metodológica
    ausente do YAML precisa aparecer como erro, não como silêncio.
    """
    if key not in raw:
        raise ValueError(f"Config inválido em {path}: chave obrigatória '{key}' ausente.")
    return raw[key]


def _resolve_base(raw: dict[str, Any], path: str | Path) -> CorpusAuditConfig:
    """Carrega o `corpus_audit.yaml` referenciado por `base_config`.

    O caminho é resolvido relativo ao diretório do próprio config, para que
    `configs/windows.yaml` funcione de qualquer diretório de trabalho.
    """
    base_ref = _require(raw, "base_config", path)
    base_path = Path(path).parent / str(base_ref)
    if not base_path.is_file():
        base_path = Path(str(base_ref))
    if not base_path.is_file():
        raise ValueError(f"Config inválido em {path}: `base_config` '{base_ref}' não encontrado.")
    return load_config(base_path)


# --------------------------------------------------------------------------- #
# Janelamento
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WindowsConfig:
    """Parâmetros do janelamento.

    `interviewer_turn`: com `close_window`, um turno de entrevistador entre dois
    segmentos do informante FECHA a janela (fala contínua de verdade); com
    `ignore`, os dois segmentos podem entrar na mesma janela. A detecção só é
    possível ANTES do filtro de informante — depois, o turno do entrevistador já
    não está no frame.

    `allow_fewer_windows`: falante sem candidatas suficientes fica com menos
    janelas e é contado; a alternativa (sobrepor janelas) criaria
    pseudo-replicação dentro do próprio falante.
    """

    base: CorpusAuditConfig
    base_config_path: str
    seed: int
    min_duration_s: float
    max_duration_s: float
    min_segments: int
    max_segments: int
    gap_tolerance_s: float
    interviewer_turn: str
    n_windows_per_speaker: int
    allow_fewer_windows: bool
    reference_field: str
    age_min: int
    age_max: int
    regions: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.interviewer_turn not in ("close_window", "ignore"):
            raise ValueError(
                f"windows.interviewer_turn inválido: '{self.interviewer_turn}'. "
                "Use 'close_window' ou 'ignore'."
            )
        if self.min_duration_s > self.max_duration_s:
            raise ValueError("windows: min_duration_s > max_duration_s.")
        if self.min_segments > self.max_segments:
            raise ValueError("windows: min_segments > max_segments.")
        if self.reference_field not in ("normalized_text", "original_text"):
            raise ValueError(
                f"windows.reference_field inválido: '{self.reference_field}'. "
                "Use 'normalized_text' ou 'original_text'."
            )
        if self.age_min > self.age_max:
            raise ValueError("windows: age_min > age_max.")


def load_windows_config(path: str | Path) -> WindowsConfig:
    raw = _read_yaml(path)
    base = _resolve_base(raw, path)
    win = _require(raw, "windows", path)
    age = _require(win, "age_range", path)
    return WindowsConfig(
        base=base,
        base_config_path=str(raw["base_config"]),
        seed=int(_require(win, "seed", path)),
        min_duration_s=float(_require(win, "min_duration_s", path)),
        max_duration_s=float(_require(win, "max_duration_s", path)),
        min_segments=int(_require(win, "min_segments", path)),
        max_segments=int(_require(win, "max_segments", path)),
        gap_tolerance_s=float(_require(win, "gap_tolerance_s", path)),
        interviewer_turn=str(_require(win, "interviewer_turn", path)),
        n_windows_per_speaker=int(_require(win, "n_windows_per_speaker", path)),
        allow_fewer_windows=bool(_require(win, "allow_fewer_windows", path)),
        reference_field=str(_require(win, "reference_field", path)),
        age_min=int(age[0]),
        age_max=int(age[1]),
        regions=tuple(str(r) for r in _require(win, "regions", path)),
    )


# --------------------------------------------------------------------------- #
# Modelos (execução sobre os itens)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AsrConfig:
    """ASR único compartilhado por todas as cascatas.

    `contamination_checked` é a verificação de contaminação do ASR: enquanto for
    `false`, a execução completa deve se recusar a rodar. O Whisper ajustado para
    PT-BR pode ter sido treinado sobre o próprio CORAA/MuPe, e um ASR contaminado
    inflaria a condição `asr` justamente no lado do corpus que queremos medir.
    """

    spec: ModelSpec
    contamination_checked: bool
    contamination_note: str
    split_restriction: str | None


@dataclass(frozen=True)
class PairedFamily:
    """Par nativo × cascata da mesma família de LLM (critério de pareamento)."""

    family: str
    native: str
    cascade: str


@dataclass(frozen=True)
class ModelsConfig:
    """Modelos avaliados, com o pareamento nativo × cascata explícito."""

    asr: AsrConfig
    specs: dict[str, ModelSpec]
    paired: tuple[PairedFamily, ...]
    unpaired_extra: tuple[str, ...]

    def __post_init__(self) -> None:
        for pair in self.paired:
            for role, key in (("native", pair.native), ("cascade", pair.cascade)):
                if key not in self.specs:
                    raise ValueError(
                        f"models.paired[{pair.family}].{role} aponta para '{key}', "
                        "que não está definido em `specs`."
                    )
        for key in self.unpaired_extra:
            if key not in self.specs:
                raise ValueError(f"models.unpaired_extra contém '{key}', ausente de `specs`.")

    @property
    def evaluated_model_ids(self) -> frozenset[str]:
        """`model_id` de todo modelo avaliado — base da checagem do gerador fora do conjunto."""
        return frozenset(spec.model_id for spec in self.specs.values())


def _parse_spec(key: str, raw: dict[str, Any], path: str | Path) -> ModelSpec:
    return ModelSpec(
        key=key,
        provider=str(_require(raw, "provider", path)),
        model_id=str(_require(raw, "model_id", path)),
        version=str(_require(raw, "version", path)),
        role=str(_require(raw, "role", path)),
        family=str(raw.get("family", "")),
        params=dict(raw.get("params", {})),
    )


def load_models_config(path: str | Path) -> ModelsConfig:
    raw = _read_yaml(path)
    asr_raw = _require(raw, "asr", path)
    specs_raw = _require(raw, "specs", path)
    specs = {key: _parse_spec(key, value, path) for key, value in sorted(specs_raw.items())}
    paired = tuple(
        PairedFamily(
            family=str(_require(p, "family", path)),
            native=str(_require(p, "native", path)),
            cascade=str(_require(p, "cascade", path)),
        )
        for p in raw.get("paired", [])
    )
    return ModelsConfig(
        asr=AsrConfig(
            spec=_parse_spec("asr", _require(asr_raw, "spec", path), path),
            contamination_checked=bool(_require(asr_raw, "contamination_checked", path)),
            contamination_note=str(asr_raw.get("contamination_note", "")),
            split_restriction=(
                None
                if asr_raw.get("split_restriction") is None
                else str(asr_raw["split_restriction"])
            ),
        ),
        specs=specs,
        paired=paired,
        unpaired_extra=tuple(str(k) for k in raw.get("unpaired_extra", [])),
    )


# --------------------------------------------------------------------------- #
# Itens do instrumento de compreensão
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DistractorsConfig:
    """Distratores ancorados em outros trechos da mesma entrevista.

    `require_provenance` exige que cada distrator declare a janela de origem.
    Sem isso, "extraídos de outros trechos da mesma entrevista" vira uma
    afirmação não verificável no texto do TCC.

    `require_source_quote` vai além: exige o trecho LITERAL da janela declarada,
    conferido contra o texto dela. É o que torna a proveniência verificável em
    vez de declarada — necessário porque o `mcq-v3` pede distratores reescritos,
    que não guardam semelhança textual com a origem. Só tem efeito
    com `require_provenance: true`, porque sem o id não há janela contra a qual
    conferir.

    `min_quote_words` existe porque uma citação de duas palavras passaria na
    verificação sem ancorar nada: o número mínimo é o que separa a checagem de
    um teatro de checagem.
    """

    source: str
    require_provenance: bool
    n_context_windows: int
    require_source_quote: bool
    min_quote_words: int


@dataclass(frozen=True)
class TextFilterConfig:
    """Controle textual sem áudio.

    Temperatura > 0 e alternativas embaralhadas são o que dão sentido à "maioria
    de três execuções": a temperatura 0 com ordem fixa devolveria três respostas
    idênticas e o critério de maioria seria vazio.
    """

    models: tuple[str, ...]
    temperature: float
    n_runs: int
    discard_if_correct_at_least: int
    shuffle_alternatives: bool
    any_model_discards: bool
    seed: int
    # Cache append-only das respostas do filtro, e nº de TENTATIVAS por chamada
    # (mesma semântica de `eval.max_retries`). Sem os dois, um 429 no meio da
    # etapa derruba a execução inteira e joga fora todas as chamadas já pagas
    # aos outros provedores.
    cache_path: str
    max_retries: int

    def __post_init__(self) -> None:
        if self.discard_if_correct_at_least > self.n_runs:
            raise ValueError(
                "items.text_filter: discard_if_correct_at_least "
                f"({self.discard_if_correct_at_least}) > n_runs ({self.n_runs})."
            )
        if self.shuffle_alternatives and self.temperature == 0 and self.n_runs > 1:
            # Não é erro fatal, mas é a armadilha exata do controle textual.
            pass


@dataclass(frozen=True)
class ConfusionConfig:
    """Mecanismo `mcq-v4`: o distrator é o que o ASR escreveu (`items/confusion.py`).

    Cada campo aqui é uma decisão de desenho que muda quais pares de erro viram
    item, e por isso nenhum deles tem default no código: um piso escondido numa
    constante seria uma escolha metodológica invisível no relatório e impossível
    de revisar.

    Os quatro pisos, em uma linha cada:

    - `min_word_letters` — palavra de 3 letras é quase sempre gramatical;
    - `min_stem_letters` — radical comum a partir do qual duas palavras passam a
      ser candidatas a flexão da mesma (`treinado`/`treinada`);
    - `min_phonetic_similarity` — abaixo disso o par não é confusão acústica, é
      artefato de alinhamento, e o distrator volta a ser não-sequitur;
    - `min_lexicon_count` — ocorrências da palavra no corpus, fora da própria
      janela, para que ela conte como palavra do português falado;
    - `min_lexicon_count_if_prefix` — o mesmo piso, mais alto, quando uma palavra
      é prefixo estrito da outra. Em fala espontânea isso é truncamento (`trin`
      por `trinta`), a não ser que a palavra curta seja corrente por si (`nove`
      é prefixo de `noventa`, e as duas são números de verdade).

    `n_alternatives` é 2 por construção do mecanismo (as duas palavras do par) e
    fica declarado porque arrasta consequência: a linha de base de acaso do controle
    textual sobe para 50%.

    É essa consequência que obriga `text_filter_discard_if_correct_at_least` a
    existir como campo próprio. O `2-de-3` do bloco `text_filter` foi escolhido
    para quatro alternativas (acaso 0,156); sobre duas ele vale 0,500 e o portão
    passaria a derrubar metade dos itens VÁLIDOS por azar. Herdar o valor seria
    herdar o número e jogar fora o significado.
    """

    n_items_per_region: int
    regions: tuple[str, ...]
    n_alternatives: int
    min_word_letters: int
    min_stem_letters: int
    min_phonetic_similarity: float
    min_lexicon_count: int
    min_lexicon_count_if_prefix: int
    quote_context_words: int
    max_question_words: int
    seed: int
    items_path: str
    generation_cache_path: str
    # Critério do controle textual sobre ESTES itens e cache próprio das respostas do portão.
    # Separar o cache do `text_filter.cache_path` não muda resultado nenhum (a
    # chave já carrega prompt e fingerprint), mas deixa a trilha de cada
    # mecanismo auditável sozinha -- os 120 itens da v1/v3 já estão no outro.
    text_filter_discard_if_correct_at_least: int
    text_filter_cache_path: str

    def __post_init__(self) -> None:
        if self.n_alternatives != 2:
            raise ValueError(
                f"items.confusion: n_alternatives={self.n_alternatives} impossível neste "
                "mecanismo. As alternativas são as DUAS palavras do par de erro (a da "
                "referência e a que o ASR escreveu); não há de onde tirar uma terceira "
                "sem inventar distrator, que é exatamente o que a mcq-v4 veio eliminar."
            )
        if not 0.0 <= self.min_phonetic_similarity <= 1.0:
            raise ValueError(
                f"items.confusion: min_phonetic_similarity={self.min_phonetic_similarity} "
                "fora de [0, 1] (é `1 - distância de edição / comprimento`)."
            )
        if self.text_filter_discard_if_correct_at_least < 1:
            raise ValueError(
                "items.confusion: text_filter_discard_if_correct_at_least="
                f"{self.text_filter_discard_if_correct_at_least} < 1 descartaria todo item "
                "sem olhar resposta nenhuma, esvaziando o conjunto e declarando um "
                "vazamento que ninguém mediu."
            )


@dataclass(frozen=True)
class PilotConfig:
    """Piloto da geração de itens: falantes por região, faixa etária e semente."""

    n_speakers_per_region: int
    regions: tuple[str, ...]
    age_min: int
    age_max: int
    seed: int


@dataclass(frozen=True)
class ItemsConfig:
    """Geração, filtro e revisão de itens."""

    seed: int
    n_items_per_window: int
    n_alternatives: int
    generator: ModelSpec
    distractors: DistractorsConfig
    text_filter: TextFilterConfig
    confusion: ConfusionConfig
    pilot: PilotConfig
    review_decisions: tuple[str, ...]
    # Cache append-only das respostas do gerador. Torna a geração
    # retomável: 120 chamadas sequenciais levam ~30 min, e uma queda perto do
    # fim jogaria fora o tempo e o dinheiro já gastos.
    generation_cache_path: str

    def __post_init__(self) -> None:
        """Valida o que depende de DOIS blocos, e por isso nenhum deles vê.

        `confusion.text_filter_discard_if_correct_at_least` é contado sobre as
        `text_filter.n_runs` execuções: um `k > n_runs` não derrubaria item
        nenhum e o portão reportaria 0% de descarte — o resultado mais
        convincente possível, obtido sem medir nada.
        """
        if self.confusion.text_filter_discard_if_correct_at_least > self.text_filter.n_runs:
            raise ValueError(
                "items.confusion: text_filter_discard_if_correct_at_least "
                f"({self.confusion.text_filter_discard_if_correct_at_least}) > "
                f"items.text_filter.n_runs ({self.text_filter.n_runs}): critério "
                "inalcançável, o portão descartaria 0% sem medir nada."
            )


def load_items_config(path: str | Path) -> ItemsConfig:
    raw = _read_yaml(path)
    gen = _require(raw, "generator", path)
    dis = _require(raw, "distractors", path)
    flt = _require(raw, "text_filter", path)
    cfs = _require(raw, "confusion", path)
    pil = _require(raw, "pilot", path)
    pil_age = _require(pil, "age_range", path)
    return ItemsConfig(
        seed=int(_require(raw, "seed", path)),
        n_items_per_window=int(_require(raw, "n_items_per_window", path)),
        n_alternatives=int(_require(raw, "n_alternatives", path)),
        generator=_parse_spec("generator", gen, path),
        distractors=DistractorsConfig(
            source=str(_require(dis, "source", path)),
            require_provenance=bool(_require(dis, "require_provenance", path)),
            n_context_windows=int(_require(dis, "n_context_windows", path)),
            require_source_quote=bool(_require(dis, "require_source_quote", path)),
            min_quote_words=int(_require(dis, "min_quote_words", path)),
        ),
        text_filter=TextFilterConfig(
            models=tuple(str(m) for m in _require(flt, "models", path)),
            temperature=float(_require(flt, "temperature", path)),
            n_runs=int(_require(flt, "n_runs", path)),
            discard_if_correct_at_least=int(_require(flt, "discard_if_correct_at_least", path)),
            shuffle_alternatives=bool(_require(flt, "shuffle_alternatives", path)),
            any_model_discards=bool(_require(flt, "any_model_discards", path)),
            seed=int(_require(flt, "seed", path)),
            cache_path=str(_require(flt, "cache_path", path)),
            max_retries=int(_require(flt, "max_retries", path)),
        ),
        confusion=ConfusionConfig(
            n_items_per_region=int(_require(cfs, "n_items_per_region", path)),
            regions=tuple(str(r) for r in _require(cfs, "regions", path)),
            n_alternatives=int(_require(cfs, "n_alternatives", path)),
            min_word_letters=int(_require(cfs, "min_word_letters", path)),
            min_stem_letters=int(_require(cfs, "min_stem_letters", path)),
            min_phonetic_similarity=float(_require(cfs, "min_phonetic_similarity", path)),
            min_lexicon_count=int(_require(cfs, "min_lexicon_count", path)),
            min_lexicon_count_if_prefix=int(_require(cfs, "min_lexicon_count_if_prefix", path)),
            quote_context_words=int(_require(cfs, "quote_context_words", path)),
            max_question_words=int(_require(cfs, "max_question_words", path)),
            seed=int(_require(cfs, "seed", path)),
            items_path=str(_require(cfs, "items_path", path)),
            generation_cache_path=str(_require(cfs, "generation_cache_path", path)),
            text_filter_discard_if_correct_at_least=int(
                _require(cfs, "text_filter_discard_if_correct_at_least", path)
            ),
            text_filter_cache_path=str(_require(cfs, "text_filter_cache_path", path)),
        ),
        pilot=PilotConfig(
            n_speakers_per_region=int(_require(pil, "n_speakers_per_region", path)),
            regions=tuple(str(r) for r in _require(pil, "regions", path)),
            age_min=int(pil_age[0]),
            age_max=int(pil_age[1]),
            seed=int(_require(pil, "seed", path)),
        ),
        review_decisions=tuple(str(d) for d in _require(raw, "review_decisions", path)),
        generation_cache_path=str(_require(raw, "generation_cache_path", path)),
    )


# --------------------------------------------------------------------------- #
# Execução dos modelos sobre os itens
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvalConfig:
    """Execução item × configuração × condição."""

    seed: int
    conditions: tuple[str, ...]
    cache_path: str
    max_concurrency: int
    max_retries: int
    shuffle_alternatives: bool
    require_contamination_check: bool

    def __post_init__(self) -> None:
        unknown = [c for c in self.conditions if c not in CONDITIONS]
        if unknown:
            raise ValueError(f"eval.conditions desconhecida(s): {unknown}; esperado {CONDITIONS}.")


def load_eval_config(path: str | Path) -> EvalConfig:
    raw = _read_yaml(path)
    return EvalConfig(
        seed=int(_require(raw, "seed", path)),
        conditions=tuple(str(c) for c in _require(raw, "conditions", path)),
        cache_path=str(_require(raw, "cache_path", path)),
        max_concurrency=int(_require(raw, "max_concurrency", path)),
        max_retries=int(_require(raw, "max_retries", path)),
        shuffle_alternatives=bool(_require(raw, "shuffle_alternatives", path)),
        require_contamination_check=bool(_require(raw, "require_contamination_check", path)),
    )


# --------------------------------------------------------------------------- #
# Análise
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WerConfig:
    """Referência e normalização do WER.

    A MESMA normalização é aplicada à referência e à hipótese; aplicá-la só a um
    dos lados inventaria erros que não existem.
    """

    reference_field: str
    normalizer_version: str


@dataclass(frozen=True)
class BootstrapConfig:
    """Bootstrap no nível do falante, estratificado por região.

    Estratificar importa porque o desenho é fortemente desbalanceado (33 falantes
    NE contra 132 SE depois do recorte 20–69; 39 contra 193 no corpus bruto): um
    bootstrap não estratificado produziria reamostras com pouquíssimos falantes do
    NE e um IC largo por artefato de reamostragem.
    """

    n_resamples: int
    seed: int
    stratify_by: str
    ci_level: float


@dataclass(frozen=True)
class WerBootstrapConfig:
    """Bootstrap da lacuna de WER — parâmetros próprios, mesma máquina.

    Separado de `BootstrapConfig` porque os estimandos são diferentes: lá, o
    efeito marginal médio de um logit sobre os ensaios da tarefa de compreensão;
    aqui, uma razão de contagens de palavras sobre as 1.602 janelas. O que os dois
    compartilham é a unidade de reamostragem (o falante) e o gerador
    (`make_speaker_resamples`), não o número de reamostras nem a semente.

    `ci_type` e `aggregation` são explícitos porque são as duas escolhas que o
    leitor do capítulo de resultados precisa conhecer para interpretar o IC, e
    porque um default escondido no código as tornaria invisíveis no relatório.
    """

    n_resamples: int
    seed: int
    stratify_by: str
    ci_level: float
    ci_type: str
    aggregation: str

    def __post_init__(self) -> None:
        if self.ci_type != "percentile":
            raise ValueError(
                f"ci_type='{self.ci_type}' não implementado; só 'percentile'. "
                "BCa e t-bootstrap exigiriam jackknife ou estimativa de variância "
                "por reamostra, e nenhum dos dois está escrito."
            )
        if self.aggregation != "pooled":
            raise ValueError(
                f"aggregation='{self.aggregation}' não suportada na lacuna; só 'pooled'. "
                "O WER do texto é sempre o pooled (ver metrics/wer.py)."
            )


@dataclass(frozen=True)
class TaskCeilingConfig:
    """Teto da tarefa para Δ_raciocínio.

    `constructed` assume 1.0 por construção (itens revisados sobre a referência);
    `human_sample` exige uma acurácia humana medida. O modo usado é ROTULADO na
    saída — a decomposição não é comparável entre modos.
    """

    mode: str
    value: float

    def __post_init__(self) -> None:
        if self.mode not in ("constructed", "human_sample"):
            raise ValueError(
                f"analysis.task_ceiling.mode inválido: '{self.mode}'. "
                "Use 'constructed' ou 'human_sample'."
            )


@dataclass(frozen=True)
class SensitivityConfig:
    """Análises de sensibilidade (inclui a sensibilidade ao número de alternativas).

    `n_alternatives.enabled` fica desligado por padrão: regerar itens com 3 ou 5
    alternativas duplica a revisão humana, que já é o caminho crítico.
    """

    n_items_enabled: bool
    n_items_grid: tuple[int, ...]
    window_duration_enabled: bool
    window_duration_bins: tuple[float, ...]
    n_alternatives_enabled: bool
    n_alternatives_scope: str


@dataclass(frozen=True)
class AnalysisConfig:
    """Regressão, decomposição, sensibilidade e export."""

    age_min: int
    age_max: int
    covariates: tuple[str, ...]
    wer: WerConfig
    bootstrap: BootstrapConfig
    wer_bootstrap: WerBootstrapConfig
    task_ceiling: TaskCeilingConfig
    sensitivity: SensitivityConfig
    latex_source: str


def load_analysis_config(path: str | Path) -> AnalysisConfig:
    raw = _read_yaml(path)
    age = _require(raw, "age_range", path)
    wer = _require(raw, "wer", path)
    boot = _require(raw, "bootstrap", path)
    wer_boot = _require(raw, "wer_bootstrap", path)
    ceil = _require(raw, "task_ceiling", path)
    sens = _require(raw, "sensitivity", path)
    sens_items = _require(sens, "n_items", path)
    sens_dur = _require(sens, "window_duration", path)
    sens_alts = _require(sens, "n_alternatives", path)
    return AnalysisConfig(
        age_min=int(age[0]),
        age_max=int(age[1]),
        covariates=tuple(str(c) for c in _require(raw, "covariates", path)),
        wer=WerConfig(
            reference_field=str(_require(wer, "reference_field", path)),
            normalizer_version=str(_require(wer, "normalizer_version", path)),
        ),
        bootstrap=BootstrapConfig(
            n_resamples=int(_require(boot, "n_resamples", path)),
            seed=int(_require(boot, "seed", path)),
            stratify_by=str(_require(boot, "stratify_by", path)),
            ci_level=float(_require(boot, "ci_level", path)),
        ),
        wer_bootstrap=WerBootstrapConfig(
            n_resamples=int(_require(wer_boot, "n_resamples", path)),
            seed=int(_require(wer_boot, "seed", path)),
            stratify_by=str(_require(wer_boot, "stratify_by", path)),
            ci_level=float(_require(wer_boot, "ci_level", path)),
            ci_type=str(_require(wer_boot, "ci_type", path)),
            aggregation=str(_require(wer_boot, "aggregation", path)),
        ),
        task_ceiling=TaskCeilingConfig(
            mode=str(_require(ceil, "mode", path)),
            value=float(_require(ceil, "value", path)),
        ),
        sensitivity=SensitivityConfig(
            n_items_enabled=bool(_require(sens_items, "enabled", path)),
            n_items_grid=tuple(int(n) for n in _require(sens_items, "grid", path)),
            window_duration_enabled=bool(_require(sens_dur, "enabled", path)),
            window_duration_bins=tuple(float(b) for b in _require(sens_dur, "bins", path)),
            n_alternatives_enabled=bool(_require(sens_alts, "enabled", path)),
            n_alternatives_scope=str(_require(sens_alts, "scope", path)),
        ),
        latex_source=str(_require(raw, "latex_source", path)),
    )


# --------------------------------------------------------------------------- #
# Validação cruzada entre arquivos de config
# --------------------------------------------------------------------------- #
def validate_cross_config(items: ItemsConfig, models: ModelsConfig) -> None:
    """Checagens que dependem de mais de um YAML — em especial o gerador dos itens.

    O LLM gerador dos itens NÃO pode ser um dos modelos avaliados. Se fosse,
    o experimento mediria em parte a afinidade de cada modelo com o estilo de
    quem escreveu as perguntas, e o gerador partiria na frente. A checagem é por
    `model_id` (não pela chave curta), porque duas chaves diferentes podem apontar
    para o mesmo modelo.
    """
    if items.generator.model_id in models.evaluated_model_ids:
        raise ValueError(
            f"Gerador avaliado: o modelo gerador '{items.generator.model_id}' também "
            "está entre os modelos avaliados em models.yaml. Use um gerador fora do "
            "conjunto avaliado, ou remova o modelo da avaliação."
        )
    unknown = [m for m in items.text_filter.models if m not in models.specs]
    if unknown:
        raise ValueError(
            f"items.text_filter.models referencia modelo(s) ausente(s) de models.yaml: {unknown}."
        )
    if models.asr.spec.role != "asr":
        raise ValueError(f"models.asr.spec deve ter role 'asr', não '{models.asr.spec.role}'.")


# Sentinela que os YAMLs usam enquanto `model_id`/`version` não foram fixados.
PLACEHOLDER = "PLACEHOLDER"


def assert_no_placeholders(specs: Mapping[str, ModelSpec]) -> None:
    """Recusa a execução enquanto algum `model_id`/`version` for sentinela.

    Recebe **só os modelos que quem chamou vai de fato usar**, rotulados. Isso não
    é detalhe de API: varrer o `models.yaml` inteiro prenderia cada etapa aos
    campos das outras. A geração de itens só fala com o gerador, e
    exigir dela o `model_id` do Qwen a deixaria parada esperando uma credencial
    que ela nunca vai usar.

    Separada de `validate_cross_config` de propósito: os scripts chamam a
    validação cruzada **antes** de olhar a flag `--fake`, e juntar as duas aqui
    tornaria impossível exercitar o pipeline offline com os YAMLs por preencher —
    que é a propriedade que permite validar tudo sem credencial.

    Sem esta guarda, preencher metade dos campos manda `model_id="PLACEHOLDER-gemini"`
    ao provedor: ou 404, ou — pior — uma execução que parece funcionar porque o
    provedor resolveu o nome para outra coisa.

    `version` importa tanto quanto `model_id`: ela entra no `fingerprint()` e,
    portanto, na chave de cache. Rodar com `version="PLACEHOLDER"` gravaria
    respostas de snapshots diferentes sob a mesma chave.
    """
    pending: list[str] = []
    for label in sorted(specs):
        spec = specs[label]
        for field in ("model_id", "version"):
            value = str(getattr(spec, field, "") or "")
            if PLACEHOLDER in value:
                pending.append(f"{label}.{field} = {value!r}")

    if pending:
        listed = "\n".join(f"  - {entry}" for entry in pending)
        raise ValueError(
            f"{len(pending)} campo(s) ainda com a sentinela {PLACEHOLDER}, e uma execução "
            f"real os mandaria ao provedor:\n{listed}\n"
            "Preencha `model_id` e `version` com o snapshot exato do dia da execução "
            "(a `version` é reportada no texto e entra na chave de cache). "
            "Para exercitar o pipeline sem credencial, rode com `--fake`."
        )
