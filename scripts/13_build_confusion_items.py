#!/usr/bin/env python
"""Itens cujo distrator é o que o ASR escreveu (mcq-v4).

Uso:
    uv run scripts/13_build_confusion_items.py --config configs/items.yaml --dry-run
    uv run scripts/13_build_confusion_items.py --config configs/items.yaml --fake
    uv run scripts/13_build_confusion_items.py --config configs/items.yaml

O mecanismo está em `src/nefair/items/confusion.py`. Em uma frase: se a
referência diz `inesquecível` e o ASR escreveu `esquecia`, as duas viram as
alternativas da MESMA pergunta — o LLM só escreve a pergunta.

`--dry-run` roda a seleção de pares inteira e imprime a trilha de exclusão sem
chamar o gerador. É de graça e é o modo de conferir os critérios antes de pagar
por 80 chamadas. `--fake` vai até o fim com um gerador determinístico.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

# Permite `python scripts/...` sem instalar o pacote (uv run já instala).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nefair.config import (  # noqa: E402
    ItemsConfig,
    assert_no_placeholders,
    load_dotenv,
    load_items_config,
)
from nefair.items.confusion import (  # noqa: E402
    PAIR_DROP_REASONS,
    ConfusionOutcome,
    ConfusionPair,
    PairRow,
    build_confusion_items,
    build_lexicon,
    select_confusion_pairs,
)
from nefair.items.generate import DROP_REASONS, GenerationCache  # noqa: E402
from nefair.models.base import FakeTextQA, ModelSpec, TextQA  # noqa: E402
from nefair.models.llm.clients import build_text_qa  # noqa: E402
from nefair.schema import Item, Window, write_jsonl  # noqa: E402

ATTEMPTS_FILENAME = "confusion_generation_attempts.jsonl"
PAIRS_FILENAME = "confusion_pairs_v4.json"
SUMMARY_FILENAME = "confusion_items_v4.json"
REPORT_FILENAME = "confusion_items_report.md"

# Campos de `Window`, na ordem da dataclass (mesmo contrato de
# `scripts/03_generate_items.py`: é o script que adapta o artefato ao schema).
_WINDOW_FIELDS: tuple[str, ...] = (
    "window_id",
    "speaker_code",
    "audio_name",
    "split",
    "region",
    "age",
    "segment_file_paths",
    "start_time",
    "end_time",
    "duration_s",
    "n_segments",
    "reference_text",
    "position_index",
    "n_candidates_for_speaker",
)


def load_windows(path: Path) -> dict[str, Window]:
    """Janelas do janelamento, indexadas por `window_id`."""
    import pandas as pd

    frame = pd.read_parquet(path)
    missing = [field for field in _WINDOW_FIELDS if field not in frame.columns]
    if missing:
        raise SystemExit(
            f"{path} sem as colunas {missing}: o artefato de janelas não segue o "
            "contrato de `nefair.schema.Window` (scripts/01_build_windows.py)."
        )
    windows: dict[str, Window] = {}
    for row in frame.to_dict("records"):
        paths = row["segment_file_paths"]
        if isinstance(paths, str):
            paths = json.loads(paths)
        window = Window(
            window_id=str(row["window_id"]),
            speaker_code=str(row["speaker_code"]),
            audio_name=str(row["audio_name"]),
            split=str(row["split"]),
            region=str(row["region"]),
            age=int(row["age"]),
            segment_file_paths=tuple(str(p) for p in paths),
            start_time=float(row["start_time"]),
            end_time=float(row["end_time"]),
            duration_s=float(row["duration_s"]),
            n_segments=int(row["n_segments"]),
            reference_text=str(row["reference_text"]),
            position_index=int(row["position_index"]),
            n_candidates_for_speaker=int(row["n_candidates_for_speaker"]),
        )
        windows[window.window_id] = window
    return windows


def load_hypotheses(path: Path) -> dict[str, str]:
    """Hipóteses do ASR (`window_id` → texto), do JSONL de transcrições."""
    hypotheses: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            hypotheses[str(payload["window_id"])] = str(payload["text"])
    return hypotheses


def load_pairs(path: Path) -> tuple[PairRow, ...]:
    """Inventário de pares de erro (`scripts/09_error_pairs.py`)."""
    import pandas as pd

    frame = pd.read_parquet(path)
    return tuple(PairRow.from_mapping(row) for row in frame.to_dict("records"))


def load_corpus_lexicon(path: Path, *, needed: bool) -> dict[str, int]:
    """Léxico de atestação, das transcrições HUMANAS do corpus inteiro.

    Sem o cache de metadados não há como responder "isto é palavra do português
    falado?", e todo par cairia em `palavra_nao_atestada` — uma execução que
    descarta tudo e parece ter rodado. Falha alto, dizendo como regerar, a menos
    que o piso esteja em 0 (e aí o critério está desligado por decisão).
    """
    if not path.is_file():
        if needed:
            raise SystemExit(
                f"Cache de metadados do corpus não encontrado em {path}. Ele é a "
                "fonte do léxico de atestação (`min_lexicon_count`). Regere-o com "
                "`uv run scripts/run_corpus_audit.py` ou ponha "
                "`confusion.min_lexicon_count: 0` para desligar o critério — e, "
                "nesse caso, diga no relatório que a atestação não foi conferida."
            )
        return {}
    import pandas as pd

    column = pd.read_parquet(path, columns=["normalized_text"])["normalized_text"]
    return build_lexicon(column.tolist())


# --------------------------------------------------------------------------- #
# Gerador
# --------------------------------------------------------------------------- #
def fake_question_responder():
    """Responder determinístico que devolve uma pergunta BEM FORMADA.

    A pergunta falsa não pode conter a palavra-alvo, senão o `--fake` derrubaria
    todo item por `pergunta_entrega_a_resposta` — um caminho de desenvolvimento
    que falha sempre. Ela também não lê a palavra-alvo do prompt de propósito: o
    gerador de verdade vê a marcação, o falso não precisa.
    """

    def respond(prompt: str) -> str:
        window = ""
        for line in prompt.split("\n"):
            if line.startswith("TRANSCRIÇÃO (janela "):
                window = line.removeprefix("TRANSCRIÇÃO (janela ").rstrip(")")
        # Enunciado deliberadamente SEM palavra de conteúdo: a validação real
        # recusa pergunta que contenha qualquer das duas palavras do par ou
        # flexão delas, e um enunciado falso com "disse", "ponto" ou "pergunta"
        # derrubaria todo par que tivesse uma dessas palavras ou uma flexão delas
        # (ex.: `dizia`→`disse`).
        question = f"Enunciado de demonstração sobre a janela {window}."
        return json.dumps({"items": [{"question": question}]}, ensure_ascii=False)

    return respond


def build_generator(config: ItemsConfig, *, fake: bool) -> TextQA:
    """Cliente do gerador (fora do conjunto avaliado), real ou falso.

    Mesma política de `scripts/03_generate_items.py`: no caminho falso o
    `model_id` e a `version` recebem o prefixo `fake::`, para que o
    `fingerprint()` de uma execução falsa jamais colida com o de uma real na
    chave de cache.
    """
    if not fake:
        return build_text_qa(config.generator)
    spec = ModelSpec(
        key="generator",
        provider="fake",
        model_id=f"fake::{config.generator.model_id}",
        version=f"fake::{config.generator.version}",
        role=config.generator.role,
        family=config.generator.family,
        params=dict(config.generator.params),
    )
    return FakeTextQA(spec=spec, responder=fake_question_responder())


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #
def render_report(outcome: ConfusionOutcome, *, generated_at: str, sources: dict[str, str]) -> str:
    """Relatório da construção, em markdown, com as duas trilhas de exclusão."""
    summary = outcome.summary
    lines: list[str] = []
    lines.append("# Itens de confusão do ASR (`mcq-v4`)")
    lines.append("")
    lines.append(f"- gerado em: {generated_at}")
    lines.append(f"- versão do prompt: `{summary.prompt_version}`")
    lines.append(f"- gerador: `{summary.generator_model_id}` (versão {summary.generator_version})")
    lines.append(f"- normalizador: `{summary.normalizer_version}`")
    for name, value in sorted(sources.items()):
        lines.append(f"- {name}: {value}")
    lines.append("")
    lines.append("## Mecanismo")
    lines.append("")
    lines.append(
        "A alternativa correta é a palavra da transcrição de referência; a incorreta é "
        "a palavra que o ASR escreveu naquela posição daquela janela. As duas são "
        "respostas plausíveis à mesma pergunta porque foi um sistema que OUVIU o áudio "
        "que as confundiu — o LLM gerador escreve apenas a pergunta, e não vê o "
        "distrator."
    )
    lines.append("")
    lines.append(
        f"- alternativas por item: **{summary.n_alternatives}** (acaso = {summary.chance:.3f})"
    )
    lines.append(
        f"- semelhança sonora média dos pares usados: {summary.mean_phonetic_similarity:.3f}"
    )
    lines.append("")
    lines.append("## Trilha 1 — seleção dos pares de erro")
    lines.append("")
    lines.extend(outcome.pair_ledger.to_markdown())
    lines.append("")
    lines.append("Critérios, na ordem em que foram aplicados:")
    lines.append("")
    for reason in PAIR_DROP_REASONS:
        if reason in summary.pair_dropped:
            lines.append(f"1. `{reason}`: {summary.pair_dropped[reason]}")
    lines.append("")
    lines.append("## Trilha 2 — construção dos itens")
    lines.append("")
    lines.extend(outcome.item_ledger.to_markdown())
    lines.append("")
    if summary.item_dropped:
        for reason in DROP_REASONS:
            if reason in summary.item_dropped:
                lines.append(f"- `{reason}`: {summary.item_dropped[reason]}")
    else:
        lines.append("- nenhum par selecionado foi descartado na construção.")
    lines.append("")
    lines.append("## Por região")
    lines.append("")
    lines.append("| região | pares elegíveis | na cota | itens | falantes |")
    lines.append("| --- | --- | --- | --- | --- |")
    for region in summary.by_region:
        lines.append(
            f"| {region.region} | {region.n_eligible} | {region.n_selected} | "
            f"{region.n_items} | {region.n_speakers} |"
        )
    lines.append("")
    lines.append("## Pista de comprimento")
    lines.append("")
    cue = summary.length_cue
    lines.append(
        f"- a correta é a alternativa mais longa em {cue.n_correct_longest} de "
        f"{cue.n_items} itens ({cue.rate:.3f}; acaso {cue.chance:.3f}), com "
        f"{cue.n_ties} empate(s) no topo."
    )
    lines.append("")
    lines.append(
        "Com alternativas de uma palavra, a pista é inevitável em algum grau "
        "(`nove`/`noventa`) e por isso é MEDIDA, não filtrada: quem decide "
        "respondibilidade é o controle textual, que mede a propriedade "
        "direto."
    )
    lines.append("")
    lines.append("## Decisões declaradas (`configs/items.yaml`, bloco `confusion`)")
    lines.append("")
    lines.append("| chave | valor |")
    lines.append("| --- | --- |")
    lines.append(f"| `min_word_letters` | {summary.min_word_letters} |")
    lines.append(f"| `min_stem_letters` | {summary.min_stem_letters} |")
    lines.append(f"| `min_phonetic_similarity` | {summary.min_phonetic_similarity} |")
    lines.append(f"| `min_lexicon_count` | {summary.min_lexicon_count} |")
    lines.append(f"| `seed` | {summary.seed} |")
    lines.append("")
    lines.append("## Itens construídos")
    lines.append("")
    lines.append("| item | região | pergunta | correta | distrator | semelhança |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    # Mapeia ITEM -> par refazendo a mesma contagem de `build_confusion_items`: o
    # índice do item é a posição do par entre os pares selecionados daquela
    # janela. Indexar por `window_id` sozinho colapsaria as janelas com dois
    # pares e a tabela mostraria o distrator do par errado — proveniência falsa
    # num relatório.
    by_id: dict[str, ConfusionPair] = {}
    seen: dict[str, int] = {}
    for pair in outcome.pairs:
        seen[pair.window_id] = seen.get(pair.window_id, 0) + 1
        by_id[Item.make_id(pair.window_id, seen[pair.window_id])] = pair
    for item in outcome.items:
        pair = by_id.get(item.item_id)
        correct = next(alt.text for alt in item.alternatives if alt.is_correct)
        distractor = next(alt.text for alt in item.alternatives if not alt.is_correct)
        region = pair.region if pair is not None else "?"
        similarity = f"{pair.phonetic_similarity:.2f}" if pair is not None else "?"
        lines.append(
            f"| `{item.item_id}` | {region} | {item.question} | {correct} | "
            f"{distractor} | {similarity} |"
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Itens de confusão do ASR (mcq-v4).")
    parser.add_argument("--config", required=True, type=Path, help="YAML de itens.")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path("outputs/error_pairs_v1.parquet"),
        help="Inventário de pares de erro (scripts/09_error_pairs.py).",
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
    )
    parser.add_argument(
        "--corpus-metadata",
        type=Path,
        default=Path("outputs/asr/metadados.parquet"),
        help="Cache de metadados do corpus; fonte do léxico de atestação.",
    )
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Usa um gerador falso determinístico (única opção sem chave de API).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Só a seleção de pares: imprime a trilha e sai sem chamar o gerador.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignora o cache e rechama o gerador para todo par.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env)
    config = load_items_config(args.config)
    confusion = config.confusion
    if not args.fake and not args.dry_run:
        assert_no_placeholders({"items.generator": config.generator})

    for path in (args.pairs, args.windows, args.transcriptions):
        if not path.is_file():
            raise SystemExit(
                f"Entrada não encontrada: {path}. Este script consome artefatos já "
                "medidos (janelas, transcrições do ASR, pares de erro); não os regenera."
            )

    rows = load_pairs(args.pairs)
    windows = load_windows(args.windows)
    hypotheses = load_hypotheses(args.transcriptions)
    lexicon = load_corpus_lexicon(args.corpus_metadata, needed=confusion.min_lexicon_count > 0)
    print(
        f"[info] {len(rows)} par(es) no inventário | {len(windows)} janela(s) | "
        f"{len(hypotheses)} hipótese(s) | léxico com {len(lexicon)} tipo(s)"
    )

    selection = select_confusion_pairs(
        rows,
        config=confusion,
        windows=windows,
        hypotheses=hypotheses,
        lexicon=lexicon,
    )
    print("\n".join(selection.ledger.to_markdown()))
    for region, n_eligible in selection.eligible_by_region:
        n_selected = dict(selection.selected_by_region).get(region, 0)
        aviso = " **ABAIXO DA COTA**" if n_selected < confusion.n_items_per_region else ""
        print(f"[info] {region}: {n_eligible} elegível(is), {n_selected} na cota{aviso}")

    if args.dry_run:
        print(f"\n--- {len(selection.pairs)} par(es) selecionado(s) ---")
        for pair in selection.pairs:
            print(
                f"  {pair.region} {pair.window_id} #{pair.ref_index:>3}  "
                f"{pair.reference} -> {pair.hypothesis}  "
                f"(som {pair.phonetic_similarity:.2f}, "
                f"corpus {pair.reference_count}/{pair.hypothesis_count})"
            )
        print("\n[dry-run] nenhuma chamada ao gerador foi feita.")
        return 0

    model = build_generator(config, fake=args.fake)
    cache = GenerationCache.load(
        Path(args.outputs) / Path(confusion.generation_cache_path).name,
        enabled=not args.no_resume,
    )
    outcome = build_confusion_items(
        selection.pairs,
        model=model,
        config=confusion,
        windows=windows,
        hypotheses=hypotheses,
        pair_ledger=selection.ledger,
        eligible_by_region=dict(selection.eligible_by_region),
        selected_by_region=dict(selection.selected_by_region),
        cache=cache,
    )
    if cache.n_hits:
        print(f"[info] {cache.n_hits} pergunta(s) reaproveitada(s) do cache.")

    out = Path(args.outputs)
    items_path = out / Path(confusion.items_path).name
    write_jsonl(items_path, outcome.items)
    write_jsonl(out / ATTEMPTS_FILENAME, outcome.attempts)
    (out / PAIRS_FILENAME).write_text(
        json.dumps([pair.to_dict() for pair in outcome.pairs], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (out / SUMMARY_FILENAME).write_text(
        json.dumps(outcome.summary.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    report = render_report(
        outcome,
        generated_at=generated_at,
        sources={
            "pares": f"`{args.pairs}`",
            "janelas": f"`{args.windows}`",
            "hipóteses": f"`{args.transcriptions}`",
            "léxico": f"`{args.corpus_metadata}` ({len(lexicon)} tipos)",
        },
    )
    (out / REPORT_FILENAME).write_text(report, encoding="utf-8")

    print("\n".join(outcome.item_ledger.to_markdown()))
    print(f"[ok] {len(outcome.items)} item(ns) em {items_path}")
    print(f"[ok] relatório em {out / REPORT_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
