#!/usr/bin/env python
"""Caches de metadados do corpus usados pelos scripts de análise.

Uso:
    uv run scripts/00_metadata_cache.py --config configs/corpus_audit.yaml

Lê SÓ os metadados do CORAA-MUPE-ASR, na revisão fixada em
`configs/corpus_audit.yaml` (mesma leitura da auditoria, `nefair.corpus.load`: o
áudio nunca é transferido), e grava dois arquivos em `outputs/asr/`:

- `metadados.parquet`: um registro por segmento, todos os splits, com as colunas
  de `COLUNAS_METADADOS`. Inclui `normalized_text`, a transcrição de referência:
  é texto do corpus e fica fora do git (`.gitignore`). Lido pelos scripts 08, 09,
  13, 15, 17 e 18.
- `confundidores.parquet`: um registro por `speaker_code` (o primeiro na ordem de
  leitura), com as covariáveis de falante de `COLUNAS_CONFUNDIDORES`. Lido pelos
  scripts 15 e 16.

A ordem das linhas é a do carregador (splits na ordem do YAML, shards em ordem
estável), então duas execuções geram o mesmo conteúdo.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nefair.config import load_config, load_dotenv  # noqa: E402
from nefair.corpus.load import load_metadata  # noqa: E402

COLUNAS_METADADOS = [
    "speaker_code",
    "speaker_type",
    "birth_state",
    "age",
    "split",
    "file_path",
    "audio_name",
    "duration",
    "start_time",
    "end_time",
    "normalized_text",
    "speaker_gender",
]
COLUNAS_CONFUNDIDORES = [
    "speaker_code",
    "speaker_type",
    "birth_state",
    "age",
    "education",
    "racial_category",
    "audio_quality",
    "speaker_gender",
    "split",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Caches de metadados do CORAA-MUPE-ASR.")
    parser.add_argument("--config", type=Path, default=Path("configs/corpus_audit.yaml"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs/asr"))
    parser.add_argument(
        "--env",
        type=Path,
        default=Path(".env"),
        help="Arquivo .env com HF_TOKEN (default: .env; ignorado se ausente).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env)
    token = os.environ.get("HF_TOKEN") or None
    config = load_config(args.config)

    resultado = load_metadata(config, token=token)
    quadro = resultado.frame
    print(
        f"- {config.dataset_id} @ {resultado.resolved_revision}: "
        f"{len(quadro)} segmentos em {len(resultado.parquet_files)} shards"
    )

    metadados = quadro[COLUNAS_METADADOS].reset_index(drop=True)
    confundidores = (
        quadro[COLUNAS_CONFUNDIDORES]
        .drop_duplicates(subset="speaker_code", keep="first")
        .reset_index(drop=True)
    )

    args.outputs.mkdir(parents=True, exist_ok=True)
    for nome, tabela in (("metadados", metadados), ("confundidores", confundidores)):
        destino = args.outputs / f"{nome}.parquet"
        tabela.to_parquet(destino, index=False)
        print(f"- {destino}: {len(tabela)} linhas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
