"""Registro dos sistemas de ASR e guarda contra mistura de saídas na análise.

Os scripts de análise escrevem em `outputs/` com nomes que só carregam a versão
do normalizador (`wer_regional_v1.json`), e o `large_v3` usa esses nomes por
padrão. Rodar um segundo sistema com os defaults SOBRESCREVERIA
os resultados do `large_v3` sem aviso; e os scripts que leem a saída de outro
(`11` lê os pares do `09`, `16` lê o `08` e o `09`) podem misturar dois sistemas
sem notar.

Este módulo resolve isso no lugar certo — dentro de cada script, não num wrapper
que dependa de alguém lembrar de um flag:

- `SISTEMAS` fixa, para cada sistema, de onde vêm as transcrições, para onde vão
  as saídas e o rótulo gravado nelas. O `large_v3` aponta exatamente para os
  defaults de sempre, então chamar um script sem flag nenhum continua idêntico.
- `resolver` combina `--system` com os flags explícitos e recusa qualquer
  combinação que escreva um sistema na pasta de outro.
- `ler_transcricoes` é o leitor único do JSONL e falha alto em `window_id`
  duplicado ou `text` que não seja string — os leitores antigos guardavam o
  último duplicado em silêncio.

Ver `docs/preregistro_familias_asr.md`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sistema:
    chave: str
    model_key: str
    transcricoes: Path
    saidas: Path


SISTEMAS: dict[str, Sistema] = {
    s.chave: s
    for s in (
        Sistema(
            chave="large_v3",
            model_key="large_v3",
            transcricoes=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
            saidas=Path("outputs"),
        ),
        Sistema(
            chave="bp400_xlsr",
            model_key="bp400_xlsr",
            transcricoes=Path("outputs/asr/transcricoes_informante_bp400.jsonl"),
            saidas=Path("outputs/sistemas/bp400_xlsr"),
        ),
        Sistema(
            chave="azure",
            model_key="azure",
            transcricoes=Path("outputs/asr/transcricoes_informante_azure.jsonl"),
            saidas=Path("outputs/sistemas/azure"),
        ),
    )
}

SISTEMA_PADRAO = "large_v3"


def _mesmo(a: Path, b: Path) -> bool:
    return Path(a).resolve() == Path(b).resolve()


@dataclass(frozen=True)
class Resolvido:
    chave: str | None
    model_key: str
    transcricoes: Path
    saidas: Path


def resolver(
    sistema: str | None,
    *,
    transcricoes: Path | None = None,
    saidas: Path | None = None,
    model_key: str | None = None,
    criar_saidas: bool = True,
) -> Resolvido:
    """Resolve transcrições, saídas e rótulo, e recusa combinações que misturam sistemas.

    Sem `sistema` e sem flags, devolve o `large_v3` — o comportamento de sempre.
    Com `sistema`, os flags ausentes vêm do registro; um flag explícito que
    contradiz o registro é erro, não preferência.

    Fora do registro (caminhos de teste, por exemplo) qualquer combinação é
    aceita, desde que não toque a pasta nem o JSONL de um sistema registrado.
    """
    if sistema is not None and sistema not in SISTEMAS:
        raise ValueError(f"sistema desconhecido: {sistema!r}. Registrados: {sorted(SISTEMAS)}.")
    if sistema is None and transcricoes is None and saidas is None and model_key is None:
        sistema = SISTEMA_PADRAO

    if sistema is not None:
        s = SISTEMAS[sistema]
        transcricoes = transcricoes if transcricoes is not None else s.transcricoes
        saidas = saidas if saidas is not None else s.saidas
        model_key = model_key if model_key is not None else s.model_key
    elif transcricoes is None or saidas is None or model_key is None:
        raise ValueError(
            "sem --system, passe --transcriptions, --outputs e --model-key juntos; "
            "um default parcial poderia gravar um sistema com o rótulo de outro."
        )

    checar_coerencia(transcricoes, saidas, model_key)
    if criar_saidas:
        Path(saidas).mkdir(parents=True, exist_ok=True)
    return Resolvido(
        chave=sistema, model_key=model_key, transcricoes=Path(transcricoes), saidas=Path(saidas)
    )


def checar_coerencia(transcricoes: Path, saidas: Path, model_key: str) -> None:
    """Falha se a combinação gravaria um sistema registrado no lugar de outro."""
    for s in SISTEMAS.values():
        toca_saidas = _mesmo(saidas, s.saidas)
        toca_transcricoes = _mesmo(transcricoes, s.transcricoes)
        if not (toca_saidas or toca_transcricoes or model_key == s.model_key):
            continue
        if not (toca_saidas and toca_transcricoes and model_key == s.model_key):
            raise ValueError(
                f"combinação incoerente com o sistema registrado {s.chave!r}: "
                f"transcrições={transcricoes}, saídas={saidas}, model_key={model_key!r}; "
                f"o registro diz transcrições={s.transcricoes}, saídas={s.saidas}, "
                f"model_key={s.model_key!r}. Use --system {s.chave} ou caminhos fora do registro."
            )


def ler_transcricoes(path: Path) -> dict[str, str]:
    """`{window_id: text}` de um JSONL de transcrições, com verificação.

    Falha em `window_id` repetido (um runner que anexou uma reexecução) e em
    `text` que não seja string (`null` quebraria o normalizador mais adiante, com
    uma mensagem que não aponta a causa).
    """
    saida: dict[str, str] = {}
    repetidos: list[str] = []
    for numero, linha in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not linha.strip():
            continue
        obj = json.loads(linha)
        wid, texto = obj["window_id"], obj["text"]
        if not isinstance(texto, str):
            raise ValueError(f"{path}:{numero}: `text` de {wid} não é string ({texto!r}).")
        if wid in saida:
            repetidos.append(wid)
        saida[wid] = texto
    if repetidos:
        raise ValueError(
            f"{path}: {len(repetidos)} window_id repetido(s), ex.: {repetidos[:3]}. "
            "Um JSONL de transcrições tem uma linha por janela."
        )
    return saida
