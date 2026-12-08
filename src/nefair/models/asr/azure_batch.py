"""Azure AI Speech, transcrição em lote (`pt-BR`) — funções puras, testáveis offline.

Terceira família de ASR do estudo (pré-registro: `docs/preregistro_familias_asr.md`).
O Azure em lote não cabe no protocolo `ASR.transcribe(arquivo)` de `models/base.py`:
o áudio sobe para um contêiner de armazenamento, um job é submetido, e os
resultados voltam como um JSON por arquivo, horas depois. Por isso este módulo só
tem as partes DETERMINÍSTICAS — montar o pedido, escolher o modelo, ler o
resultado — e o `scripts/20_transcribe_azure.py` faz a entrada e saída.

Decisões fixadas (fontes no pré-registro):

- API `2025-10-15`, a versão GA mais recente; o lote é idêntico ao da `2024-11-15`.
- Saída usada: o campo `lexical` ("the actual words recognized"), sem pontuação nem
  ITN. Com `punctuationMode: None` e `profanityFilterMode: None`.
- O modelo é FIXADO pela regra do pré-registro §9, nunca deixado no default — o
  default muda quando a Microsoft publica um modelo novo, e a execução deixaria de
  ser reproduzível.
- Nenhuma URL com token SAS é gravada: `sem_sas` remove a query de tudo que vai
  para log, JSON ou commit.
"""

from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

API_VERSION = "2025-10-15"
LOCALE = "pt-BR"
TTL_HORAS = 48


def sem_sas(url: str) -> str:
    """A URL sem a query string — onde mora o token SAS."""
    partes = urlsplit(url)
    return urlunsplit((partes.scheme, partes.netloc, partes.path, "", ""))


def nome_blob(window_id: str) -> str:
    return f"{window_id}.wav"


def window_id_de_source(source: str) -> str:
    """`source` do resultado → `window_id`. É o único elo entre resultado e entrada."""
    caminho = urlsplit(source).path
    nome = caminho.rsplit("/", 1)[-1]
    if not nome.endswith(".wav"):
        raise ValueError(f"`source` inesperado: {sem_sas(source)}")
    return nome[: -len(".wav")]


def md5_base64(dados: bytes) -> str:
    """Valor do cabeçalho `Content-MD5` (o servidor confere no upload)."""
    return base64.b64encode(hashlib.md5(dados).digest()).decode("ascii")  # noqa: S324


def _data(texto: str | None) -> datetime | None:
    if not texto:
        return None
    return datetime.fromisoformat(texto.replace("Z", "+00:00"))


def e_whisper(modelo: dict[str, Any]) -> bool:
    nome = (modelo.get("displayName") or "") + " " + (modelo.get("description") or "")
    formatos = (modelo.get("properties") or {}).get("features", {}).get(
        "supportedOutputFormats"
    ) or []
    return "whisper" in nome.lower() or "Lexical" not in formatos


def motivo_exclusao(modelo: dict[str, Any], data_execucao: datetime) -> str | None:
    """Por que a regra §9 deixa este modelo de fora; `None` se ele é candidato.

    O §9 agrupa "nome com Whisper" e "sem `Lexical`" sob o rótulo "Whisper". Na
    listagem de modelos o segundo critério também pega modelos que NÃO são
    Whisper (os "Batch Non-verbatim Display" e os "Ingraph S2S", que só devolvem
    `Display`). O conjunto excluído é o mesmo; aqui o motivo sai com o nome real.
    """
    if data_execucao.tzinfo is None:
        data_execucao = data_execucao.replace(tzinfo=UTC)
    nome = (modelo.get("displayName") or "") + " " + (modelo.get("description") or "")
    if "whisper" in nome.lower():
        return "Whisper (nome)"
    formatos = (modelo.get("properties") or {}).get("features", {}).get(
        "supportedOutputFormats"
    ) or []
    if "Lexical" not in formatos:
        return "sem saída Lexical"
    if modelo.get("locale") not in (None, LOCALE):
        return f"locale {modelo.get('locale')}"
    fim = _data(
        ((modelo.get("properties") or {}).get("deprecationDates") or {}).get(
            "transcriptionDateTime"
        )
    )
    if fim is not None and fim <= data_execucao:
        return "transcrição descontinuada antes da execução"
    if _data(modelo.get("createdDateTime")) is None:
        return "sem createdDateTime"
    return None


def escolher_modelo(modelos: list[dict[str, Any]], data_execucao: datetime) -> dict[str, Any]:
    """Regra do pré-registro §9.

    1. excluir Whisper (`displayName`/`description` com "Whisper", ou sem `Lexical`
       entre os formatos de saída);
    2. manter só os cuja data de fim de transcrição é posterior à execução;
    3. o de `createdDateTime` mais recente.
    """
    candidatos = []
    for m in modelos:
        if motivo_exclusao(m, data_execucao) is not None:
            continue
        candidatos.append((_data(m["createdDateTime"]), m.get("self", ""), m))
    if not candidatos:
        raise ValueError("nenhum modelo base pt-BR passa na regra do pré-registro §9")
    candidatos.sort(key=lambda t: (t[0], t[1]))
    return candidatos[-1][2]


def corpo_job(
    nome: str,
    modelo_self: str,
    *,
    container_url: str | None = None,
    content_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Corpo do `POST …/speechtotext/transcriptions:submit`.

    Exatamente uma fonte: o contêiner inteiro (execução principal) ou a lista de
    URLs (as reexecuções de determinismo, 200 janelas).
    """
    if (container_url is None) == (content_urls is None):
        raise ValueError("passe container_url OU content_urls, não os dois nem nenhum")
    corpo: dict[str, Any] = {
        "displayName": nome,
        "locale": LOCALE,
        "model": {"self": modelo_self},
        "properties": {
            "punctuationMode": "None",
            "profanityFilterMode": "None",
            "wordLevelTimestampsEnabled": False,
            "timeToLiveHours": TTL_HORAS,
        },
    }
    if container_url is not None:
        corpo["contentContainerUrl"] = container_url
    else:
        corpo["contentUrls"] = list(content_urls or [])
    return corpo


def texto_lexical(resultado: dict[str, Any]) -> str:
    """O texto `lexical` de um resultado de transcrição (um arquivo).

    O áudio é mono: espera-se no máximo UM canal em `combinedRecognizedPhrases`.
    Lista vazia = o serviço não reconheceu fala → `""` (pré-registro §7:
    `ok_vazio`, contado como deleções).
    """
    combinadas = resultado.get("combinedRecognizedPhrases") or []
    canais = {c.get("channel", 0) for c in combinadas}
    if len(canais) > 1:
        raise ValueError(f"esperado 1 canal, vieram {sorted(canais)}")
    if not combinadas:
        return ""
    return str(combinadas[0].get("lexical") or "").strip()


def duracao_s(resultado: dict[str, Any]) -> float | None:
    """Duração do áudio vista pelo serviço, para conferir contra o manifesto."""
    ticks = resultado.get("durationInTicks")
    if ticks is not None:
        return float(ticks) / 1e7
    ms = resultado.get("durationMilliseconds")
    return float(ms) / 1e3 if ms is not None else None
