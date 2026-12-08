"""Azure em lote (`nefair.models.asr.azure_batch`): pedido, escolha de modelo, leitura."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from nefair.models.asr.azure_batch import (
    API_VERSION,
    corpo_job,
    duracao_s,
    e_whisper,
    escolher_modelo,
    md5_base64,
    motivo_exclusao,
    sem_sas,
    texto_lexical,
    window_id_de_source,
)

EXECUCAO = datetime(2026, 11, 7, tzinfo=UTC)


def _modelo(nome, criado, fim="2028-01-15T00:00:00Z", formatos=("Display", "Lexical"), id_="x"):
    return {
        "self": f"https://brazilsouth.api.cognitive.microsoft.com/speechtotext/models/base/{id_}",
        "displayName": nome,
        "description": "",
        "locale": "pt-BR",
        "createdDateTime": criado,
        "properties": {
            "deprecationDates": {"transcriptionDateTime": fim},
            "features": {"supportedOutputFormats": list(formatos)},
        },
    }


def test_escolhe_o_mais_recente_que_nao_e_whisper_nem_expirou():
    modelos = [
        _modelo("20240101", "2024-01-10T00:00:00Z", id_="a"),
        _modelo("20250601", "2025-06-01T00:00:00Z", id_="b"),
        _modelo(
            "OpenAI Whisper Model in Azure", "2026-01-01T00:00:00Z", formatos=("Display",), id_="w"
        ),
        _modelo("20230101", "2023-01-01T00:00:00Z", fim="2026-01-01T00:00:00Z", id_="velho"),
    ]
    assert escolher_modelo(modelos, EXECUCAO)["self"].endswith("/b")


def test_modelo_sem_lexical_conta_como_whisper():
    assert e_whisper(_modelo("qualquer", "2026-01-01T00:00:00Z", formatos=("Display",)))
    assert not e_whisper(_modelo("20250601", "2026-01-01T00:00:00Z"))


def test_motivo_de_exclusao_distingue_whisper_de_modelo_sem_lexical():
    nao_verbatim = _modelo(
        "20251212 Batch Non-verbatim Display", "2025-12-19T00:00:00Z", formatos=("Display",)
    )
    assert motivo_exclusao(nao_verbatim, EXECUCAO) == "sem saída Lexical"
    assert motivo_exclusao(_modelo("Whisper Large V2", "2024-09-18T00:00:00Z"), EXECUCAO) == (
        "Whisper (nome)"
    )
    velho = _modelo("20230101", "2023-01-01T00:00:00Z", fim="2026-01-01T00:00:00Z")
    assert motivo_exclusao(velho, EXECUCAO) == "transcrição descontinuada antes da execução"
    assert motivo_exclusao(_modelo("20250815", "2025-08-31T00:00:00Z"), EXECUCAO) is None


def test_modelo_que_expira_antes_da_execucao_fica_de_fora():
    modelos = [_modelo("20230101", "2023-01-01T00:00:00Z", fim="2026-11-01T00:00:00Z")]
    with pytest.raises(ValueError, match="§9"):
        escolher_modelo(modelos, EXECUCAO)


def test_corpo_do_job_fixa_modelo_e_desliga_pontuacao():
    corpo = corpo_job("nefair", "https://x/models/base/b", container_url="https://c/blob?sig=1")
    assert corpo["locale"] == "pt-BR"
    assert corpo["model"] == {"self": "https://x/models/base/b"}
    assert corpo["properties"]["punctuationMode"] == "None"
    assert corpo["properties"]["profanityFilterMode"] == "None"
    assert corpo["properties"]["timeToLiveHours"] == 48
    assert "contentUrls" not in corpo
    assert API_VERSION == "2025-10-15"


def test_corpo_do_job_exige_exatamente_uma_fonte():
    with pytest.raises(ValueError):
        corpo_job("n", "m")
    with pytest.raises(ValueError):
        corpo_job("n", "m", container_url="c", content_urls=["u"])


def test_lexical_de_um_canal_e_vazio_quando_nada_foi_reconhecido():
    assert (
        texto_lexical({"combinedRecognizedPhrases": [{"channel": 0, "lexical": " olá mundo "}]})
        == "olá mundo"
    )
    assert texto_lexical({"combinedRecognizedPhrases": []}) == ""
    with pytest.raises(ValueError, match="1 canal"):
        texto_lexical({"combinedRecognizedPhrases": [{"channel": 0}, {"channel": 1}]})


def test_source_vira_window_id_e_sas_nunca_sobra():
    url = "https://conta.blob.core.windows.net/nefair-audio/MA_HV003__w01.wav?sp=r&sig=SEGREDO"
    assert window_id_de_source(url) == "MA_HV003__w01"
    assert "SEGREDO" not in sem_sas(url)
    assert sem_sas(url) == "https://conta.blob.core.windows.net/nefair-audio/MA_HV003__w01.wav"


def test_duracao_em_ticks_e_md5_em_base64():
    assert duracao_s({"durationInTicks": 523070000}) == pytest.approx(52.307)
    assert duracao_s({}) is None
    assert md5_base64(b"abc") == "kAFQmDzST7DWlj99KOF/cg=="
