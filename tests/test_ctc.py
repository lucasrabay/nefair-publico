"""Adaptador CTC (`nefair.models.asr.ctc`), offline.

Os testes que precisam de `torch`/`transformers` usam `importorskip`: eles rodam no
ambiente com o extra `local` e são pulados no ambiente padrão, que não tem nenhum
dos dois. A decodificação é testada com o vocabulário REAL do `lgris/bp400-xlsr`
(revisão `22bd0ba`), copiado abaixo.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nefair.models.asr.ctc import Wav2Vec2CTC
from nefair.models.base import ModelSpec

REVISAO = "22bd0ba76c39569ce00a2133870d641d367fbee9"
VOCAB_BP400 = {
    "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5, "e": 6, "o": 7, "s": 8,
    "r": 9, "i": 10, "n": 11, "m": 12, "d": 13, "t": 14, "u": 15, "c": 16, "l": 17, "p": 18,
    "v": 19, "q": 20, "g": 21, "f": 22, "h": 23, "b": 24, "ã": 25, "é": 26, "ç": 27, "á": 28,
    "z": 29, "j": 30, "í": 31, "ê": 32, "x": 33, "ó": 34, "-": 35, "õ": 36, "ú": 37, "à": 38,
    "ô": 39, "â": 40, "k": 41, "y": 42, "w": 43,
}  # fmt: skip


def _spec() -> ModelSpec:
    return ModelSpec(
        key="bp400_xlsr",
        provider="local",
        model_id="lgris/bp400-xlsr",
        version=REVISAO,
        role="asr",
    )


def test_taxa_errada_falha_antes_de_carregar_o_modelo():
    asr = Wav2Vec2CTC(_spec())
    with pytest.raises(ValueError, match="nada é reamostrado"):
        asr.transcrever_audio(np.zeros(160, dtype=np.float32), 8_000)
    assert asr._modelo is None


def test_audio_estereo_falha_antes_de_carregar_o_modelo():
    asr = Wav2Vec2CTC(_spec())
    with pytest.raises(ValueError, match="mono"):
        asr.transcrever_audio(np.zeros((160, 2), dtype=np.float32), 16_000)
    assert asr._modelo is None


def test_decodificacao_gulosa_colapsa_repeticoes_e_remove_o_branco(tmp_path):
    transformers = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps(VOCAB_BP400, ensure_ascii=False), encoding="utf-8")
    tokenizador = transformers.Wav2Vec2CTCTokenizer(
        str(vocab),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        word_delimiter_token="|",
    )
    v = VOCAB_BP400
    # "o o <branco> l á | | m u u n d o <branco>": repetições colapsam, o branco
    # separa letras iguais, dois delimitadores viram um espaço.
    ids = [v["<pad>"], v["o"], v["o"], v["<pad>"], v["l"], v["á"], v["|"], v["|"]]
    ids += [v["m"], v["u"], v["u"], v["n"], v["d"], v["o"], v["<pad>"]]
    assert tokenizador.decode(ids) == "olá mundo"


def test_configurar_determinismo_registra_o_estado():
    torch = pytest.importorskip("torch")
    from nefair.models.asr.ctc import configurar_determinismo

    estado = configurar_determinismo(torch)
    assert estado["use_deterministic_algorithms"] is True
    assert estado["cudnn_benchmark"] is False
    assert estado.get("matmul_fp32_precision", "ieee") == "ieee"
