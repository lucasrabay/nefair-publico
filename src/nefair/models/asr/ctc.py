"""Adaptador CTC (wav2vec2/XLSR) — `lgris/bp400-xlsr`, decodificação gulosa sem LM.

Segunda família de ASR do estudo (pré-registro: `docs/preregistro_familias_asr.md`).
CTC puro: cada quadro de ~20 ms recebe uma distribuição sobre 44 símbolos e a
transcrição sai do argmax quadro a quadro, colapsando repetições e removendo o
branco. Não há modelo de linguagem nem busca em feixe — por construção, nenhum
prior de linguagem entra na saída, e é isso que torna o modelo um contraste útil
com o Whisper, cujo decodificador é um modelo de linguagem.

Escolhas fixadas, todas registradas por `estado_efetivo`:

- **fp32 de verdade.** O PyTorch liga TF32 nas convoluções do cuDNN por padrão,
  o que muda os últimos bits dos logits e pode trocar um argmax. TF32 é desligado
  e o dtype dos parâmetros é verificado.
- **Algoritmos determinísticos** (`use_deterministic_algorithms`, cuDNN sem
  `benchmark`, `CUBLAS_WORKSPACE_CONFIG`).
- **Lote 1.** A saída do wav2vec2 muda com padding; uma janela por vez, sempre.
- **Atenção `eager`.** O default do transformers 5.x é SDPA, que escolhe kernel
  em tempo de execução.

Como os outros adaptadores, nada de `torch`/`transformers` no topo do módulo
(`models/base.py`): importar `nefair` continua instantâneo e sem GPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nefair.models.base import ASRResult, ModelSpec

TAXA_AMOSTRAGEM = 16_000
TOKENS_ESPECIAIS = ("<pad>", "<s>", "</s>", "<unk>")


def configurar_determinismo(torch: Any) -> dict[str, Any]:
    """Liga o determinismo e desliga TF32; devolve o estado efetivo para registro."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    estado: dict[str, Any] = {
        "use_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    # API nova (torch >= 2.9): precisão fp32 por backend. A antiga (`allow_tf32`)
    # fica como recurso para versões mais velhas; as duas não são misturadas.
    matmul = torch.backends.cuda.matmul
    conv = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(matmul, "fp32_precision") and conv is not None:
        matmul.fp32_precision = "ieee"
        conv.fp32_precision = "ieee"
        estado["matmul_fp32_precision"] = str(matmul.fp32_precision)
        estado["conv_fp32_precision"] = str(conv.fp32_precision)
    else:
        matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        estado["allow_tf32"] = False
    return estado


@dataclass
class Wav2Vec2CTC:
    """`Wav2Vec2ForCTC` + extrator de features + tokenizador, carregados uma vez.

    `fonte` é o diretório local do snapshot (na imagem do Modal os pesos já vêm
    baixados na revisão fixada) ou, se ausente, `spec.model_id` na revisão
    `spec.version`.
    """

    spec: ModelSpec
    fonte: str | None = None
    dispositivo: str = "cuda"
    estado_efetivo: dict[str, Any] = field(default_factory=dict, init=False)
    _modelo: Any = field(default=None, init=False, repr=False)
    _extrator: Any = field(default=None, init=False, repr=False)
    _tokenizador: Any = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)

    def _carregar(self) -> None:
        if self._modelo is not None:
            return
        import torch
        import transformers
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.estado_efetivo = configurar_determinismo(torch)
        origem = self.fonte or self.spec.model_id
        revisao = None if self.fonte else self.spec.version
        self._extrator = Wav2Vec2FeatureExtractor.from_pretrained(origem, revision=revisao)
        self._tokenizador = Wav2Vec2CTCTokenizer.from_pretrained(origem, revision=revisao)
        modelo = Wav2Vec2ForCTC.from_pretrained(
            origem, revision=revisao, dtype=torch.float32, attn_implementation="eager"
        )
        modelo.eval().to(self.dispositivo)
        dtypes = {str(p.dtype) for p in modelo.parameters()}
        if dtypes != {"torch.float32"}:
            raise RuntimeError(f"parâmetros fora de fp32: {dtypes}")
        if self._extrator.sampling_rate != TAXA_AMOSTRAGEM:
            raise RuntimeError(f"extrator espera {self._extrator.sampling_rate} Hz")
        self._modelo, self._torch = modelo, torch
        self.estado_efetivo.update(
            {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "dispositivo": self.dispositivo,
                "attn_implementation": str(modelo.config._attn_implementation),
                "do_normalize": bool(self._extrator.do_normalize),
                "dtype_parametros": "float32",
                "lote": 1,
                "decodificacao": "ctc_guloso_argmax_sem_lm",
            }
        )

    def transcrever_audio(self, audio: Any, taxa: int) -> str:
        """Transcreve um vetor de amostras mono a 16 kHz (sem reamostrar nada)."""
        if taxa != TAXA_AMOSTRAGEM:
            raise ValueError(
                f"taxa {taxa} Hz; o modelo espera {TAXA_AMOSTRAGEM} e nada é reamostrado"
            )
        if getattr(audio, "ndim", 1) != 1:
            raise ValueError(f"áudio com {audio.ndim} dimensões; esperado mono")
        self._carregar()
        torch = self._torch
        entradas = self._extrator(
            audio,
            sampling_rate=TAXA_AMOSTRAGEM,
            return_tensors="pt",
            return_attention_mask=True,
        )
        with torch.inference_mode():
            logits = self._modelo(
                entradas.input_values.to(self.dispositivo),
                attention_mask=entradas.attention_mask.to(self.dispositivo),
            ).logits
        ids = torch.argmax(logits, dim=-1)[0].cpu().tolist()
        return self._tokenizador.decode(ids)

    def transcribe(self, audio_path: Path) -> ASRResult:
        import soundfile as sf

        audio, taxa = sf.read(str(audio_path), dtype="float32")
        return ASRResult(text=self.transcrever_audio(audio, taxa), model_key=self.spec.key)
