#!/usr/bin/env python
"""Transcrição das 1.602 janelas com o CTC `lgris/bp400-xlsr`, em GPU no Modal.

Uso (o `modal` entra só no ambiente desta execução; o `uv.lock` não muda):

    M="uv run --with modal==1.6.2 modal run scripts/19_transcribe_ctc_modal.py"
    $M::sonda                 # versões efetivas do contêiner (GPU, driver, CUDA)
    uv run --extra local --with modal==1.6.2 modal run \\
        scripts/19_transcribe_ctc_modal.py::fumaca   # 3 janelas, GPU contra CPU local
    $M::principal             # as 1.602 janelas -> transcricoes_informante_bp400.jsonl
    $M::det --k 1             # 200 primeiras, contêiner novo -> ..._det1.jsonl
    $M::det --k 2             # idem -> ..._det2.jsonl

Pré-registro: `docs/preregistro_familias_asr.md`. O runner que produziu as
transcrições do `large-v3` não faz parte deste repositório. Aqui tudo que produz
uma transcrição fica versionado.

**Por que este modelo.** CTC puro, Apache-2.0, 437,2 h de sete corpora brasileiros
nomeados no card, nenhum deles MuPe ou CORAA, e nenhum arquivo de modelo de
linguagem no repositório — decodifica sem prior de linguagem por construção. É
linhagem independente do Whisper, então testa se a referência do MuPe (nascida de
WhisperX) dá vantagem embutida à família Whisper.

**Versões fixadas.** Revisão `22bd0ba76c39569ce00a2133870d641d367fbee9` do
HuggingFace, com os pesos baixados NA IMAGEM e conferidos pelo sha256; em tempo de
execução o hub fica desligado (`HF_HUB_OFFLINE=1`). torch e transformers nas versões
do `uv.lock`. Sonda do contêiner: NVIDIA L4, driver 610.57.04, torch 2.14.0+cu130.

**O áudio vai por valor, com verificação nas duas pontas.** O lado local confere o
sha256 de cada WAV contra `outputs/audio_manifest.csv` antes de enviar; o contêiner
recalcula sobre os bytes que recebeu e grava `audio_sha256` no registro. Nada fica
guardado no Modal, e nenhum volume do Modal é usado.

**Falhas** (pré-registro §7): janela que dá erro fica FORA do JSONL e vai para o
arquivo de falhas; é reenviada uma vez; se falhar de novo, fica excluída e contada.
Janela que o modelo devolve sem palavras entra como `""`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

_ROOT = Path(__file__).resolve().parent.parent

MODELO = "lgris/bp400-xlsr"
REVISAO = "22bd0ba76c39569ce00a2133870d641d367fbee9"
PESOS_SHA256 = "2550cec335f429cc025cb0722bf577a2fd78cdbe95fd5570bb3cfd010e93898d"
GPU = "L4"
DIR_MODELO = "/modelo"
ARQUIVOS_MODELO = [
    "config.json",
    "preprocessor_config.json",
    "vocab.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "pytorch_model.bin",
]
TAMANHO_LOTE = 20  # janelas por chamada remota (~25 MB); o modelo vê sempre UMA por vez
N_DET = 200

SAIDA = _ROOT / "outputs" / "asr" / "transcricoes_informante_bp400.jsonl"
SAIDA_FUMACA = _ROOT / "outputs" / "sistemas" / "bp400_xlsr" / "fumaca_cpu_gpu.json"

# Versões do `uv.lock`, para que a imagem rode o mesmo código que os testes locais.
TORCH = "torch==2.14.0"
TRANSFORMERS = "transformers==5.17.0"
HF_HUB = "huggingface-hub==1.22.0"


def _baixar_modelo() -> None:
    """Roda NA CONSTRUÇÃO da imagem: baixa a revisão fixada e confere os pesos."""
    import hashlib

    from huggingface_hub import snapshot_download

    snapshot_download(
        MODELO, revision=REVISAO, local_dir=DIR_MODELO, allow_patterns=ARQUIVOS_MODELO
    )
    h = hashlib.sha256()
    with open(f"{DIR_MODELO}/pytorch_model.bin", "rb") as f:
        for bloco in iter(lambda: f.read(1 << 24), b""):
            h.update(bloco)
    if h.hexdigest() != PESOS_SHA256:
        raise RuntimeError(f"pesos com sha256 {h.hexdigest()}, esperado {PESOS_SHA256}")


imagem = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(TORCH, TRANSFORMERS, HF_HUB, "numpy==2.4.6", "soundfile==0.14.0")
    .run_function(_baixar_modelo)
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    .add_local_python_source("nefair")
)

app = modal.App("nefair-ctc-bp400", image=imagem)


def _spec():
    from nefair.models.base import ModelSpec

    return ModelSpec(
        key="bp400_xlsr", provider="local", model_id=MODELO, version=REVISAO, role="asr"
    )


@app.function(gpu=GPU, timeout=900)
def sondar_ambiente() -> dict:
    """Versões efetivas do contêiner: GPU, driver, CUDA do torch, cuDNN.

    O wheel do torch 2.14.0 no `uv.lock` é build CUDA 13, que exige driver >= 580.
    Com driver mais velho, `torch.cuda.is_available()` volta `False` e o trabalho
    rodaria em CPU sem erro — por isso a sonda vem antes de qualquer transcrição.
    """
    return _ambiente()


def _ambiente() -> dict:
    import os
    import subprocess

    import torch
    import transformers

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    disponivel = torch.cuda.is_available()
    # Tudo convertido para tipos nativos: `torch.__version__` é uma subclasse de
    # `str` do próprio torch, e o lado local (sem torch) não consegue desserializá-la.
    return {
        "nvidia_smi": str(smi.stdout.strip() or smi.stderr.strip()),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version() or 0),
        "cuda_disponivel": bool(disponivel),
        "dispositivo": str(torch.cuda.get_device_name(0)) if disponivel else None,
        "transformers": str(transformers.__version__),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
    }


@app.cls(gpu=GPU, timeout=3600, max_containers=1)
class Transcritor:
    """Um contêiner, o modelo carregado uma vez, uma janela por vez."""

    @modal.enter()
    def carregar(self) -> None:
        from nefair.models.asr.ctc import Wav2Vec2CTC

        self.ambiente = _ambiente()
        if not self.ambiente["cuda_disponivel"] or "L4" not in (self.ambiente["dispositivo"] or ""):
            raise RuntimeError(f"GPU inesperada: {self.ambiente}")
        self.asr = Wav2Vec2CTC(spec=_spec(), fonte=DIR_MODELO, dispositivo="cuda")
        self.asr._carregar()
        self.ambiente["estado_efetivo"] = dict(self.asr.estado_efetivo)

    @modal.method()
    def transcrever(self, lote: list[tuple[str, bytes, str]]) -> dict:
        import hashlib
        import io

        import soundfile as sf

        registros = []
        for window_id, dados, sha_esperado in lote:
            sha = hashlib.sha256(dados).hexdigest()
            if sha != sha_esperado:
                registros.append(
                    {"window_id": window_id, "erro": f"sha256 recebido {sha} != {sha_esperado}"}
                )
                continue
            try:
                audio, taxa = sf.read(io.BytesIO(dados), dtype="float32")
                texto = self.asr.transcrever_audio(audio, taxa)
            except Exception as exc:  # noqa: BLE001 - a falha é registrada, não engolida
                registros.append({"window_id": window_id, "erro": f"{type(exc).__name__}: {exc}"})
                continue
            registros.append(
                {
                    "window_id": window_id,
                    "text": str(texto),
                    "duracao_audio_s": float(len(audio) / taxa),
                    "audio_sha256": sha,
                }
            )
        return {"registros": registros, "ambiente": self.ambiente}


# --------------------------------------------------------------------------- #
# Lado local
# --------------------------------------------------------------------------- #
def _janelas() -> list[tuple[str, Path, str]]:
    """As janelas elegíveis (NE e SE), em ordem, com caminho e sha256 do manifesto.

    A região não sai daqui: este script não precisa dela, e nenhum número por
    região é visto antes do portão de sanidade (pré-registro §8).
    """
    import csv

    import pandas as pd

    elegiveis = pd.read_parquet(
        _ROOT / "outputs" / "windows.parquet", columns=["window_id", "region"]
    )
    ids = sorted(elegiveis.loc[elegiveis["region"].isin(["NE", "SE"]), "window_id"])
    with open(_ROOT / "outputs" / "audio_manifest.csv", encoding="utf-8") as f:
        manifesto = {linha["window_id"]: linha for linha in csv.DictReader(f)}
    faltando = [w for w in ids if w not in manifesto]
    if faltando:
        raise RuntimeError(f"{len(faltando)} janelas sem linha no manifesto, ex.: {faltando[:3]}")
    return [(w, _ROOT / "outputs" / manifesto[w]["wav_path"], manifesto[w]["sha256"]) for w in ids]


def _carregar_lote(janelas: list[tuple[str, Path, str]]) -> list[tuple[str, bytes, str]]:
    import hashlib

    lote = []
    for window_id, caminho, sha in janelas:
        dados = caminho.read_bytes()
        if hashlib.sha256(dados).hexdigest() != sha:
            raise RuntimeError(f"{caminho}: sha256 diferente do manifesto; nada foi enviado")
        lote.append((window_id, dados, sha))
    return lote


def _rodar(janelas: list[tuple[str, Path, str]]) -> tuple[list[dict], list[dict], dict]:
    """Transcreve no Modal; reenvia uma vez o que falhou. Devolve (ok, falhas, ambiente)."""
    lotes = [janelas[i : i + TAMANHO_LOTE] for i in range(0, len(janelas), TAMANHO_LOTE)]
    transcritor = Transcritor()
    ok: dict[str, dict] = {}
    falhas: dict[str, str] = {}
    ambiente: dict = {}
    for n, resposta in enumerate(
        transcritor.transcrever.map(_carregar_lote(lote) for lote in lotes), 1
    ):
        ambiente = resposta["ambiente"]
        for r in resposta["registros"]:
            if "erro" in r:
                falhas[r["window_id"]] = r["erro"]
            else:
                ok[r["window_id"]] = r
        print(f"  lote {n}/{len(lotes)}: {len(ok)} ok, {len(falhas)} falhas", flush=True)
    if falhas:
        print(f"  reenviando {len(falhas)} falha(s) uma vez")
        reenviar = [j for j in janelas if j[0] in falhas]
        resposta = transcritor.transcrever.remote(_carregar_lote(reenviar))
        for r in resposta["registros"]:
            if "erro" in r:
                falhas[r["window_id"]] = r["erro"]
            else:
                ok[r["window_id"]] = r
                falhas.pop(r["window_id"], None)
    lista_falhas = [{"window_id": w, "erro": e} for w, e in sorted(falhas.items())]
    return [ok[w] for w in sorted(ok)], lista_falhas, ambiente


def _gravar(destino: Path, registros: list[dict], falhas: list[dict], ambiente: dict) -> None:
    task = ambiente.get("modal_task_id")
    with open(destino, "w", encoding="utf-8") as f:
        for r in registros:
            linha = {
                "window_id": r["window_id"],
                "text": r["text"],
                "model": f"{MODELO}@{REVISAO[:7]}",
                "duracao_audio_s": r["duracao_audio_s"],
                "audio_sha256": r["audio_sha256"],
                "decode": {
                    "decodificacao": "ctc_guloso_argmax_sem_lm",
                    "dtype": "float32",
                    "lote": 1,
                    "revisao": REVISAO,
                    "modal_task_id": task,
                },
            }
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")
    execucao = destino.with_suffix(".execucao.json")
    execucao.write_text(
        json.dumps(
            {
                "modelo": MODELO,
                "revisao": REVISAO,
                "pesos_sha256": PESOS_SHA256,
                "gpu": GPU,
                "ambiente": ambiente,
                "n_registros": len(registros),
                "n_falhas": len(falhas),
                "falhas": falhas,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"-> {destino} ({len(registros)} registros, {len(falhas)} falhas)\n-> {execucao}")


@app.local_entrypoint()
def sonda() -> None:
    print(json.dumps(sondar_ambiente.remote(), indent=1, ensure_ascii=False))


@app.local_entrypoint()
def fumaca(n: int = 3) -> None:
    """As `n` primeiras janelas na GPU (Modal) e na CPU local: os textos têm de bater.

    Pega erro de configuração que só aparece num dos lados (TF32, dispositivo,
    dtype). Precisa do extra `local` no ambiente (`uv run --extra local ...`).
    """
    sys.path.insert(0, str(_ROOT / "src"))
    import soundfile as sf

    from nefair.models.asr.ctc import Wav2Vec2CTC

    janelas = _janelas()[:n]
    gpu, falhas, ambiente = _rodar(janelas)
    if falhas:
        raise RuntimeError(f"falhas na GPU: {falhas}")
    cpu = Wav2Vec2CTC(spec=_spec(), dispositivo="cpu")
    linhas = []
    for (window_id, caminho, _), r in zip(janelas, gpu, strict=True):
        audio, taxa = sf.read(str(caminho), dtype="float32")
        texto_cpu = cpu.transcrever_audio(audio, taxa)
        linhas.append(
            {
                "window_id": window_id,
                "identico": texto_cpu == r["text"],
                "gpu": r["text"],
                "cpu": texto_cpu,
            }
        )
        print(f"  {window_id}: {'idêntico' if texto_cpu == r['text'] else 'DIFERENTE'}")
    SAIDA_FUMACA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA_FUMACA.write_text(
        json.dumps(
            {
                "janelas": linhas,
                "ambiente_gpu": ambiente,
                "estado_cpu": cpu.estado_efetivo,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"-> {SAIDA_FUMACA}")


@app.local_entrypoint()
def principal() -> None:
    janelas = _janelas()
    print(f"{len(janelas)} janelas, lotes de {TAMANHO_LOTE}")
    registros, falhas, ambiente = _rodar(janelas)
    _gravar(SAIDA, registros, falhas, ambiente)


@app.local_entrypoint()
def det(k: int) -> None:
    if k not in (1, 2):
        raise ValueError("k é 1 ou 2")
    janelas = _janelas()[:N_DET]
    registros, falhas, ambiente = _rodar(janelas)
    _gravar(SAIDA.with_name(f"{SAIDA.stem}_det{k}{SAIDA.suffix}"), registros, falhas, ambiente)
