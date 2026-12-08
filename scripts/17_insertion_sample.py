#!/usr/bin/env python
"""Amostra cega de inserções NE e SE para inspeção manual com áudio.

Uso:
    uv run scripts/17_insertion_sample.py --config configs/analysis.yaml
    uv run scripts/17_insertion_sample.py --config configs/analysis.yaml --per-region 30

A inserção carrega +0,45 pp da lacuna (IC não cruza zero). Ginjala et al. (2026,
preprint) reportam que muitas inserções não-repetitivas são DESALINHAMENTO
fonético que o algoritmo marca como inserção. Antes de escrever a frase de
mecanismo, um humano precisa olhar uma amostra.

**Por que NE e SE, e não só NE.** A pergunta que protege o texto é sobre a
LACUNA: a inserção do NE é de outra natureza que a do SE? Uma amostra só do NE
diz a composição das inserções do NE, mas não diz se o excesso do NE é de
alucinação ou de desalinhamento — para isso é preciso o mesmo retrato do SE.

**Por que cega.** Quem classifica sabe a hipótese do estudo. As duas regiões
são intercaladas numa ordem única e o rótulo de região fica fora da tela até o
fim. O `birth_state` também, porque entrega a região.

**Por que com áudio.** Pelo texto dá para separar alucinação de desalinhamento,
mas há uma terceira possibilidade que o texto não decide: o falante DISSE a
palavra e a referência a omitiu (repetição, falso começo). A referência do MuPe
nasceu de WhisperX revisado por humanos, e as inserções mais frequentes (`eu`,
`a`, `o`, `e`) têm cara de repetição limpa da referência. Só o ouvido separa.

**Amostragem determinística, sem gerador aleatório.** Cada palavra inserida
recebe um id estável (`<janela>:h<posição na hipótese>`) e a ordem é o sha256
desse id. A amostra são as N primeiras de cada região nessa ordem — equivale a
uma amostra aleatória simples das palavras inseridas, que é a unidade que o WER
agregado conta. Nenhum limite por falante: um limite deslocaria a amostra para
falantes que inserem pouco, e o número que a amostra protege é o agregado.

**Localização no áudio.** A janela é a concatenação dos segmentos do corpus, sem
os intervalos entre eles; a referência da janela é a junção dos `normalized_text`
desses segmentos (verificado: 1.602 de 1.602). Então a palavra de referência de
índice `i` cai num segmento conhecido, e o segmento tem posição conhecida no WAV
da janela. O recorte de áudio cobre o(s) segmento(s) dos dois vizinhos da
inserção, com margem. A conferência dessas duas igualdades é feita aqui, por
janela amostrada, e falha alto se não valer.

Saídas:
- `outputs/insertion_sample_v1.json` — a amostra; traz trechos das transcrições e fica
  fora do git.
- `outputs/insertion_clips/*.mp4` — os recortes, fora do git (regeneráveis).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path

import jiwer
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize, normalize_pair  # noqa: E402
from nefair.metrics.wer import extract_edit_pairs  # noqa: E402

# Colunas de alinhamento mostradas de cada lado da inserção.
CONTEXTO = 12
# Margem do recorte de áudio antes e depois do(s) segmento(s) da inserção.
MARGEM_S = 1.5

_SPLIT_ONLY = jiwer.Compose([jiwer.ReduceToListOfListOfWords(word_delimiter=" ")])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument("--metadata", type=Path, default=Path("outputs/asr/metadados.parquet"))
    parser.add_argument("--audio", type=Path, default=Path("outputs/audio"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--per-region", type=int, default=30)
    parser.add_argument(
        "--no-audio", action="store_true", help="Só o JSON; não recorta nem codifica áudio."
    )
    return parser.parse_args(argv)


def ordem(item_id: str) -> str:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()


def colunas_de_alinhamento(ref_words: list[str], hyp_words: list[str]) -> list[dict]:
    """Alinhamento como lista de colunas `{op, ref, hyp, ref_idx, hyp_idx}`.

    Mesmo `jiwer.process_words` sobre o mesmo texto normalizado que
    `extract_edit_pairs` usa; a diferença é que aqui os acertos também viram
    coluna (são o contexto que o leitor precisa) e cada coluna guarda o índice
    na hipótese, que `EditPair` não guarda.
    """
    out = jiwer.process_words(
        " ".join(ref_words),
        " ".join(hyp_words),
        reference_transform=_SPLIT_ONLY,
        hypothesis_transform=_SPLIT_ONLY,
    )
    cols: list[dict] = []
    for ch in out.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for k in range(ch.ref_end_idx - ch.ref_start_idx):
                cols.append(
                    {
                        "op": ch.type,
                        "ref": ref_words[ch.ref_start_idx + k],
                        "hyp": hyp_words[ch.hyp_start_idx + k],
                        "ref_idx": ch.ref_start_idx + k,
                        "hyp_idx": ch.hyp_start_idx + k,
                    }
                )
        elif ch.type == "insert":
            for k in range(ch.hyp_end_idx - ch.hyp_start_idx):
                cols.append(
                    {
                        "op": "insert",
                        "ref": "",
                        "hyp": hyp_words[ch.hyp_start_idx + k],
                        "ref_idx": ch.ref_start_idx,
                        "hyp_idx": ch.hyp_start_idx + k,
                    }
                )
        elif ch.type == "delete":
            for k in range(ch.ref_end_idx - ch.ref_start_idx):
                cols.append(
                    {
                        "op": "delete",
                        "ref": ref_words[ch.ref_start_idx + k],
                        "hyp": "",
                        "ref_idx": ch.ref_start_idx + k,
                        "hyp_idx": ch.hyp_start_idx,
                    }
                )
        else:  # pragma: no cover
            raise AssertionError(ch.type)
    return cols


def segmento_de_palavra(contagens: list[int]) -> list[int]:
    """Para cada palavra de referência da janela, o índice do seu segmento."""
    return [s for s, n in enumerate(contagens) for _ in range(n)]


def recortar(wav_path: Path, ini_s: float, fim_s: float, destino: Path) -> None:
    """Recorta [ini_s, fim_s) do WAV e grava AAC em `destino` via `afconvert` (macOS)."""
    with wave.open(str(wav_path), "rb") as src:
        taxa = src.getframerate()
        src.setpos(int(round(ini_s * taxa)))
        quadros = src.readframes(int(round((fim_s - ini_s) * taxa)))
        params = src.getparams()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = Path(tmp) / "clip.wav"
        with wave.open(str(tmp_wav), "wb") as dst:
            dst.setparams(params)
            dst.writeframes(quadros)
        subprocess.run(
            ["afconvert", "-f", "mp4f", "-d", "aac", "-b", "32000", str(tmp_wav), str(destino)],
            check=True,
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    version = config.wer.normalizer_version

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    janela_de = {r.window_id: r for r in janelas.itertuples(index=False)}

    hipotese_de: dict[str, str] = {}
    for linha in args.transcriptions.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            obj = json.loads(linha)
            hipotese_de[obj["window_id"]] = obj["text"]

    meta = pd.read_parquet(
        args.metadata,
        columns=[
            "file_path",
            "normalized_text",
            "duration",
            "speaker_type",
            "speaker_code",
            "birth_state",
        ],
    )
    seg = meta.drop_duplicates("file_path").set_index("file_path")
    estado_de = (
        meta[meta["speaker_type"] == "R"]
        .drop_duplicates("speaker_code")
        .set_index("speaker_code")["birth_state"]
        .to_dict()
    )

    # 1. Todas as palavras inseridas, com id estável.
    candidatas: list[dict] = []
    total_por_regiao: Counter[str] = Counter()
    for wid, jan in janela_de.items():
        if wid not in hipotese_de:
            continue
        ref_norm, hyp_norm = normalize_pair(jan.reference_text, hipotese_de[wid], version)
        if not ref_norm or not hyp_norm:
            continue
        ref_words, hyp_words = ref_norm.split(), hyp_norm.split()
        cols = colunas_de_alinhamento(ref_words, hyp_words)
        ins = [c for c in cols if c["op"] == "insert"]
        # Invariante: as mesmas inserções que `extract_edit_pairs` conta.
        esperado = sum(
            p.kind == "insert"
            for p in extract_edit_pairs(jan.reference_text, hipotese_de[wid], version=version)
        )
        if len(ins) != esperado:
            raise AssertionError(f"{wid}: {len(ins)} inserções aqui contra {esperado} no WER")
        total_por_regiao[jan.region] += len(ins)
        for c in ins:
            item_id = f"{wid}:h{c['hyp_idx']}"
            candidatas.append(
                {"id": item_id, "window_id": wid, "region": jan.region, "_col": c, "_cols": cols}
            )

    # 2. Amostra: as N primeiras de cada região na ordem do sha256.
    candidatas.sort(key=lambda d: ordem(d["id"]))
    escolhidas: list[dict] = []
    por_regiao: Counter[str] = Counter()
    for d in candidatas:
        if por_regiao[d["region"]] < args.per_region:
            escolhidas.append(d)
            por_regiao[d["region"]] += 1

    # Ordem de EXIBIÇÃO, separada da de seleção. Na ordem de seleção o SE (três
    # vezes mais inserções) completa as suas 30 cedo e o fim da fila sai todo NE,
    # o que quebraria a cegueira. Um segundo hash, independente da região, mistura.
    escolhidas.sort(key=lambda d: ordem("exibicao|" + d["id"]))

    clips_dir = args.outputs / "insertion_clips"
    if not args.no_audio:
        clips_dir.mkdir(parents=True, exist_ok=True)

    itens: list[dict] = []
    for pos, d in enumerate(escolhidas, start=1):
        jan = janela_de[d["window_id"]]
        cols, alvo = d["_cols"], d["_col"]
        k = cols.index(alvo)
        trecho = cols[max(0, k - CONTEXTO) : k + CONTEXTO + 1]

        # Bloco de inserção contíguo a que a palavra pertence.
        a = k
        while a > 0 and cols[a - 1]["op"] == "insert":
            a -= 1
        b = k
        while b + 1 < len(cols) and cols[b + 1]["op"] == "insert":
            b += 1

        # 3. Localização no áudio.
        paths = list(jan.segment_file_paths)
        contagens = [len(normalize(seg.at[p, "normalized_text"], version).split()) for p in paths]
        n_ref = len(normalize(jan.reference_text, version).split())
        if sum(contagens) != n_ref:
            raise AssertionError(f"{jan.window_id}: soma por segmento {sum(contagens)} != {n_ref}")
        duracoes = [float(seg.at[p, "duration"]) for p in paths]
        inicio = [sum(duracoes[:i]) for i in range(len(duracoes))]
        de_palavra = segmento_de_palavra(contagens)
        r = alvo["ref_idx"]  # a inserção fica ANTES da palavra de referência r
        vizinhos = {de_palavra[i] for i in (r - 1, r) if 0 <= i < n_ref}
        s0, s1 = min(vizinhos), max(vizinhos)
        nucleo_ini, nucleo_fim = inicio[s0], inicio[s1] + duracoes[s1]
        total_s = sum(duracoes)
        clip_ini = max(0.0, nucleo_ini - MARGEM_S)
        clip_fim = min(total_s, nucleo_fim + MARGEM_S)

        wav_path = args.audio / jan.speaker_code / f"{jan.window_id}.wav"
        with wave.open(str(wav_path), "rb") as w:
            dur_wav = w.getnframes() / w.getframerate()
        if abs(dur_wav - total_s) > 0.05:
            raise AssertionError(f"{jan.window_id}: WAV {dur_wav:.3f}s != segmentos {total_s:.3f}s")

        clip_nome = f"ins_{pos:02d}.mp4"
        if not args.no_audio:
            recortar(wav_path, clip_ini, clip_fim, clips_dir / clip_nome)

        itens.append(
            {
                "id": d["id"],
                "ordem": pos,
                "region": jan.region,
                "speaker_code": jan.speaker_code,
                "birth_state": estado_de.get(jan.speaker_code, ""),
                "window_id": jan.window_id,
                "palavra": alvo["hyp"],
                "bloco": [c["hyp"] for c in cols[a : b + 1]],
                "contexto": [
                    {"op": c["op"], "ref": c["ref"], "hyp": c["hyp"], "alvo": c is alvo}
                    for c in trecho
                ],
                "clip": clip_nome,
                "clip_s": round(clip_fim - clip_ini, 3),
                "trecho_no_clip_s": [
                    round(nucleo_ini - clip_ini, 3),
                    round(nucleo_fim - clip_ini, 3),
                ],
                "janela_s": [round(clip_ini, 3), round(clip_fim, 3)],
            }
        )

    saida = {
        "descricao": (
            "Amostra cega de palavras inseridas pelo large-v3, NE e SE, para inspeção com áudio."
        ),
        "normalizer_version": version,
        "selecao": "sha256 do id '<window_id>:h<indice na hipotese>', N primeiras por regiao",
        "exibicao": "sha256 de 'exibicao|<id>', independente da regiao; campo 'ordem' dos itens",
        "por_regiao": args.per_region,
        "inseridas_no_universo": dict(sorted(total_por_regiao.items())),
        "categorias": {
            "alucinacao": "o falante não disse nada que corresponda à palavra",
            "desalinhamento": (
                "o som existe, mas pertence a uma palavra vizinha; o alinhador partiu ou juntou"
            ),
            "omitida_na_referencia": "o falante disse a palavra e a referência deixou de fora",
            "forma_escrita": "vem de como o Whisper escreve número, data ou contração (80 -> 1980)",
            "indecidivel": "o áudio não permite decidir",
        },
        "itens": itens,
    }
    destino = args.outputs / "insertion_sample_v1.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"inseridas no universo: {dict(total_por_regiao)}")
    print(f"amostra: {dict(por_regiao)}  ->  {destino}")
    falantes = Counter((i["region"], i["speaker_code"]) for i in itens)
    for reg in ("NE", "SE"):
        f = Counter({k[1]: v for k, v in falantes.items() if k[0] == reg})
        print(f"  {reg}: {len(f)} falantes; mais frequente {f.most_common(3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
