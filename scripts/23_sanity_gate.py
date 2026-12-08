#!/usr/bin/env python
"""Portão de sanidade de um sistema de ASR novo, ANTES de qualquer número por região.

Uso:
    uv run scripts/23_sanity_gate.py --config configs/analysis.yaml --system bp400_xlsr
    uv run scripts/23_sanity_gate.py --config configs/analysis.yaml --system azure

Regras fixadas no `docs/preregistro_familias_asr.md` §8, antes de
qualquer transcrição. O portão existe para pegar um pipeline QUEBRADO (taxa de
amostragem, normalização das features, dtype, decodificação, revisão errada) antes
que ele vire um resultado regional. Nada aqui separa NE de SE: o script nem lê a
coluna de região, e o único número agregado que imprime é das 1.602 janelas juntas.

**G1, estrutural:** 1.602 de 1.602 registros; no máximo 1% vazios; nenhum `<pad>`,
`<s>` ou `</s>`; (só `bp400_xlsr`) todo caractere no vocabulário do modelo; razão
entre palavras da hipótese e da referência, agregada, em [0,75; 1,10]; (só
`bp400_xlsr`) CUDA e GPU L4 confirmadas no registro da execução. `<unk>` é contado
e reportado, não reprova.

**G2, âncora (só `bp400_xlsr`):** WER agregado das 1.602 janelas em [25%; 50%].
Âncora: 38,38% do `leal2025` (Tabela 3). O WER do split `test` sai como descritivo.

Se reprovar: parar. Só se corrigem bugs das classes listadas no pré-registro; a
decodificação nunca muda para caber na faixa.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize  # noqa: E402
from nefair.metrics.wer import HypothesisRow, aggregate_wer, compute_wer_records  # noqa: E402
from nefair.sistemas import SISTEMAS, ler_transcricoes  # noqa: E402

N_ESPERADO = 1602
MAX_VAZIOS = 0.01
RAZAO_PALAVRAS = (0.75, 1.10)
FAIXA_WER = (0.25, 0.50)
PROIBIDOS = ("<pad>", "<s>", "</s>")
# vocab.json do lgris/bp400-xlsr na revisão 22bd0ba: os símbolos de uma letra, mais o
# espaço (o delimitador `|` decodificado).
VOCAB_BP400 = set("aeosrinmdtuclpvqgfhbãéçázjíêxó-õúàôâkyw ")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--system", required=True, choices=["bp400_xlsr", "azure"])
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    version = load_analysis_config(args.config).wer.normalizer_version
    sistema = SISTEMAS[args.system]

    janelas = pd.read_parquet(
        args.windows, columns=["window_id", "region", "split", "speaker_code", "reference_text"]
    )
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    janelas = janelas.drop(columns=["region"])  # o portão é cego para região
    hip = ler_transcricoes(sistema.transcricoes)

    checagens: dict[str, dict] = {}

    def checar(nome: str, ok: bool, valor, regra: str) -> None:
        checagens[nome] = {"ok": bool(ok), "valor": valor, "regra": regra}

    # ---------------------------------------------------------------- G1
    ids = list(janelas["window_id"])
    presentes = [w for w in ids if w in hip]
    checar("registros", len(presentes) == N_ESPERADO, len(presentes), f"== {N_ESPERADO}")
    extras = sorted(set(hip) - set(ids))
    checar("registros_fora_do_recorte", not extras, len(extras), "== 0")
    vazios = sum(1 for w in presentes if not hip[w].strip())
    checar("vazios", vazios <= MAX_VAZIOS * N_ESPERADO, vazios, f"<= {MAX_VAZIOS:.0%}")
    proibidos = {t: sum(hip[w].count(t) for w in presentes) for t in PROIBIDOS}
    checar("tokens_proibidos", not any(proibidos.values()), proibidos, "todos == 0")
    unk = sum(hip[w].count("<unk>") for w in presentes)
    checagens["unk_reportado"] = {"ok": True, "valor": unk, "regra": "contado, não reprova"}
    if args.system == "bp400_xlsr":
        fora = sorted(
            {c for w in presentes for c in hip[w].replace("<unk>", "") if c not in VOCAB_BP400}
        )
        checar("caracteres_fora_do_vocabulario", not fora, fora, "nenhum")
    ref_por_id = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    palavras_hip = sum(len(normalize(hip[w], version).split()) for w in presentes)
    palavras_ref = sum(len(normalize(ref_por_id[w], version).split()) for w in presentes)
    razao = palavras_hip / palavras_ref if palavras_ref else float("nan")
    checar(
        "razao_palavras_hip_ref",
        RAZAO_PALAVRAS[0] <= razao <= RAZAO_PALAVRAS[1],
        round(razao, 4),
        f"em [{RAZAO_PALAVRAS[0]}; {RAZAO_PALAVRAS[1]}]",
    )
    if args.system == "bp400_xlsr":
        execucao = json.loads(sistema.transcricoes.with_suffix(".execucao.json").read_text("utf-8"))
        amb = execucao["ambiente"]
        checar(
            "cuda_l4",
            bool(amb.get("cuda_disponivel")) and "L4" in (amb.get("dispositivo") or ""),
            {"cuda_disponivel": amb.get("cuda_disponivel"), "dispositivo": amb.get("dispositivo")},
            "CUDA disponível e GPU L4",
        )

    # ---------------------------------------------------------------- G2
    registros, _ = compute_wer_records(
        [
            HypothesisRow(
                window_id=w, speaker_code=f, model_key=sistema.model_key, hypothesis=hip[w]
            )
            for w, f in zip(janelas["window_id"], janelas["speaker_code"], strict=True)
            if w in hip
        ],
        ref_por_id,
        version=version,
    )
    wer = aggregate_wer(registros).wer_pooled
    if args.system == "bp400_xlsr":
        checar(
            "wer_agregado",
            FAIXA_WER[0] <= wer <= FAIXA_WER[1],
            round(wer, 4),
            f"em [{FAIXA_WER[0]}; {FAIXA_WER[1]}]",
        )
    else:
        checagens["wer_agregado"] = {
            "ok": True,
            "valor": round(wer, 4),
            "regra": "descritivo (G2 só no bp400)",
        }
    teste = set(janelas.loc[janelas["split"] == "test", "window_id"])
    wer_teste = aggregate_wer([r for r in registros if r.window_id in teste]).wer_pooled
    checagens["wer_split_test_descritivo"] = {
        "ok": True,
        "valor": round(wer_teste, 4),
        "regra": "descritivo",
    }

    aprovado = all(c["ok"] for c in checagens.values())
    saida = {
        "system": args.system,
        "preregistro": "docs/preregistro_familias_asr.md §8",
        "aprovado": aprovado,
        "checagens": checagens,
    }
    destino = sistema.saidas / f"portao_{args.system}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for nome, c in checagens.items():
        print(f"  {'ok ' if c['ok'] else 'REPROVA'}  {nome}: {c['valor']}  ({c['regra']})")
    print(f"\n{args.system}: portão {'APROVADO' if aprovado else 'REPROVADO'} -> {destino}")
    return 0 if aprovado else 1


if __name__ == "__main__":
    raise SystemExit(main())
