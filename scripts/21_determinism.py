#!/usr/bin/env python
"""Determinismo de um sistema de ASR: a execução principal contra as reexecuções.

Uso:
    uv run scripts/21_determinism.py --system large_v3
    uv run scripts/21_determinism.py --system bp400_xlsr

Protocolo (o do `large_v3`, fixado no `docs/preregistro_familias_asr.md` §7): as
200 primeiras janelas em ordem de `window_id` são transcritas mais duas vezes, em
contêineres ou jobs separados, e gravadas ao lado da principal com os sufixos
`_det1` e `_det2`. Este script compara as três.

Ele torna a afirmação de determinismo (o "600/600 idênticas" do `large_v3`)
verificável por comando, para o `large_v3` e para cada sistema novo — e nenhum dos
fornecedores pesquisados declara
determinismo, então para o Azure o número é medição, não suposição.

A execução principal é a de análise (pré-registro §7). As reexecuções só medem o
ruído; uma divergência não troca a principal por outra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.sistemas import SISTEMAS, ler_transcricoes  # noqa: E402

N_JANELAS = 200
EXEMPLOS = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", required=True, choices=sorted(SISTEMAS))
    return parser.parse_args(argv)


def caminho_det(principal: Path, k: int) -> Path:
    return principal.with_name(f"{principal.stem}_det{k}{principal.suffix}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparar(a: dict[str, str], b: dict[str, str], janelas: list[str]) -> dict:
    iguais = [w for w in janelas if a.get(w) == b.get(w)]
    diferentes = [w for w in janelas if a.get(w) != b.get(w)]
    return {
        "janelas": len(janelas),
        "identicas": len(iguais),
        "diferentes": len(diferentes),
        "exemplos": [{"window_id": w, "a": a.get(w), "b": b.get(w)} for w in diferentes[:EXEMPLOS]],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sistema = SISTEMAS[args.system]
    principal_path = sistema.transcricoes
    dets = [caminho_det(principal_path, k) for k in (1, 2)]
    for p in [principal_path, *dets]:
        if not p.is_file():
            raise FileNotFoundError(f"{p} não existe; rode as reexecuções antes.")

    principal = ler_transcricoes(principal_path)
    det = [ler_transcricoes(p) for p in dets]
    esperadas = sorted(principal)[:N_JANELAS]
    for p, d in zip(dets, det, strict=True):
        if sorted(d) != esperadas:
            raise ValueError(
                f"{p} cobre {len(d)} janelas que não são as {N_JANELAS} primeiras em ordem "
                "(o protocolo do pré-registro)."
            )

    comparacoes = {
        "principal_x_det1": comparar(principal, det[0], esperadas),
        "principal_x_det2": comparar(principal, det[1], esperadas),
        "det1_x_det2": comparar(det[0], det[1], esperadas),
    }
    total = sum(1 for w in esperadas if principal[w] == det[0][w] == det[1][w])
    saida = {
        "system": args.system,
        "protocolo": f"{N_JANELAS} primeiras janelas em ordem de window_id, 3 execuções",
        "arquivos": {str(p): sha256(p) for p in [principal_path, *dets]},
        "det1_det2_bytes_identicos": dets[0].read_bytes() == dets[1].read_bytes(),
        "janelas_identicas_nas_tres": total,
        "transcricoes_identicas": 3 * total,
        "transcricoes_comparadas": 3 * len(esperadas),
        "comparacoes": comparacoes,
    }
    destino = sistema.saidas / f"determinismo_{args.system}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"{args.system}: {total}/{len(esperadas)} janelas idênticas nas três execuções")
    print(f"  = {3 * total}/{3 * len(esperadas)} transcrições")
    for nome, c in comparacoes.items():
        print(f"  {nome}: {c['identicas']}/{c['janelas']} idênticas")
    print(f"  det1 e det2 byte a byte: {saida['det1_det2_bytes_identicos']}")
    print(f"-> {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
