#!/usr/bin/env python
"""Recupera escolaridade da narrativa — valida nos 47, depois aplica nos 118.

Uso:
    uv run scripts/15_recover_schooling.py --config configs/schooling.yaml --mode validate
    uv run scripts/15_recover_schooling.py --config configs/schooling.yaml --mode apply
    uv run scripts/15_recover_schooling.py --config configs/schooling.yaml --mode validate --fake

O `--mode validate` roda sobre os falantes que TÊM `education` registrado e
compara contra o registro. O portão está pré-registrado em
`configs/schooling.yaml` e é avaliado aqui; `--mode apply` **se recusa a rodar**
se o portão não tiver sido aprovado antes, porque aplicar um protocolo não
validado a 118 falantes e usá-lo para ajustar a lacuna regional seria pior que
não ajustar.

Por que isto existe, em uma frase: entre os 47 falantes com escolaridade
registrada, o desequilíbrio de composição entre as regiões é sozinho suficiente
para explicar a lacuna regional de WER inteira, e sem a covariável não há como
separar efeito de variedade de efeito de escolaridade neste corpus.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.corpus.schooling import (  # noqa: E402
    INDETERMINADO,
    Codificacao,
    avaliar,
    extract_passages,
    parse_resposta,
    render_prompt,
)
from nefair.models.base import ModelSpec  # noqa: E402
from nefair.models.llm.clients import build_text_qa  # noqa: E402
from nefair.run.runner import call_with_retry  # noqa: E402
from nefair.schema import ExclusionLedger, append_jsonl, read_jsonl, stable_hash  # noqa: E402

DROP_SEM_MARCADOR = "nenhum marcador de escolaridade no depoimento"
DROP_RESPOSTA_INVALIDA = "resposta fora do contrato"
DROP_FALHA_PROVEDOR = "falha de provedor apos as tentativas"


def _req(mapa: dict, chave: str, onde: str):
    """Acesso que falha alto em chave ausente, no padrão do `config.py`."""
    if chave not in mapa:
        raise ValueError(f"chave obrigatória '{chave}' ausente em {onde}")
    return mapa[chave]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recuperação de escolaridade da narrativa.")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=("validate", "apply"))
    p.add_argument("--metadata", type=Path, default=Path("outputs/asr/metadados.parquet"))
    p.add_argument("--confounders", type=Path, default=Path("outputs/asr/confundidores.parquet"))
    p.add_argument("--speakers", type=Path, default=Path("outputs/wer_por_falante_v1.csv"))
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--env", type=Path, default=Path(".env"))
    p.add_argument(
        "--fake",
        action="store_true",
        help="Leitor falso determinístico; exercita o pipeline sem rede nem custo.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ext = _req(cfg, "extraction", args.config.name)
    mdl = _req(cfg, "model", args.config.name)
    mapeamento = _req(cfg, "mapping", args.config.name)
    portao = _req(cfg, "gate", args.config.name)

    from nefair.config import load_dotenv  # noqa: PLC0415 - só aqui

    load_dotenv(args.env)

    # ------------------------------------------------------------- entradas
    falantes = pd.read_csv(args.speakers)
    conf = pd.read_parquet(args.confounders, columns=["speaker_code", "education"])
    falantes = falantes.merge(conf, on="speaker_code", how="left")
    tem_registro = falantes["education"].notna() & (falantes["education"] != "unknown")
    alvo = falantes[tem_registro] if args.mode == "validate" else falantes[~tem_registro]
    registrado = dict(zip(falantes["speaker_code"], falantes["education"], strict=True))
    regiao = dict(zip(falantes["speaker_code"], falantes["region"], strict=True))

    print(
        f"- modo: {args.mode} | falantes alvo: {len(alvo)} "
        f"(NE {(alvo.region == 'NE').sum()}, SE {(alvo.region == 'SE').sum()})"
    )

    if args.mode == "apply":
        veredito = args.outputs / "schooling_gate.json"
        if not veredito.is_file():
            raise SystemExit(
                f"portão não avaliado: {veredito} não existe. Rode --mode validate primeiro."
            )
        registro = json.loads(veredito.read_text(encoding="utf-8"))
        if registro.get("fake"):
            raise SystemExit(
                f"{veredito} foi produzido por execução `--fake`, que não mede nada. "
                "Rode --mode validate de verdade antes de aplicar."
            )
        if not registro.get("aprovado"):
            raise SystemExit(
                "portão REPROVADO na validação: o protocolo não é confiável o bastante para "
                "ajustar a lacuna regional. A limitação entra declarada no texto em vez disso."
            )

    meta = pd.read_parquet(
        args.metadata,
        columns=[
            "speaker_code",
            str(_req(ext, "reference_field", "extraction")),
            "audio_name",
            "start_time",
        ],
    )
    passagens = extract_passages(
        meta,
        list(alvo["speaker_code"]),
        reference_field=str(_req(ext, "reference_field", "extraction")),
        context_segments=int(_req(ext, "context_segments", "extraction")),
        max_segments=int(_req(ext, "max_segments", "extraction")),
    )

    # --------------------------------------------------------------- leitor
    spec = ModelSpec(
        key="schooling_coder",
        provider=str(_req(mdl, "provider", "model")),
        model_id=str(_req(mdl, "model_id", "model")),
        version=str(_req(mdl, "version", "model")),
        role=str(_req(mdl, "role", "model")),
        family=str(mdl.get("family", "")),
        params=dict(_req(mdl, "params", "model")),
    )
    leitor = build_text_qa(spec, force_fake=args.fake)
    cache_path = args.outputs / Path(str(_req(cfg, "cache_path", args.config.name))).name
    # Cache ausente é o primeiro uso, não erro: `read_jsonl` levanta em arquivo
    # inexistente, então a ausência é tratada aqui como dicionário vazio.
    cache = (
        {linha["chave"]: linha["raw"] for linha in read_jsonl(cache_path) if "chave" in linha}
        if cache_path.is_file()
        else {}
    )
    print(f"- leitor: {spec.provider}/{spec.model_id} | cache: {len(cache)} respostas")

    # ------------------------------------------------------------ codificação
    trilha = ExclusionLedger(unit="falante")
    codificado: dict[str, Codificacao] = {}
    n_cache = n_chamadas = 0
    for codigo in sorted(alvo["speaker_code"]):
        trilha.total_in += 1
        trechos = passagens.get(codigo, [])
        if not trechos:
            trilha.drop(DROP_SEM_MARCADOR)
            continue
        prompt = render_prompt(trechos, mapeamento)
        # A chave vem do spec EFETIVO do leitor, nunca do pedido: `force_fake`
        # troca o provider para 'fake' ao construir, e usar o spec original
        # faria uma execucao falsa envenenar o cache da real com a mesma chave.
        chave = stable_hash({"prompt": prompt, "model": leitor.spec.fingerprint()})
        raw = cache.get(chave)
        if raw is None:
            # `call_with_retry` devolve `(resultado, erro)`; o próprio `QAResult`
            # também carrega um `error`. Os dois precisam ser checados: o
            # primeiro é falha de transporte, o segundo é recusa do provedor.
            resultado, erro = call_with_retry(lambda p=prompt: leitor.answer(p), max_retries=4)
            if erro or resultado is None or getattr(resultado, "error", ""):
                print(f"    {codigo}: {erro or getattr(resultado, 'error', '')}")
                trilha.drop(DROP_FALHA_PROVEDOR)
                continue
            raw = resultado.raw_text
            n_chamadas += 1
            # Erro nunca entra no cache, para que a retomada retente.
            append_jsonl(cache_path, {"chave": chave, "speaker_code": codigo, "raw": raw})
        else:
            n_cache += 1
        try:
            codificado[codigo] = parse_resposta(raw)
        except ValueError as erro:
            print(f"    {codigo}: {erro}")
            trilha.drop(DROP_RESPOSTA_INVALIDA)
            continue
        trilha.kept += 1
    trilha.assert_balanced()
    print("\n".join(trilha.to_markdown()))
    print(f"\n- chamadas novas: {n_chamadas} | servidas do cache: {n_cache}")

    nd = sum(1 for c in codificado.values() if c.nivel == INDETERMINADO)
    print(f"- codificados: {len(codificado)} | indeterminados: {nd}")
    print("\n=== distribuição recuperada ===")
    dist = pd.Series([c.nivel for c in codificado.values()]).value_counts()
    for nivel, n in dist.items():
        print(f"  {nivel:<15} {n}")

    destino = args.outputs
    linhas = [
        {
            "speaker_code": codigo,
            "region": regiao[codigo],
            "education_registrado": registrado.get(codigo, ""),
            "education_recuperado": c.nivel,
            "declarado": c.declarado,
            "confianca": c.confianca,
            "frase_bruta": c.frase_bruta,
            "citacao": c.citacao,
        }
        for codigo, c in sorted(codificado.items())
    ]
    sufixo = "validacao" if args.mode == "validate" else "aplicacao"
    pd.DataFrame(linhas).to_csv(destino / f"schooling_{sufixo}.csv", index=False)

    # --------------------------------------------------------------- portão
    if args.mode == "validate":
        conc = avaliar(
            codificado,
            registrado,
            regiao,
            low_levels=tuple(_req(portao, "low_levels", "gate")),
        )
        min_bin = float(_req(portao, "binary_agreement_min", "gate"))
        max_ind = float(_req(portao, "indeterminate_max", "gate"))
        max_lac = float(_req(portao, "max_regional_agreement_gap", "gate"))

        print("\n=== PORTÃO (critérios pré-registrados em configs/schooling.yaml) ===")
        checks = {
            f"concordância binária ≥ {min_bin:.2f}": (
                conc.acerto_binario,
                conc.acerto_binario >= min_bin,
            ),
            f"indeterminados ≤ {max_ind:.2f}": (
                conc.frac_indeterminado,
                conc.frac_indeterminado <= max_ind,
            ),
            f"lacuna regional de concordância ≤ {max_lac:.2f}": (
                conc.lacuna_regional,
                conc.lacuna_regional <= max_lac,
            ),
        }
        for rotulo, (valor, ok) in checks.items():
            print(f"  [{'OK ' if ok else 'FALHA'}] {rotulo:<42} observado {valor:.3f}")
        print(f"\n  concordância exata (6 categorias): {conc.acerto_exato:.3f}")
        print(f"  concordância binária por região: {conc.acerto_binario_por_regiao}")
        print("\n  matriz registrado × recuperado:")
        for verdade, linha in sorted(conc.matriz.items()):
            print(f"    {verdade:<12} -> {dict(sorted(linha.items()))}")

        aprovado = all(ok for _, ok in checks.values())
        print(f"\n  VEREDITO: {'APROVADO' if aprovado else 'REPROVADO'}")
        if not aprovado:
            print(
                "  O protocolo não é confiável o bastante para ajustar a lacuna regional.\n"
                "  A limitação entra declarada no texto, como entraria\n"
                "  sem esta recuperação."
            )
        (destino / "schooling_gate.json").write_text(
            json.dumps(
                {
                    "aprovado": aprovado,
                    "n": conc.n,
                    "n_indeterminado": conc.n_indeterminado,
                    "acerto_exato": conc.acerto_exato,
                    "acerto_binario": conc.acerto_binario,
                    "acerto_binario_por_regiao": conc.acerto_binario_por_regiao,
                    "lacuna_regional": conc.lacuna_regional,
                    "matriz": conc.matriz,
                    "criterios": {
                        "binary_agreement_min": min_bin,
                        "indeterminate_max": max_ind,
                        "max_regional_agreement_gap": max_lac,
                    },
                    "modelo": spec.fingerprint(),
                    "fake": args.fake,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"\n# escritos em {destino}: schooling_validacao.csv, schooling_gate.json")
    else:
        print(f"\n# escrito em {destino}: schooling_aplicacao.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
