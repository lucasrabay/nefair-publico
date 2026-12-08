#!/usr/bin/env python
"""Leave-one-out: a lacuna depende de poucos falantes?

Uso:
    uv run scripts/10_robustness.py --config configs/analysis.yaml

A preocupação é que duas ou três transcrições muito ruins (por exemplo, de um
falante que gagueja) estejam puxando o efeito, já que o IC encosta em zero.

A previsão, declarada ANTES de rodar para que o resultado não seja lido como
confirmação do que se quis achar: esperamos estabilidade. Dois fatos já medidos
apontam para isso. O pior falante do conjunto inteiro é do **SE** (25,1% contra
19,4% do pior do NE) — uma lacuna puxada por catástrofes no NE teria outra
forma. E o aparamento simétrico (`08_wer_regional.py`) mostra a lacuna subindo,
não caindo, ao cortar a mesma fração de falantes das duas regiões.

O que este script acrescenta é o teste caso a caso, com IC refeito a cada
remoção — a forma que permite nomear os falantes influentes.

**Detalhe que muda o resultado:** a cada remoção, as reamostras são refeitas
sobre o conjunto restante. Reusar as reamostras do conjunto completo e só filtrar
depois manteria o falante removido no desenho (as reamostras continuariam
sorteando 33 do NE de um pool que não o tem mais), e o IC sairia errado para
menos. A semente é a mesma em todas as remoções, então a variação entre linhas
vem do dado e não do sorteio.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.wer_gap import gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.wer import HypothesisRow, compute_wer_records  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leave-one-speaker-out e leave-one-recording-out da lacuna."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
    )
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--normalizer", default=None)
    parser.add_argument("--model-key", default="large_v3")
    parser.add_argument(
        "--top", type=int, default=10, help="Quantos falantes influentes listar (default: 10)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    version = args.normalizer or config.wer.normalizer_version
    boot = config.wer_bootstrap

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))
    gravacao_de = dict(zip(janelas["window_id"], janelas["audio_name"], strict=True))
    regiao_de_falante = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))

    cache: dict[str, str] = {}
    for linha in args.transcriptions.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            obj = json.loads(linha)
            cache[obj["window_id"]] = obj["text"]

    registros, trilha = compute_wer_records(
        [
            HypothesisRow(
                window_id=w,
                speaker_code=falante_de[w],
                model_key=args.model_key,
                hypothesis=cache[w],
            )
            for w in sorted(janelas["window_id"])
            if w in cache
        ],
        referencias,
        version=version,
    )
    trilha.assert_balanced()

    def estimar(subset) -> object:
        frame = pd.DataFrame(
            {
                "speaker_code": [r.speaker_code for r in subset],
                "region": [regiao_de_falante[r.speaker_code] for r in subset],
            }
        )
        reamostras = make_speaker_resamples(
            frame,
            n_resamples=boot.n_resamples,
            seed=boot.seed,
            stratify_by=boot.stratify_by,
        )
        return gap_with_ci(
            subset, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level
        )

    base = estimar(registros)
    print(
        f"- normalizador: {version} | bootstrap {boot.n_resamples}× semente {boot.seed}\n"
        f"- lacuna completa: {base.gap_pp:+.2f} pp  "  # type: ignore[attr-defined]
        f"IC [{base.ci_lo_pp:+.2f}, {base.ci_hi_pp:+.2f}]  "  # type: ignore[attr-defined]
        f"({'cruza zero' if base.crosses_zero else 'NÃO cruza'})"  # type: ignore[attr-defined]
    )

    # ------------------------------------------------- leave-one-speaker-out
    falantes = sorted({r.speaker_code for r in registros})
    print(f"\n=== Leave-one-speaker-out ({len(falantes)} falantes) ===")
    linhas = []
    for falante in falantes:
        subset = [r for r in registros if r.speaker_code != falante]
        est = estimar(subset)
        linhas.append(
            {
                "unit": "speaker",
                "dropped": falante,
                "region": regiao_de_falante[falante],
                "gap_pp": est.gap_pp,  # type: ignore[attr-defined]
                "ci_lo_pp": est.ci_lo_pp,  # type: ignore[attr-defined]
                "ci_hi_pp": est.ci_hi_pp,  # type: ignore[attr-defined]
                "crosses_zero": est.crosses_zero,  # type: ignore[attr-defined]
                "delta_pp": est.gap_pp - base.gap_pp,  # type: ignore[attr-defined]
            }
        )
    loo = pd.DataFrame(linhas)
    inverte = loo[loo["gap_pp"] <= 0]
    cruza = loo[loo["crosses_zero"]]
    print(
        f"  quedas que INVERTEM o sinal da lacuna: {len(inverte)} de {len(loo)}\n"
        f"  quedas que fazem o IC CRUZAR zero:     {len(cruza)} de {len(loo)}\n"
        f"  faixa da lacuna: [{loo['gap_pp'].min():+.2f}, {loo['gap_pp'].max():+.2f}] pp"
    )
    if len(cruza):
        print("  falantes cuja remoção faz o IC cruzar zero:")
        for _, linha in cruza.sort_values("gap_pp").iterrows():
            print(
                f"    {linha['dropped']:<14} ({linha['region']}) lacuna {linha['gap_pp']:+.2f} pp "
                f"IC [{linha['ci_lo_pp']:+.2f}, {linha['ci_hi_pp']:+.2f}]"
            )

    print(f"\n  {args.top} falantes mais influentes (|Δ| na lacuna):")
    for _, linha in (
        loo.reindex(loo["delta_pp"].abs().sort_values(ascending=False).index)
        .head(args.top)
        .iterrows()
    ):
        print(
            f"    {linha['dropped']:<14} ({linha['region']}) Δ {linha['delta_pp']:+.3f} pp "
            f"→ lacuna {linha['gap_pp']:+.2f}  "
            f"IC [{linha['ci_lo_pp']:+.2f}, {linha['ci_hi_pp']:+.2f}]"
        )

    # ----------------------------------------------- leave-one-recording-out
    gravacoes = sorted({gravacao_de[r.window_id] for r in registros})
    print(f"\n=== Leave-one-recording-out ({len(gravacoes)} gravações) ===")
    linhas_grav = []
    for gravacao in gravacoes:
        subset = [r for r in registros if gravacao_de[r.window_id] != gravacao]
        # Uma gravação pode ser o único material de um falante; se a remoção
        # esvaziar um estrato inteiro a estimativa não existe, e isso é pulado
        # com registro em vez de virar exceção.
        restantes = {regiao_de_falante[r.speaker_code] for r in subset}
        if restantes != {"NE", "SE"}:
            linhas_grav.append(
                {"unit": "recording", "dropped": gravacao, "gap_pp": None, "skipped": True}
            )
            continue
        est = estimar(subset)
        linhas_grav.append(
            {
                "unit": "recording",
                "dropped": gravacao,
                "gap_pp": est.gap_pp,  # type: ignore[attr-defined]
                "ci_lo_pp": est.ci_lo_pp,  # type: ignore[attr-defined]
                "ci_hi_pp": est.ci_hi_pp,  # type: ignore[attr-defined]
                "crosses_zero": est.crosses_zero,  # type: ignore[attr-defined]
                "delta_pp": est.gap_pp - base.gap_pp,  # type: ignore[attr-defined]
                "skipped": False,
            }
        )
    loo_g = pd.DataFrame(linhas_grav)
    validas = loo_g[~loo_g["skipped"]]
    print(
        f"  avaliadas: {len(validas)} | puladas (esvaziariam um estrato): "
        f"{int(loo_g['skipped'].sum())}\n"
        f"  quedas que INVERTEM o sinal: {int((validas['gap_pp'] <= 0).sum())}\n"
        f"  quedas que fazem o IC CRUZAR zero: {int(validas['crosses_zero'].sum())}\n"
        f"  faixa da lacuna: [{validas['gap_pp'].min():+.2f}, {validas['gap_pp'].max():+.2f}] pp"
    )
    print(f"\n  {args.top} gravações mais influentes:")
    for _, linha in (
        validas.reindex(validas["delta_pp"].abs().sort_values(ascending=False).index)
        .head(args.top)
        .iterrows()
    ):
        print(
            f"    {linha['dropped']:<22} Δ {linha['delta_pp']:+.3f} pp "
            f"→ lacuna {linha['gap_pp']:+.2f}"
        )

    destino = args.outputs
    todas = pd.concat([loo, loo_g], ignore_index=True)
    todas.to_csv(destino / f"leave_one_out_{version}.csv", index=False)
    (destino / f"leave_one_out_{version}.json").write_text(
        json.dumps(
            {
                "normalizer_version": version,
                "base_gap_pp": base.gap_pp,  # type: ignore[attr-defined]
                "base_ci": [base.ci_lo_pp, base.ci_hi_pp],  # type: ignore[attr-defined]
                "bootstrap": {"n_resamples": boot.n_resamples, "seed": boot.seed},
                "speaker": {
                    "n": len(loo),
                    "n_sign_flips": int((loo["gap_pp"] <= 0).sum()),
                    "n_ci_crosses_zero": int(loo["crosses_zero"].sum()),
                    "gap_min_pp": float(loo["gap_pp"].min()),
                    "gap_max_pp": float(loo["gap_pp"].max()),
                },
                "recording": {
                    "n_evaluated": len(validas),
                    "n_skipped": int(loo_g["skipped"].sum()),
                    "n_sign_flips": int((validas["gap_pp"] <= 0).sum()),
                    "n_ci_crosses_zero": int(validas["crosses_zero"].sum()),
                    "gap_min_pp": float(validas["gap_pp"].min()),
                    "gap_max_pp": float(validas["gap_pp"].max()),
                },
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - leave_one_out_{version}.csv"
        f"\n  - leave_one_out_{version}.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
