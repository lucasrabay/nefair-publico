#!/usr/bin/env python
"""Resultado da revisão cega das inserções, e dois testes que ela sugeriu.

Uso:
    uv run scripts/18_insertion_review.py --config configs/analysis.yaml

Entrada: a amostra de `scripts/17_insertion_sample.py` e os rótulos que o autor
deu ouvindo o áudio, às cegas quanto à região (60 de 60 rotulados antes da
revelação), em `outputs/insertion_labels_v1.json`.

Quatro saídas:

1. **A tabela** categoria × região dos 60 rótulos.

2. **Fronteira de segmento.** A janela é a junção de segmentos do corpus, cada
   um transcrito à parte. Uma palavra dita pode ficar fora da referência por
   cair exatamente na fronteira entre dois segmentos, e o ASR, que ouve a janela
   inteira, a escreve: o alinhamento a conta como inserção. Se palavra perdida na
   borda de segmento for padrão, a inserção se concentra nas fronteiras — o que
   se testa no UNIVERSO das 2.167 inserções, não na amostra: fração observada
   nas fronteiras contra a fração esperada se a inserção caísse em qualquer
   posição da janela com a mesma chance.

3. **Fala do entrevistador.** O autor relatou que ~5 dos 60 pareciam fala do
   entrevistador. As janelas só têm segmentos do informante (`R`), mas o áudio
   de um segmento pode conter fala sobreposta. O corpus marca os segmentos do
   entrevistador (`P/1`, `P/2`, `P/3`) com tempo na mesma gravação. Verificado:
   a segmentação do corpus NUNCA sobrepõe entrevistador e informante (0 de
   273.066 segmentos `R`), então fala do entrevistador no áudio de uma janela só
   pode ter vazado pela BORDA de um segmento do informante. O teste é de
   encosto: um turno do entrevistador termina pouco antes ou começa pouco depois
   do segmento vizinho da inserção — por item da amostra e, de novo, no universo
   contra o esperado. Se a palavra inserida aparece no texto desse turno, é
   indício forte de que o Whisper transcreveu o entrevistador.

4. **A lacuna de WER sem as inserções.** A revisão mostrou que cerca de metade
   das inserções, nas duas regiões, é palavra dita que a referência não tem —
   erro da referência cobrado do Whisper. Em vez de corrigir a lacuna pela
   proporção estimada em 60 itens (frágil), o teste é o PIOR CASO: zera todas as
   inserções, como se todas fossem culpa da referência, e recalcula a lacuna com
   o mesmo bootstrap de `08_wer_regional.py` (mesma semente, mesmos falantes). Se
   a lacuna `(S+D)/N` não cruza zero, o resultado principal sobrevive qualquer que
   seja a divisão das inserções. Sai junto o caso intermediário (só as inserções
   na fronteira de segmento removidas) e a linha original, que tem de reproduzir
   os +1,52 pp do script 08 — se não reproduzir, algo divergiu.

Ressalva: com 30 por região, só diferença grande entre NE e SE é informativa.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import make_speaker_resamples  # noqa: E402
from nefair.analysis.wer_gap import gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize  # noqa: E402
from nefair.metrics.wer import (  # noqa: E402
    EmptyReferenceError,
    HypothesisRow,
    compute_wer_records,
    extract_edit_pairs,
)

CATEGORIAS = (
    "alucinacao",
    "desalinhamento",
    "omitida_na_referencia",
    "forma_escrita",
    "indecidivel",
)
# Distância máxima, em segundos, entre a borda de um segmento do informante e um
# turno do entrevistador para contar como "encostado". Fixado antes de olhar o
# resultado por item; a varredura em 0,3 / 0,5 / 1,0 s sai junto, para que a
# conclusão não dependa da escolha.
ENCOSTO_S = 0.5
ENCOSTO_VARREDURA = (0.3, 0.5, 1.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--sample", type=Path, default=Path("outputs/insertion_sample_v1.json"))
    parser.add_argument("--labels", type=Path, default=Path("outputs/insertion_labels_v1.json"))
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=Path("outputs/asr/transcricoes_informante_largev3.jsonl"),
    )
    parser.add_argument("--metadata", type=Path, default=Path("outputs/asr/metadados.parquet"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    return parser.parse_args(argv)


def distancia(a0: float, a1: float, b0: float, b1: float) -> float:
    """Distância entre dois intervalos de tempo; 0 se se tocam ou sobrepõem."""
    return max(0.0, max(a0, b0) - min(a1, b1))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    version = config.wer.normalizer_version

    amostra = {i["id"]: i for i in json.loads(args.sample.read_text("utf-8"))["itens"]}
    rotulos = {r["id"]: r for r in json.loads(args.labels.read_text("utf-8"))["rotulos"]}
    if set(amostra) != set(rotulos):
        raise AssertionError("ids da amostra e dos rótulos não coincidem")

    # 1. Tabela.
    tabela = Counter((amostra[i]["region"], r["category"]) for i, r in rotulos.items())
    n_regiao = Counter(it["region"] for it in amostra.values())

    # Metadados por segmento, e segmentos do entrevistador por gravação.
    meta = pd.read_parquet(
        args.metadata,
        columns=["file_path", "audio_name", "speaker_type", "start_time", "end_time"]
        + ["normalized_text"],
    ).drop_duplicates("file_path")
    seg = meta.set_index("file_path")
    entrevistador: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for r in meta[meta["speaker_type"] != "R"].itertuples(index=False):
        entrevistador[r.audio_name].append(
            (float(r.start_time), float(r.end_time), normalize(r.normalized_text, version))
        )

    cache_encosto: dict[str, tuple[float, list[str]]] = {}

    def encosto(fp: str) -> tuple[float, list[str]]:
        """Menor distância (s) de um turno do entrevistador ao segmento `fp`, e os
        textos dos turnos a até `ENCOSTO_S` dele."""
        if fp not in cache_encosto:
            a0, a1 = float(seg.at[fp, "start_time"]), float(seg.at[fp, "end_time"])
            achados = [
                (distancia(a0, a1, p0, p1), txt)
                for p0, p1, txt in entrevistador.get(seg.at[fp, "audio_name"], [])
            ]
            cache_encosto[fp] = (
                min((d for d, _ in achados), default=float("inf")),
                [t for d, t in achados if d <= ENCOSTO_S],
            )
        return cache_encosto[fp]

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(["NE", "SE"])].sort_values("window_id")
    hipotese_de: dict[str, str] = {}
    for linha in args.transcriptions.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            obj = json.loads(linha)
            hipotese_de[obj["window_id"]] = obj["text"]

    # 2 e 3, no universo: cada posição de inserção (antes da palavra r) com seus
    # dois segmentos vizinhos. "Fronteira" = os vizinhos são segmentos diferentes.
    obs: dict[str, Counter[str]] = defaultdict(Counter)
    esp: dict[str, Counter[str]] = defaultdict(Counter)
    vizinhos_por_janela: dict[str, list[list[str]]] = {}
    ins_na_fronteira: dict[str, int] = {}
    ins_total: dict[str, int] = {}
    for jan in janelas.itertuples(index=False):
        if jan.window_id not in hipotese_de:
            continue
        try:
            pares = extract_edit_pairs(
                jan.reference_text, hipotese_de[jan.window_id], version=version
            )
        except EmptyReferenceError:
            continue
        paths = list(jan.segment_file_paths)
        contagens = [len(normalize(seg.at[p, "normalized_text"], version).split()) for p in paths]
        n = sum(contagens)
        de_palavra = [s for s, c in enumerate(contagens) for _ in range(c)]
        # Para cada posição 0..n, os segmentos dos vizinhos (1 ou 2).
        viz = [
            sorted({paths[de_palavra[i]] for i in (r - 1, r) if 0 <= i < n}) for r in range(n + 1)
        ]
        vizinhos_por_janela[jan.window_id] = viz
        fronteira = [len({p for p in v}) > 1 for v in viz]
        dist = [min(encosto(p)[0] for p in v) for v in viz]
        ins = [p.ref_index for p in pares if p.kind == "insert"]
        ins_total[jan.window_id] = len(ins)
        ins_na_fronteira[jan.window_id] = sum(fronteira[r] for r in ins)
        reg = jan.region
        for r in ins:
            obs[reg]["insercoes"] += 1
            obs[reg]["fronteira"] += fronteira[r]
            for lim in ENCOSTO_VARREDURA:
                obs[reg][f"entrevistador_{lim}"] += dist[r] <= lim
        # Esperado: mesmas inserções desta janela, espalhadas uniformemente nas n+1 posições.
        k = len(ins)
        if k:
            esp[reg]["fronteira"] += k * sum(fronteira) / (n + 1)
            for lim in ENCOSTO_VARREDURA:
                esp[reg][f"entrevistador_{lim}"] += k * sum(d <= lim for d in dist) / (n + 1)

    universo = {}
    for reg in ("NE", "SE"):
        tot = obs[reg]["insercoes"]
        universo[reg] = {
            "insercoes": tot,
            "fronteira_observada": round(obs[reg]["fronteira"] / tot, 4),
            "fronteira_esperada": round(esp[reg]["fronteira"] / tot, 4),
            "entrevistador_encostado": {
                str(lim): {
                    "observada": round(obs[reg][f"entrevistador_{lim}"] / tot, 4),
                    "esperada": round(esp[reg][f"entrevistador_{lim}"] / tot, 4),
                }
                for lim in ENCOSTO_VARREDURA
            },
        }

    # 4. Lacuna de WER sem as inserções — mesmo caminho e mesmo bootstrap do 08.
    registros, _trilha = compute_wer_records(
        [
            HypothesisRow(
                window_id=w,
                speaker_code=f,
                model_key="large_v3",
                hypothesis=hipotese_de[w],
            )
            for w, f in zip(janelas["window_id"], janelas["speaker_code"], strict=True)
            if w in hipotese_de
        ],
        dict(zip(janelas["window_id"], janelas["reference_text"], strict=True)),
        version=version,
    )
    for rec in registros:
        if rec.insertions != ins_total[rec.window_id]:
            raise AssertionError(
                f"{rec.window_id}: {rec.insertions} inserções no WER, "
                f"{ins_total[rec.window_id]} aqui"
            )
    regiao_de_falante = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))
    boot = config.wer_bootstrap
    reamostras = make_speaker_resamples(
        pd.DataFrame(
            {
                "speaker_code": [r.speaker_code for r in registros],
                "region": [regiao_de_falante[r.speaker_code] for r in registros],
            }
        ),
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    variantes = {
        "original": registros,
        "sem_insercoes_na_fronteira": [
            dataclasses.replace(r, insertions=r.insertions - ins_na_fronteira[r.window_id])
            for r in registros
        ],
        "sem_nenhuma_insercao": [dataclasses.replace(r, insertions=0) for r in registros],
    }
    lacunas = {}
    for nome, regs in variantes.items():
        est = gap_with_ci(regs, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level)
        lacunas[nome] = {k: v for k, v in est.as_row().items() if k != "field"}

    # Por item da amostra.
    janela_de = {j.window_id: j for j in janelas.itertuples(index=False)}
    por_item = []
    for iid, it in sorted(amostra.items(), key=lambda kv: kv[1]["ordem"]):
        jan = janela_de[it["window_id"]]
        hyp_idx = int(iid.rsplit(":h", 1)[1])
        r = _ref_index_da_insercao(jan.reference_text, hipotese_de[jan.window_id], hyp_idx, version)
        viz = vizinhos_por_janela[jan.window_id][r]
        menor, textos = float("inf"), []
        for p in viz:
            d, t = encosto(p)
            menor = min(menor, d)
            textos.extend(t)
        palavra = it["palavra"]
        por_item.append(
            {
                "ordem": it["ordem"],
                "id": iid,
                "region": it["region"],
                "categoria": rotulos[iid]["category"],
                "palavra": palavra,
                "fronteira_de_segmento": len(viz) > 1,
                "distancia_entrevistador_s": round(menor, 2) if menor != float("inf") else None,
                "entrevistador_encostado": menor <= ENCOSTO_S,
                "palavra_na_fala_do_entrevistador": any(palavra in t.split() for t in textos),
                "fala_do_entrevistador": " | ".join(textos),
            }
        )

    saida = {
        "tabela": {c: {reg: tabela[(reg, c)] for reg in ("NE", "SE")} for c in CATEGORIAS},
        "n_por_regiao": dict(sorted(n_regiao.items())),
        "rotulados_as_cegas": sum(bool(r["blind"]) for r in rotulos.values()),
        "universo": universo,
        "encosto_s": ENCOSTO_S,
        "lacuna_wer": lacunas,
        "por_item": por_item,
    }
    destino = args.outputs / "insertion_review_v1.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"{'categoria':24}{'NE':>5}{'SE':>5}")
    for c in CATEGORIAS:
        print(f"{c:24}{tabela[('NE', c)]:>5}{tabela[('SE', c)]:>5}")
    print(f"rotulados às cegas: {saida['rotulados_as_cegas']}/60\n")
    for reg, u in universo.items():
        print(
            f"{reg}: {u['insercoes']} inserções | fronteira obs {u['fronteira_observada']:.1%}"
            f" esp {u['fronteira_esperada']:.1%}"
        )
        for lim, v in u["entrevistador_encostado"].items():
            print(
                f"    entrevistador a <= {lim}s: obs {v['observada']:.1%} esp {v['esperada']:.1%}"
            )
    print("\nlacuna de WER NE−SE:")
    for nome, g in lacunas.items():
        print(
            f"  {nome:<28}{g['gap_pp']:+.2f} pp  [{g['ci_lo_pp']:+.2f}, {g['ci_hi_pp']:+.2f}]"
            f"  {'cruza' if g['crosses_zero'] else 'NÃO cruza'}"
            f"  | reamostras > 0: {g['frac_positive']:.4f}"
        )
    print("\namostra:")
    for p in por_item:
        if p["fronteira_de_segmento"] or p["entrevistador_encostado"]:
            print(
                f"#{p['ordem']:>2} {p['region']} {p['categoria']:<22} [{p['palavra']}]"
                f" fronteira={p['fronteira_de_segmento']!s:<5}"
                f" entrevistador={p['distancia_entrevistador_s']}s"
                f" palavra_na_fala_dele={p['palavra_na_fala_do_entrevistador']}"
                + (f"  << {p['fala_do_entrevistador'][:70]}" if p["fala_do_entrevistador"] else "")
            )
    print(f"\n-> {destino}")
    return 0


def _ref_index_da_insercao(ref: str, hyp: str, hyp_idx: int, version: str) -> int:
    """Posição na referência (antes da palavra r) da palavra inserida de índice `hyp_idx`."""
    import jiwer

    from nefair.metrics.normalize import normalize_pair

    ref_n, hyp_n = normalize_pair(ref, hyp, version)
    split = jiwer.Compose([jiwer.ReduceToListOfListOfWords(word_delimiter=" ")])
    out = jiwer.process_words(ref_n, hyp_n, reference_transform=split, hypothesis_transform=split)
    for ch in out.alignments[0]:
        if ch.type == "insert" and ch.hyp_start_idx <= hyp_idx < ch.hyp_end_idx:
            return ch.ref_start_idx
    raise AssertionError(f"inserção h{hyp_idx} não encontrada")


if __name__ == "__main__":
    raise SystemExit(main())
