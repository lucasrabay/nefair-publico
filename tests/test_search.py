"""`analysis/search`: o BM25, as consultas que saem só da referência e a medida por região.

Os testes que importam são os que protegem o que o pré-registro promete
(`docs/preregistro_busca.md`): pontuação conferida à mão, desempate estável,
falha zero do desfecho primário no índice da referência, e `medir` devolvendo
exatamente o que `gap_with_ci` devolve para a mesma razão de contagens.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nefair.analysis.regression import make_speaker_resamples
from nefair.analysis.search import (
    FORA_EMPATE_NO_TOPO,
    FORA_ORIGEM_NAO_E_PRIMEIRA,
    ConsultaComposta,
    Indice,
    Par,
    analisar_tolerante,
    avaliar_compostas,
    avaliar_pares,
    carregar_config,
    consultas_compostas,
    documentos_por_falante,
    forma_tolerante,
    impressao_digital,
    intrusos,
    medir,
    montar_consultas,
    nivel,
    pares_de_um_termo,
    posicao,
    somar_por_falante,
)
from nefair.analysis.wer_gap import gap_with_ci
from nefair.schema import WerRecord

RAIZ = Path(__file__).resolve().parent.parent
K1, B = 1.2, 0.75


def _docs() -> dict[str, list[str]]:
    return {
        "d1": "recife costureira casa casa".split(),
        "d2": "recife pedreiro".split(),
        "d3": "casa rua rua rua".split(),
        "d4": [],
    }


# ------------------------------------------------------------------- BM25
def test_bm25_confere_com_a_conta_a_mao():
    indice = Indice(_docs())
    assert indice.n_docs == 4
    assert indice.avgdl == pytest.approx(10 / 4)
    ranking = dict(indice.buscar(["casa"], k1=K1, b=B))
    idf = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5))
    esperado_d1 = idf * 2 * (K1 + 1) / (2 + K1 * (1 - B + B * 4 / 2.5))
    esperado_d3 = idf * 1 * (K1 + 1) / (1 + K1 * (1 - B + B * 4 / 2.5))
    assert ranking == pytest.approx({"d1": esperado_d1, "d3": esperado_d3})


def test_bm25_soma_os_termos_e_ignora_repeticao_e_ordem_da_consulta():
    indice = Indice(_docs())
    a = indice.buscar(["recife", "casa"], k1=K1, b=B)
    b = indice.buscar(["casa", "recife", "casa"], k1=K1, b=B)
    assert a == b
    so_recife = dict(indice.buscar(["recife"], k1=K1, b=B))
    so_casa = dict(indice.buscar(["casa"], k1=K1, b=B))
    assert dict(a)["d1"] == so_casa["d1"] + so_recife["d1"]
    assert a[0][0] == "d1"


def test_documento_sem_termo_e_documento_vazio_nao_sao_devolvidos():
    indice = Indice(_docs())
    devolvidos = [d for d, _ in indice.buscar(["recife"], k1=K1, b=B)]
    assert devolvidos == ["d2", "d1"]  # d2 é mais curto
    assert indice.buscar(["inexistente"], k1=K1, b=B) == []
    assert indice.df("inexistente") == 0


def test_empate_e_resolvido_pelo_id_do_documento():
    indice = Indice({"b": ["x", "y"], "a": ["x", "z"], "c": ["x", "w"]})
    ranking = indice.buscar(["x"], k1=K1, b=B)
    assert [d for d, _ in ranking] == ["a", "b", "c"]
    assert len({p for _, p in ranking}) == 1
    assert posicao(ranking, "b") == 2
    assert posicao(ranking, "ausente") is None


# ------------------------------------------------------- analisador tolerante
@pytest.mark.parametrize(
    ("token", "esperado"),
    [("casas", "casa"), ("avó", "avo"), ("avô", "avo"), ("país", "pai"), ("s", ""), ("mês", "me")],
)
def test_forma_tolerante(token, esperado):
    assert forma_tolerante(token) == esperado


def test_analisar_tolerante_descarta_token_vazio():
    assert analisar_tolerante(["casas", "s", "é"]) == ["casa", "e"]


# ----------------------------------------------------------------- consultas
def test_pares_de_um_termo_respeita_o_teto_de_df_e_a_ordem():
    indice = Indice(_docs())
    pares = pares_de_um_termo(indice, {"recife", "costureira", "rua", "ausente"}, df_max=1)
    assert pares == [Par("costureira", "d1", 1), Par("rua", "d3", 1)]
    pares = pares_de_um_termo(indice, {"recife", "costureira"}, df_max=2)
    assert [(p.termo, p.documento, p.df) for p in pares] == [
        ("costureira", "d1", 1),
        ("recife", "d1", 2),
        ("recife", "d2", 2),
    ]


def test_primario_nao_falha_no_indice_da_referencia():
    """df ≤ k ⇒ todo documento relevante está entre os k primeiros, por construção."""
    rng = np.random.default_rng(7)
    vocabulario = [f"t{i}" for i in range(600)]
    docs = {
        f"w{j:03d}": list(rng.choice(vocabulario, size=int(rng.integers(1, 30)))) for j in range(80)
    }
    indice = Indice(docs)
    pares = pares_de_um_termo(indice, vocabulario, df_max=10)
    assert pares
    avaliacao = avaliar_pares(indice, pares, k1=K1, b=B, cortes=(10,), tolerancia=1e-12)
    assert not any(avaliacao.falhas(10))
    assert all(
        p is not None and p <= par.df for p, par in zip(avaliacao.posicoes, pares, strict=False)
    )


def test_avaliar_pares_conta_falha_quando_o_termo_some_da_hipotese():
    ref = Indice({"w1": ["sertão", "casa"], "w2": ["casa"], "w3": ["rua"]})
    asr = Indice({"w1": ["certão", "casa"], "w2": ["casa"], "w3": ["rua", "sertão"]})
    pares = pares_de_um_termo(ref, {"sertão", "casa"}, df_max=10)
    avaliacao = avaliar_pares(asr, pares, k1=K1, b=B, cortes=(1, 10), tolerancia=1e-12)
    por_par = dict(zip([(p.termo, p.documento) for p in pares], avaliacao.falhas(10), strict=False))
    assert por_par == {("casa", "w1"): False, ("casa", "w2"): False, ("sertão", "w1"): True}
    assert intrusos(asr, ref, {"sertão", "casa"}, top_k=10, k1=K1, b=B) == [("sertão", "w3")]
    # `casa`: w2 (mais curto) fica em 1º, w1 em 2º — falha só no corte 1.
    assert dict(zip([(p.termo, p.documento) for p in pares], avaliacao.falhas(1), strict=False))[
        ("casa", "w1")
    ]


def test_empate_na_borda_e_contado():
    asr = Indice({"a": ["x", "p"], "b": ["x", "q"], "c": ["x", "r"]})
    pares = [Par("x", "c", 3)]
    avaliacao = avaliar_pares(asr, pares, k1=K1, b=B, cortes=(2,), tolerancia=1e-12)
    assert avaliacao.empates_na_borda == {2: 1}
    assert avaliacao.falhas(2) == [True]


def test_consultas_compostas_sao_deterministicas_e_elegiveis_so_com_origem_em_primeiro():
    docs = {
        "w1": "alfa beta gama delta".split(),
        "w2": "alfa beta".split(),
        "w3": "épsilon".split(),
    }
    indice = Indice(docs)
    pares = pares_de_um_termo(indice, {"alfa", "beta", "gama", "delta", "épsilon"}, df_max=10)
    args = dict(n_termos=2, max_por_documento=5, k1=K1, b=B, tolerancia=1e-12)
    consultas, trilha, candidatas_de = consultas_compostas(indice, pares, **args)
    de_novo, _, _ = consultas_compostas(indice, list(reversed(pares)), **args)
    assert consultas == de_novo
    assert set(candidatas_de) == {"w1", "w2"}  # w3 só tem um termo
    assert sum(candidatas_de.values()) == trilha.total_in
    assert trilha.total_in == trilha.kept + trilha.total_dropped
    for consulta in consultas:
        ranking = indice.buscar(consulta.termos, k1=K1, b=B)
        assert ranking[0][0] == consulta.documento
        assert len(ranking) == 1 or ranking[0][1] - ranking[1][1] > 1e-12
        assert set(consulta.termos) <= set(docs[consulta.documento])
    # Os grupos de um documento são disjuntos.
    de_w1 = [t for c in consultas if c.documento == "w1" for t in c.termos]
    assert len(de_w1) == len(set(de_w1))
    assert set(trilha.dropped) <= {FORA_ORIGEM_NAO_E_PRIMEIRA, FORA_EMPATE_NO_TOPO}


def test_consulta_composta_com_empate_no_topo_e_descartada():
    docs = {"w1": ["a", "b"], "w2": ["a", "b"]}
    indice = Indice(docs)
    pares = pares_de_um_termo(indice, {"a", "b"}, df_max=10)
    consultas, trilha, _ = consultas_compostas(
        indice, pares, n_termos=2, max_por_documento=5, k1=K1, b=B, tolerancia=1e-12
    )
    assert consultas == []
    assert trilha.dropped == {FORA_EMPATE_NO_TOPO: 1, FORA_ORIGEM_NAO_E_PRIMEIRA: 1}


def test_avaliar_compostas_devolve_a_posicao_da_origem():
    asr = Indice({"w1": ["alfa"], "w2": ["alfa", "beta"], "w3": ["gama"]})
    posicoes = avaliar_compostas(
        asr,
        [ConsultaComposta(("alfa", "beta"), "w1"), ConsultaComposta(("delta", "zeta"), "w3")],
        k1=K1,
        b=B,
    )
    assert posicoes == (2, None)


def test_documentos_por_falante_concatena_em_ordem_de_janela():
    tokens = {"f1__w02": ["b"], "f1__w01": ["a"], "f2__w01": ["c"]}
    falante = {"f1__w01": "f1", "f1__w02": "f1", "f2__w01": "f2"}
    assert documentos_por_falante(tokens, falante) == {"f1": ["a", "b"], "f2": ["c"]}


def test_montar_consultas_e_impressao_digital_nao_dependem_da_ordem_de_entrada():
    config = carregar_config(RAIZ / "configs" / "search.yaml")
    tokens = {
        "f1__w01": "recife costureira casa mercado".split(),
        "f1__w02": "casas feira avó".split(),
        "f2__w01": "recife pedreiro obra avô".split(),
        "f3__w01": "sertão seca casa".split(),
    }
    falante = {w: w.split("__")[0] for w in tokens}
    chaves = frozenset(t for tks in tokens.values() for t in tks)
    a = montar_consultas(tokens, falante, chaves, config)
    b = montar_consultas(dict(reversed(list(tokens.items()))), falante, chaves, config)
    assert impressao_digital(a.linhas()) == impressao_digital(b.linhas())
    assert a.p1 == b.p1 and a.s2 == b.s2 and a.s3 == b.s3 and a.s4 == b.s4
    # S3: o documento é o falante. S4: `casa`/`casas` e `avó`/`avô` colapsam.
    assert {p.documento for p in a.s3} == {"f1", "f2", "f3"}
    s4 = {(p.termo, p.documento) for p in a.s4}
    assert {("casa", "f1__w01"), ("casa", "f1__w02"), ("casa", "f3__w01")} <= s4
    assert {("avo", "f1__w02"), ("avo", "f2__w01")} <= s4
    # Toda consulta composta nasce de termos de P1 da mesma janela.
    p1 = {(p.termo, p.documento) for p in a.p1}
    assert all((t, c.documento) in p1 for c in a.s2 for t in c.termos)


def test_impressao_digital_muda_com_o_conteudo():
    base = [("P1", "recife", "w1"), ("P1", "casa", "w2")]
    assert impressao_digital(base) == impressao_digital(list(reversed(base)))
    assert impressao_digital(base) != impressao_digital(base[:1])


# -------------------------------------------------------------------- medida
def _reamostras(falantes: dict[str, str], n: int = 400):
    frame = pd.DataFrame(
        {"speaker_code": sorted(falantes), "region": [falantes[s] for s in sorted(falantes)]}
    )
    return make_speaker_resamples(frame, n_resamples=n, seed=20261026, stratify_by="region")


def test_medir_reproduz_gap_with_ci():
    rng = np.random.default_rng(3)
    falantes = {f"NE{i:02d}": "NE" for i in range(9)} | {f"SE{i:02d}": "SE" for i in range(21)}
    falhas = {s: int(rng.integers(0, 12)) for s in falantes}
    pares = {s: int(rng.integers(20, 60)) for s in falantes}
    reamostras = _reamostras(falantes)
    registros = [
        WerRecord(
            window_id=s,
            speaker_code=s,
            model_key="teste",
            substitutions=0,
            insertions=0,
            deletions=falhas[s],
            n_reference_words=pares[s],
            normalizer_version="v1",
        )
        for s in sorted(falantes)
    ]
    referencia = gap_with_ci(registros, falantes, reamostras, field="WER", ci_level=0.95)
    medida = medir(falhas, pares, reamostras, ci_level=0.95)
    assert medida.ne == pytest.approx(referencia.ne, abs=1e-15)
    assert medida.se == pytest.approx(referencia.se, abs=1e-15)
    assert 100 * medida.lacuna == pytest.approx(referencia.gap_pp, abs=1e-12)
    assert 100 * medida.lacuna_ic[0] == pytest.approx(referencia.ci_lo_pp, abs=1e-12)
    assert 100 * medida.lacuna_ic[1] == pytest.approx(referencia.ci_hi_pp, abs=1e-12)
    assert medida.frac_positiva == pytest.approx(referencia.frac_positive)
    assert medida.razao == pytest.approx(referencia.ne / referencia.se)
    assert medida.razao_ic[0] <= medida.razao <= medida.razao_ic[1]
    linha = medida.linha()
    assert linha["lacuna"] == pytest.approx(referencia.gap_pp)
    assert linha["nivel_lacuna"] == nivel(medida.lacuna, medida.lacuna_ic[0], 0.0)


def test_medir_recusa_falante_fora_das_reamostras_e_denominador_zero():
    falantes = {"NE01": "NE", "NE02": "NE", "SE01": "SE", "SE02": "SE"}
    reamostras = _reamostras(falantes, n=50)
    with pytest.raises(ValueError, match="fora das reamostras"):
        medir({"XX": 1}, {"XX": 2}, reamostras, ci_level=0.95)
    # NE02 sem nenhuma unidade: há reamostra só com NE02, e a taxa do NE fica 0/0.
    with pytest.raises(ValueError, match="denominador zero"):
        medir({"NE01": 1}, {"NE01": 5, "SE01": 5, "SE02": 5}, reamostras, ci_level=0.95)


@pytest.mark.parametrize(
    ("estimativa", "lo", "nulo", "esperado"),
    [
        (2.0, 0.5, 0.0, "replica"),
        (2.0, -0.5, 0.0, "consistente"),
        (-1.0, -2.0, 0.0, "nao_replica"),
        (0.0, -1.0, 0.0, "nao_replica"),
        (1.3, 1.05, 1.0, "replica"),
        (1.0, 0.9, 1.0, "nao_replica"),
        (float("nan"), 0.9, 1.0, "nao_replica"),
    ],
)
def test_nivel(estimativa, lo, nulo, esperado):
    assert nivel(estimativa, lo, nulo) == esperado


def test_somar_por_falante():
    falante = {"w1": "f1", "w2": "f1", "w3": "f2"}
    assert somar_por_falante([1, 0, 1], ["w1", "w2", "w3"], falante) == {"f1": 1.0, "f2": 1.0}
    with pytest.raises(ValueError):
        somar_por_falante([1], ["w1", "w2"], falante)


# ------------------------------------------------------------------- config
def test_config_do_repositorio_carrega_e_bate_com_o_pre_registro():
    config = carregar_config(RAIZ / "configs" / "search.yaml")
    assert (config.k1, config.b) == (1.2, 0.75)
    assert (config.df_max, config.top_k) == (10, 10)
    assert config.item_conhecido_top_k == (1, 10)
    assert (config.dois_termos_n, config.dois_termos_max_por_janela) == (2, 5)
    assert (config.ancora_min, config.ancora_max) == (0.5, 2.0)
    assert config.piso_de_falha_agregada == 0.01
    assert config.n_documentos == 1602
    assert config.chaves_sha256.startswith("09718a56")


def test_config_sem_chave_obrigatoria_falha(tmp_path):
    caminho = tmp_path / "search.yaml"
    caminho.write_text("versao: v1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chave obrigatória ausente"):
        carregar_config(caminho)
