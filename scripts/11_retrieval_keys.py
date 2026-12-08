#!/usr/bin/env python
"""Recuperabilidade do arquivo: o erro do ASR nas palavras que servem de busca.

Uso:
    uv run scripts/11_retrieval_keys.py --config configs/analysis.yaml
    uv run scripts/11_retrieval_keys.py --config configs/analysis.yaml --quantil-principal 0.15

**O enquadramento.** O CORAA-MUPE vem do Museu da Pessoa, um arquivo de
HISTÓRIA ORAL. O uso real de uma transcrição desse acervo não é ler a transcrição
— é ACHAR a história: alguém busca por um bairro, pelo nome de um parente, por uma
profissão, por uma década. Se o ASR estropia mais as palavras dessa natureza na
fala nordestina, as histórias DESSAS pessoas ficam menos encontráveis. O dano é
concreto, a tarefa é a que o acervo já tem, e nada precisa ser inventado: não há
item de compreensão aqui, não há chamada de modelo, não há instrumento novo.

**A medida.** Das palavras da referência que servem de chave de busca, que fração
o ASR substituiu ou deletou? Comparada entre NE e SE, com IC. A quantidade é a
mesma máquina do WER (contagem de edições sobre contagem de palavras de
referência) restrita a um subconjunto do vocabulário — por isso ela cabe, sem
violência, na assinatura de `analysis/wer_gap.gap_with_ci`, que é reusada aqui
em vez de reimplementada.

**Inserção está fora do numerador, por definição do estimando.** Uma inserção não
tem palavra de referência correspondente: ela não pode estropiar uma chave que
existia. Ela faz outro estrago — introduz um termo que nunca foi dito, e com ele
um falso positivo na busca — e por isso aparece aqui como tabela DESCRITIVA
separada, nunca somada à taxa. Os `WerRecord` construídos neste script levam
`insertions=0` deliberadamente; o campo `WER` deles é, portanto, `(S+D)/N`
restrito às chaves, e nenhum outro campo de `RATE_FIELDS` é pedido.

**A decisão metodológica central é o limiar, e ela é DERIVADA DO DADO.**
Palavra rara é chave; palavra funcional não é. Ninguém busca por "de", "que",
"então" — e essas são exatamente as palavras no topo da distribuição de
frequência. Então o critério
primário é a frequência da palavra nas 1.602 transcrições de REFERÊNCIA, e o
limiar sai da própria distribuição: o maior corte inteiro `f*` tal que os tipos
com frequência ≤ `f*` não passem de um quantil da massa de tokens do corpus.

O quantil principal é **0,25** — o quartil inferior da massa, isto é, o quarto
mais raro do texto corrido. Ele dá `f* = 52` em 179.601 tokens. Vale registrar o
que esse corte seleciona e o que ele deixa de fora, porque é aí que a escolha
fica honesta:

- entram, mesmo nos cortes estritos, os nomes de lugar raros;
- entram as profissões específicas;
- entram parentescos menos frequentes e palavras de data no corte do quartil;
- **ficam de fora** os parentescos frequentes, como "mãe" e "pai", que também são
  chave de busca de verdade num acervo de história oral. A medida é, nessa parte,
  CONSERVADORA: ela não enxerga o dano às buscas por eles.

Nenhum limiar é o certo, e a fronteira é visivelmente arbitrária na borda: duas
formas da mesma palavra, ou dois numerais vizinhos, podem cair um de cada lado do
corte. É por isso que o script roda a grade inteira de quantis
(0,05 / 0,10 / 0,15 / 0,20 / 0,25 → `f*` = 1 / 5 / 12 / 26 / 52) e reporta as
cinco linhas lado a lado. Um resultado que só existisse num limiar não seria
resultado. O quantil principal é, de propósito, o MAIS FROUXO da grade: é o que
produz a lacuna MENOR, então escolhê-lo é a escolha conservadora.

**A guarda de classe fechada é secundária e declarada.** O critério primário é só
frequência. Mas no corte frouxo passam pronomes, preposições e determinantes
raros (como `naquilo`, `perante`, `conosco`) e nomes de letra soletrados
(`pê`, `bê`) — ninguém busca por nenhum deles. A guarda
(`PALAVRAS_FUNCIONAIS` + `MIN_CARACTERES`) só REMOVE candidatos, nunca
acrescenta, é independente de região por construção, e o script roda tudo DUAS
vezes, com ela ligada e desligada, exatamente para mostrar que ela não carrega o
resultado.

**Limitações, declaradas em vez de escondidas.** Frequência é PROXY de "chave de
busca", não a coisa. O projeto não tem NER nem embedding — não há `torch` nem
`transformers` instalados — então não há como separar nome próprio de substantivo
comum, e nada aqui tenta fingir que há. A consequência é a de sempre num proxy, e
em duas direções:

- entram no conjunto de chaves palavras raras que não são chave de busca. O caso
  visível é o nome de letra com três caracteres ou mais, que a guarda de tamanho
  não pega (`agá`, `ene`, `erre`) segue contado como chave;
- ficam fora chaves que são frequentes ("mãe", "pai"), como já dito.

As duas falhas valem igualmente para as duas regiões, porque o conjunto de
chaves é derivado do vocabulário AGREGADO do arquivo — nunca por região, o que
faria a própria definição de chave variar entre os grupos comparados e tornaria a
comparação incoerente (é a mesma armadilha que a tabela de conversão do
`09_error_pairs.py` evita declarando o mesmo cuidado).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.analysis.regression import SpeakerResamples, make_speaker_resamples  # noqa: E402

# A definicao de CHAVE DE BUSCA vive em `analysis/retrieval_keys.py` porque
# `scripts/16_education_control.py` precisa reconstruir as mesmas contagens
# restritas a chave. Duplicar a lista de 249 formas de classe fechada em dois
# arquivos faria dois numeros do mesmo capitulo medirem conjuntos diferentes
# com o mesmo nome.
from nefair.analysis.retrieval_keys import (  # noqa: E402
    MIN_CARACTERES,
    PALAVRAS_FUNCIONAIS,
    QUANTIL_PRINCIPAL,
    QUANTIS_DE_MASSA,
    conjunto_de_chaves,
    limiar_por_massa,
)
from nefair.analysis.wer_gap import gap_with_ci  # noqa: E402
from nefair.config import load_analysis_config  # noqa: E402
from nefair.metrics.normalize import normalize  # noqa: E402
from nefair.metrics.wer import count_edits  # noqa: E402
from nefair.schema import ExclusionLedger, WerRecord  # noqa: E402
from nefair.sistemas import ler_transcricoes, resolver  # noqa: E402

DROP_SEM_TRANSCRICAO = "janela sem transcrição do ASR"
DROP_REFERENCIA_VAZIA = "referência vazia após normalização"
DROP_SEM_CHAVE = "nenhuma chave de busca na referência"

REGIOES = ("NE", "SE")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Taxa de erro do ASR restrita às palavras que servem de chave de "
            "busca, por região, com IC de bootstrap de falantes."
        )
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--windows", type=Path, default=Path("outputs/windows.parquet"))
    parser.add_argument(
        "--system",
        default=None,
        help="Sistema registrado em `nefair.sistemas` (default: large_v3).",
    )
    parser.add_argument(
        "--error-pairs",
        type=Path,
        default=None,
        help="Saída de scripts/09_error_pairs.py, fonte dos pares com `ref_index`. "
        "Default: `error_pairs_<versão>.parquet` na pasta de saída do sistema.",
    )
    parser.add_argument(
        "--wer-regional",
        type=Path,
        default=None,
        help="Saída de scripts/08 do MESMO sistema, para a lacuna de WER de referência. "
        "Default: `wer_regional_<versão>.json` na pasta de saída do sistema.",
    )
    parser.add_argument(
        "--transcriptions",
        type=Path,
        default=None,
        help="Usado para a trilha de exclusão e para conferir os pares janela a janela.",
    )
    parser.add_argument("--outputs", type=Path, default=None)
    parser.add_argument("--normalizer", default=None)
    parser.add_argument("--model-key", default=None)
    parser.add_argument(
        "--quantil-principal",
        type=float,
        default=QUANTIL_PRINCIPAL,
        help=f"Quantil de massa do limiar principal (default: {QUANTIL_PRINCIPAL}).",
    )
    return parser.parse_args(argv)


class Reamostrador:
    """Somas por região de um vetor indexado por falante, em cada reamostra.

    Existe porque três das quantidades deste script não são razões de contagens de
    palavras e, portanto, não cabem na assinatura de `gap_with_ci`: a proporção de
    JANELAS que perdem ao menos uma chave e a diferença-em-diferenças
    chave/não-chave. Para elas o bootstrap é escrito aqui — mas com o MESMO objeto
    `SpeakerResamples`, logo a mesma semente, o mesmo número de reamostras e os
    mesmos sorteios usados pelo IC da lacuna de WER do capítulo de resultados. Os
    ICs são comparáveis entre si porque são literalmente os mesmos sorteios.

    A unidade de reamostragem é o FALANTE (ver o cabeçalho de
    `analysis/wer_gap.py`): um falante traz até 10 janelas que compartilham voz,
    sotaque e microfone, e reamostrar janelas trataria observações correlacionadas
    como independentes.
    """

    def __init__(self, reamostras: SpeakerResamples, ci_level: float) -> None:
        if reamostras.stratify_by != "region":
            raise ValueError(
                "Reamostrador exige reamostras estratificadas por 'region'; "
                f"recebido stratify_by={reamostras.stratify_by!r}."
            )
        if set(reamostras.strata) != set(REGIOES):
            raise ValueError(
                f"Estratos esperados {set(REGIOES)}; recebidos {set(reamostras.strata)}."
            )
        self.reamostras = reamostras
        self.ci_level = ci_level
        self.posicao = {code: j for j, code in enumerate(reamostras.speaker_codes)}
        # Estrato do falante SORTEADO em cada célula, deduzido do índice e não da
        # ordem dos blocos em `draws` — igual ao que `gap_with_ci` faz, e pelo
        # mesmo motivo: a ordem dos blocos é detalhe interno do gerador.
        estrato_sorteado = np.array(reamostras.stratum_of)[reamostras.draws]
        self.mascaras = {regiao: (estrato_sorteado == regiao) for regiao in REGIOES}

    def vetor(self) -> np.ndarray:
        """Vetor de zeros na ordem canônica de falantes, pronto para acumular."""
        return np.zeros(len(self.reamostras.speaker_codes), dtype=np.float64)

    def somas(self, vetor: np.ndarray) -> dict[str, np.ndarray]:
        """Soma de `vetor` por região, uma linha por reamostra."""
        return {
            regiao: (vetor[self.reamostras.draws] * self.mascaras[regiao]).sum(axis=1)
            for regiao in REGIOES
        }

    def observado(self, vetor: np.ndarray) -> dict[str, float]:
        """Soma de `vetor` por região na amostra original (sem reamostrar)."""
        return {
            regiao: float(
                sum(
                    vetor[j]
                    for j, estrato in enumerate(self.reamostras.stratum_of)
                    if estrato == regiao
                )
            )
            for regiao in REGIOES
        }

    def ic(self, lacunas: np.ndarray) -> dict[str, float | bool]:
        """IC percentílico e fração de reamostras positivas de uma lacuna em pp."""
        cauda = (1.0 - self.ci_level) / 2.0
        lo = float(np.quantile(lacunas, cauda, method="linear"))
        hi = float(np.quantile(lacunas, 1.0 - cauda, method="linear"))
        return {
            "ci_lo_pp": lo,
            "ci_hi_pp": hi,
            "crosses_zero": bool(lo <= 0.0 <= hi),
            "frac_positive": float((lacunas > 0).mean()),
        }

    def lacuna_de_razao(
        self, numerador: np.ndarray, denominador: np.ndarray
    ) -> dict[str, float | bool]:
        """Lacuna NE−SE, em pp, de uma razão `soma(num)/soma(den)` por região."""
        num = self.somas(numerador)
        den = self.somas(denominador)
        taxas = {regiao: num[regiao] / den[regiao] for regiao in REGIOES}
        lacunas = 100.0 * (taxas["NE"] - taxas["SE"])
        num_obs, den_obs = self.observado(numerador), self.observado(denominador)
        observado = {regiao: num_obs[regiao] / den_obs[regiao] for regiao in REGIOES}
        return {
            "ne_pct": 100 * observado["NE"],
            "se_pct": 100 * observado["SE"],
            "gap_pp": 100 * (observado["NE"] - observado["SE"]),
            **self.ic(lacunas),
            "n_resamples": self.reamostras.n_resamples,
        }

    def diferenca_em_diferencas(
        self,
        chave_erros: np.ndarray,
        chave_n: np.ndarray,
        nchave_erros: np.ndarray,
        nchave_n: np.ndarray,
    ) -> dict[str, float | bool]:
        """(chave − não-chave)_NE − (chave − não-chave)_SE, em pp, com IC.

        É esta a quantidade que responde "o WER subestima o dano à busca?". A
        comparação de taxas brutas entre chave e não-chave não serve sozinha: as
        não-chaves são dominadas por palavra funcional, que o modelo deleta muito,
        então a taxa das não-chaves é alta nas DUAS regiões por um motivo que não
        depende da disparidade. O que importa é se o excesso do NE sobre o
        SE é MAIOR nas chaves do que nas não-chaves — e isso é a lacuna das
        lacunas, estimada nas mesmas reamostras.
        """
        ce, cn = self.somas(chave_erros), self.somas(chave_n)
        ne_, nn = self.somas(nchave_erros), self.somas(nchave_n)
        excesso = {
            regiao: (ce[regiao] / cn[regiao]) - (ne_[regiao] / nn[regiao]) for regiao in REGIOES
        }
        lacunas = 100.0 * (excesso["NE"] - excesso["SE"])
        obs = {
            nome: self.observado(vetor)
            for nome, vetor in (
                ("ce", chave_erros),
                ("cn", chave_n),
                ("ne", nchave_erros),
                ("nn", nchave_n),
            )
        }
        excesso_obs = {
            regiao: obs["ce"][regiao] / obs["cn"][regiao] - obs["ne"][regiao] / obs["nn"][regiao]
            for regiao in REGIOES
        }
        return {
            "excess_ne_pp": 100 * excesso_obs["NE"],
            "excess_se_pp": 100 * excesso_obs["SE"],
            "did_pp": 100 * (excesso_obs["NE"] - excesso_obs["SE"]),
            **self.ic(lacunas),
        }


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - relatório linear
    args = parse_args(argv)
    sistema = resolver(
        args.system,
        transcricoes=args.transcriptions,
        saidas=args.outputs,
        model_key=args.model_key,
    )
    args.transcriptions, args.outputs, args.model_key = (
        sistema.transcricoes,
        sistema.saidas,
        sistema.model_key,
    )
    config = load_analysis_config(args.config)
    version = args.normalizer or config.wer.normalizer_version
    boot = config.wer_bootstrap
    if args.error_pairs is None:
        args.error_pairs = args.outputs / f"error_pairs_{version}.parquet"
    if args.wer_regional is None:
        args.wer_regional = args.outputs / f"wer_regional_{version}.json"
    # A lacuna de WER de referência vem do `08` do MESMO sistema e da mesma versão
    # do normalizador; um número fixo no código ficaria errado em qualquer outro
    # sistema.
    wer_regional = json.loads(args.wer_regional.read_text(encoding="utf-8"))
    if wer_regional["model_key"] != args.model_key or wer_regional["normalizer_version"] != version:
        raise ValueError(
            f"{args.wer_regional} é de model_key={wer_regional['model_key']!r}, "
            f"normalizador {wer_regional['normalizer_version']!r}; esta rodada é "
            f"{args.model_key!r}, {version!r}."
        )
    lacuna_wer = wer_regional["gaps"]["WER"]

    def _pp(valor: float) -> str:
        return f"{valor:+.2f}".replace(".", ",")

    janelas = pd.read_parquet(args.windows)
    janelas = janelas[janelas["region"].isin(REGIOES)].sort_values("window_id")
    referencias = dict(zip(janelas["window_id"], janelas["reference_text"], strict=True))
    falante_de = dict(zip(janelas["window_id"], janelas["speaker_code"], strict=True))
    regiao_de_falante = dict(zip(janelas["speaker_code"], janelas["region"], strict=False))
    transcricoes = ler_transcricoes(args.transcriptions)

    # --------------------------------------------- vocabulário do ARQUIVO
    # A distribuição de frequência é do acervo, não da rodada de ASR: ela é
    # calculada ANTES de qualquer exclusão ligada à transcrição. Uma janela que o
    # ASR não transcreveu continua fazendo parte do vocabulário do arquivo, e
    # tirá-la daqui faria a definição de "palavra rara" depender de qual janela o
    # modelo conseguiu processar.
    tokens_de_janela = {
        window_id: normalize(texto, version).split()
        for window_id, texto in sorted(referencias.items())
    }
    frequencias: Counter[str] = Counter()
    for tokens in tokens_de_janela.values():
        frequencias.update(tokens)
    total_tokens = sum(frequencias.values())
    print(
        f"- normalizador: {version} | modelo: {args.model_key}\n"
        f"- janelas elegíveis: {len(janelas)} | com transcrição: "
        f"{sum(1 for w in tokens_de_janela if w in transcricoes)}\n"
        f"- vocabulário do arquivo: {len(frequencias)} tipos, {total_tokens} tokens de referência\n"
        f"- 10 mais frequentes: " + ", ".join(f"{p} ({n})" for p, n in frequencias.most_common(10))
    )

    # ------------------------------------------- pares de erro, por posição
    pares = pd.read_parquet(args.error_pairs)
    substituicoes_e_delecoes = pares[pares["kind"].isin(("substitute", "delete"))]
    erro_na_posicao: dict[tuple[str, int], str] = {}
    for window_id, indice, kind, palavra in zip(
        substituicoes_e_delecoes["window_id"],
        substituicoes_e_delecoes["ref_index"],
        substituicoes_e_delecoes["kind"],
        substituicoes_e_delecoes["reference"],
        strict=True,
    ):
        tokens = tokens_de_janela.get(window_id)
        if tokens is None:
            raise AssertionError(f"Par de erro em janela fora do recorte: {window_id!r}.")
        # A invariante que sustenta TODO este script: `ref_index` tem de indexar a
        # referência normalizada com a MESMA normalização usada aqui. Se ela não
        # valer, a classificação chave/não-chave é atribuída à palavra errada e
        # cada taxa abaixo mede outra coisa, sem falhar em lugar nenhum. Então é
        # verificada em todo par, não num teste.
        if indice >= len(tokens) or tokens[indice] != palavra:
            raise AssertionError(
                f"`ref_index` desalinhado em {window_id} posição {indice}: "
                f"o par diz {palavra!r}, a referência normalizada tem "
                f"{tokens[indice] if indice < len(tokens) else None!r}. "
                f"Os pares foram gerados com outro normalizador?"
            )
        chave_posicao = (window_id, int(indice))
        if chave_posicao in erro_na_posicao:
            raise AssertionError(
                f"Duas edições na mesma posição de referência em {window_id}:{indice}; "
                "substituição e deleção são mutuamente exclusivas por posição."
            )
        erro_na_posicao[chave_posicao] = kind

    # Os pares são deste sistema? A pergunta não fica no ar: para TODA janela
    # transcrita, as contagens S/D/I recalculadas com `metrics/wer.count_edits` a
    # partir da transcrição têm de bater com as do inventário de pares. Conferir só
    # as janelas sem par deixaria passar, quase sempre, pares de um sistema com
    # transcrições de outro.
    sem_pares = sorted(set(tokens_de_janela) - set(pares["window_id"]))
    contagem_pares = pares.groupby(["window_id", "kind"]).size().to_dict()
    for window_id in sorted(tokens_de_janela):
        hipotese = transcricoes.get(window_id)
        if hipotese is None:
            continue
        contagens = count_edits(referencias[window_id], hipotese, version=version)
        esperado = (
            contagem_pares.get((window_id, "substitute"), 0),
            contagem_pares.get((window_id, "delete"), 0),
            contagem_pares.get((window_id, "insert"), 0),
        )
        if (contagens.substitutions, contagens.deletions, contagens.insertions) != esperado:
            raise AssertionError(
                f"{window_id}: `count_edits` acha {contagens}, o inventário de pares tem "
                f"S/D/I={esperado}. Os pares são de outro sistema ou estão incompletos."
            )
    print(
        f"- pares de erro: {len(pares)} linhas | S+D posicionadas: {len(erro_na_posicao)}\n"
        f"- janelas com transcrição perfeita (zero edições, conferido): {len(sem_pares)}"
    )

    # Totais esperados da partição chave/não-chave, por um caminho INDEPENDENTE do
    # laço que a constrói. Eles são conferidos a cada limiar: a partição não pode
    # perder nem inventar edição, qualquer que seja o corte. Sem isso, uma palavra
    # classificada fora dos dois grupos — por um `continue` mal colocado, por
    # exemplo — sairia como taxa mais baixa nos dois grupos, sem nenhum sintoma.
    processadas = sorted(
        w for w, tokens in tokens_de_janela.items() if w in transcricoes and tokens
    )
    esperado_palavras = sum(len(tokens_de_janela[w]) for w in processadas)
    esperado_edicoes = sum(1 for (w, _) in erro_na_posicao if w in set(processadas))

    # ------------------------------------------------------------- reamostras
    frame_falantes = pd.DataFrame(
        {
            "speaker_code": sorted(regiao_de_falante),
            "region": [regiao_de_falante[s] for s in sorted(regiao_de_falante)],
        }
    )
    reamostras = make_speaker_resamples(
        frame_falantes,
        n_resamples=boot.n_resamples,
        seed=boot.seed,
        stratify_by=boot.stratify_by,
    )
    reamostrador = Reamostrador(reamostras, boot.ci_level)
    print(
        f"- bootstrap: {reamostras.n_resamples} reamostras | semente {reamostras.seed} "
        f"| estratificado por {reamostras.stratify_by} "
        f"| {boot.ci_type}, {100 * boot.ci_level:.0f}%"
        f"\n- falantes por estrato: {reamostras.observed_stratum_sizes}"
    )

    # ------------------------------------------------------- limiares da grade
    quantis = tuple(sorted(set(QUANTIS_DE_MASSA) | {args.quantil_principal}))
    limiares = {q: limiar_por_massa(frequencias, q) for q in quantis}
    print("\n=== Limiares derivados da distribuição de frequência do arquivo ===")
    print(f"{'quantil':>9}{'f* ≤':>7}{'tipos':>9}{'tokens':>10}{'massa':>9}")
    for q in quantis:
        corte = limiares[q]
        tipos = sum(1 for n in frequencias.values() if n <= corte)
        tokens = sum(n for n in frequencias.values() if n <= corte)
        marca = "  <- principal" if q == args.quantil_principal else ""
        print(
            f"{q:>9.2f}{corte:>7}{tipos:>9}{tokens:>10}{100 * tokens / total_tokens:>8.2f}%{marca}"
        )

    # ------------------------------------------------------------- estimativas
    linhas: list[dict[str, object]] = []
    trilhas: dict[str, list[str]] = {}
    detalhe_principal: dict[str, object] = {}

    for q in quantis:
        corte = limiares[q]
        for com_guarda in (True, False):
            chaves, trilha_palavras = conjunto_de_chaves(frequencias, corte, com_guarda=com_guarda)
            trilha_janelas = ExclusionLedger(unit="janela")

            registros_chave: list[WerRecord] = []
            registros_nchave: list[WerRecord] = []
            chave_erros = reamostrador.vetor()
            chave_n = reamostrador.vetor()
            nchave_erros = reamostrador.vetor()
            nchave_n = reamostrador.vetor()
            janelas_elegiveis = reamostrador.vetor()
            janelas_com_perda = reamostrador.vetor()
            perdas_por_janela: dict[str, list[int]] = {regiao: [] for regiao in REGIOES}

            for window_id, tokens in tokens_de_janela.items():
                trilha_janelas.total_in += 1
                if window_id not in transcricoes:
                    trilha_janelas.drop(DROP_SEM_TRANSCRICAO)
                    continue
                if not tokens:
                    trilha_janelas.drop(DROP_REFERENCIA_VAZIA)
                    continue
                contagem = {"chave": [0, 0, 0], "nchave": [0, 0, 0]}  # [S, D, N]
                for indice, palavra in enumerate(tokens):
                    grupo = "chave" if palavra in chaves else "nchave"
                    contagem[grupo][2] += 1
                    kind = erro_na_posicao.get((window_id, indice))
                    if kind == "substitute":
                        contagem[grupo][0] += 1
                    elif kind == "delete":
                        contagem[grupo][1] += 1
                falante = falante_de[window_id]
                j = reamostrador.posicao[falante]
                # `insertions=0` é a definição do estimando, não um descuido: ver o
                # cabeçalho. O campo `WER` destes registros é `(S+D)/N` nas chaves.
                registros_chave.append(
                    WerRecord(
                        window_id=window_id,
                        speaker_code=falante,
                        model_key=args.model_key,
                        substitutions=contagem["chave"][0],
                        insertions=0,
                        deletions=contagem["chave"][1],
                        n_reference_words=contagem["chave"][2],
                        normalizer_version=version,
                    )
                )
                registros_nchave.append(
                    WerRecord(
                        window_id=window_id,
                        speaker_code=falante,
                        model_key=args.model_key,
                        substitutions=contagem["nchave"][0],
                        insertions=0,
                        deletions=contagem["nchave"][1],
                        n_reference_words=contagem["nchave"][2],
                        normalizer_version=version,
                    )
                )
                perdidas = contagem["chave"][0] + contagem["chave"][1]
                chave_erros[j] += perdidas
                chave_n[j] += contagem["chave"][2]
                nchave_erros[j] += contagem["nchave"][0] + contagem["nchave"][1]
                nchave_n[j] += contagem["nchave"][2]
                if contagem["chave"][2] == 0:
                    # "Esta história continua encontrável?" não tem resposta numa
                    # janela que não tinha nenhuma chave para perder. Ela sai da
                    # proporção de janelas — contada, com motivo — e continua
                    # valendo na taxa por palavra, onde contribui 0 de 0.
                    trilha_janelas.drop(DROP_SEM_CHAVE)
                    continue
                janelas_elegiveis[j] += 1
                if perdidas:
                    janelas_com_perda[j] += 1
                perdas_por_janela[regiao_de_falante[falante]].append(perdidas)
                trilha_janelas.kept += 1
            trilha_janelas.assert_balanced()

            visto_palavras = int(chave_n.sum() + nchave_n.sum())
            visto_edicoes = int(chave_erros.sum() + nchave_erros.sum())
            if (visto_palavras, visto_edicoes) != (esperado_palavras, esperado_edicoes):
                raise AssertionError(
                    f"Partição chave/não-chave não fecha (q={q}, guarda={com_guarda}): "
                    f"palavras {visto_palavras} != {esperado_palavras}, "
                    f"edições {visto_edicoes} != {esperado_edicoes}."
                )

            lacuna_chave = gap_with_ci(
                registros_chave, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level
            )
            lacuna_sub = gap_with_ci(
                registros_chave, regiao_de_falante, reamostras, field="S", ci_level=boot.ci_level
            )
            lacuna_del = gap_with_ci(
                registros_chave, regiao_de_falante, reamostras, field="D", ci_level=boot.ci_level
            )
            lacuna_nchave = gap_with_ci(
                registros_nchave, regiao_de_falante, reamostras, field="WER", ci_level=boot.ci_level
            )
            lacuna_janelas = reamostrador.lacuna_de_razao(janelas_com_perda, janelas_elegiveis)
            did = reamostrador.diferenca_em_diferencas(chave_erros, chave_n, nchave_erros, nchave_n)

            # Travessia independente: o bootstrap escrito neste script tem de
            # reproduzir o de `gap_with_ci` quando os dois estimam a MESMA coisa.
            # Se divergirem, um dos dois está indexando falante errado, e o erro
            # seria invisível em qualquer das duas saídas isoladamente.
            conferencia = reamostrador.lacuna_de_razao(chave_erros, chave_n)
            for nome, meu, dele in (
                ("gap_pp", conferencia["gap_pp"], lacuna_chave.gap_pp),
                ("ci_lo_pp", conferencia["ci_lo_pp"], lacuna_chave.ci_lo_pp),
                ("ci_hi_pp", conferencia["ci_hi_pp"], lacuna_chave.ci_hi_pp),
            ):
                if abs(float(meu) - dele) > 1e-9:
                    raise AssertionError(
                        f"Reamostrador e gap_with_ci divergem em {nome} "
                        f"(q={q}, guarda={com_guarda}): {meu} != {dele}."
                    )

            rotulo = f"q{q:.2f}_f{corte}_{'guarda' if com_guarda else 'sem_guarda'}"
            trilhas[rotulo] = trilha_palavras.to_markdown() + trilha_janelas.to_markdown()
            linhas.append(
                {
                    "mass_quantile": q,
                    "freq_cutoff": corte,
                    "guard": com_guarda,
                    "n_key_types": len(chaves),
                    "n_key_tokens": int(chave_n.sum()),
                    "n_key_tokens_ne": int(reamostrador.observado(chave_n)["NE"]),
                    "n_key_tokens_se": int(reamostrador.observado(chave_n)["SE"]),
                    "key_ne_pct": 100 * lacuna_chave.ne,
                    "key_se_pct": 100 * lacuna_chave.se,
                    "key_gap_pp": lacuna_chave.gap_pp,
                    "key_ci_lo_pp": lacuna_chave.ci_lo_pp,
                    "key_ci_hi_pp": lacuna_chave.ci_hi_pp,
                    "key_crosses_zero": lacuna_chave.crosses_zero,
                    "key_frac_positive": lacuna_chave.frac_positive,
                    "key_sub_ne_pct": 100 * lacuna_sub.ne,
                    "key_sub_se_pct": 100 * lacuna_sub.se,
                    "key_sub_gap_pp": lacuna_sub.gap_pp,
                    "key_sub_ci_lo_pp": lacuna_sub.ci_lo_pp,
                    "key_sub_ci_hi_pp": lacuna_sub.ci_hi_pp,
                    "key_sub_crosses_zero": lacuna_sub.crosses_zero,
                    "key_del_ne_pct": 100 * lacuna_del.ne,
                    "key_del_se_pct": 100 * lacuna_del.se,
                    "key_del_gap_pp": lacuna_del.gap_pp,
                    "key_del_ci_lo_pp": lacuna_del.ci_lo_pp,
                    "key_del_ci_hi_pp": lacuna_del.ci_hi_pp,
                    "key_del_crosses_zero": lacuna_del.crosses_zero,
                    "nonkey_ne_pct": 100 * lacuna_nchave.ne,
                    "nonkey_se_pct": 100 * lacuna_nchave.se,
                    "nonkey_gap_pp": lacuna_nchave.gap_pp,
                    "nonkey_ci_lo_pp": lacuna_nchave.ci_lo_pp,
                    "nonkey_ci_hi_pp": lacuna_nchave.ci_hi_pp,
                    "nonkey_crosses_zero": lacuna_nchave.crosses_zero,
                    "key_over_nonkey_ne": lacuna_chave.ne / lacuna_nchave.ne,
                    "key_over_nonkey_se": lacuna_chave.se / lacuna_nchave.se,
                    "excess_ne_pp": did["excess_ne_pp"],
                    "excess_se_pp": did["excess_se_pp"],
                    "did_pp": did["did_pp"],
                    "did_ci_lo_pp": did["ci_lo_pp"],
                    "did_ci_hi_pp": did["ci_hi_pp"],
                    "did_crosses_zero": did["crosses_zero"],
                    "n_windows_eligible_ne": int(reamostrador.observado(janelas_elegiveis)["NE"]),
                    "n_windows_eligible_se": int(reamostrador.observado(janelas_elegiveis)["SE"]),
                    "window_loss_ne_pct": lacuna_janelas["ne_pct"],
                    "window_loss_se_pct": lacuna_janelas["se_pct"],
                    "window_loss_gap_pp": lacuna_janelas["gap_pp"],
                    "window_loss_ci_lo_pp": lacuna_janelas["ci_lo_pp"],
                    "window_loss_ci_hi_pp": lacuna_janelas["ci_hi_pp"],
                    "window_loss_crosses_zero": lacuna_janelas["crosses_zero"],
                    "n_windows_dropped_no_key": trilha_janelas.dropped.get(DROP_SEM_CHAVE, 0),
                }
            )
            if q == args.quantil_principal and com_guarda:
                detalhe_principal = {
                    "cutoff": corte,
                    "n_key_types": len(chaves),
                    # Para a comparação entre sistemas (scripts/22): as contagens por
                    # janela e a impressão digital do conjunto de chaves, que tem de
                    # ser idêntico entre sistemas (vem só da referência).
                    "registros": [
                        (
                            r.window_id,
                            r.speaker_code,
                            r.substitutions,
                            r.deletions,
                            r.n_reference_words,
                        )
                        for r in registros_chave
                    ],
                    "chaves_sha256": hashlib.sha256(
                        "\n".join(sorted(chaves)).encode("utf-8")
                    ).hexdigest(),
                    "word_ledger": trilha_palavras.to_markdown(),
                    "window_ledger": trilha_janelas.to_markdown(),
                    "losses_ccdf": {
                        regiao: {
                            f">= {k}": (
                                sum(1 for v in perdas_por_janela[regiao] if v >= k)
                                / len(perdas_por_janela[regiao])
                            )
                            for k in (1, 2, 3, 5)
                        }
                        for regiao in REGIOES
                    },
                }

    tabela = pd.DataFrame(linhas)
    principal = tabela[(tabela["mass_quantile"] == args.quantil_principal) & tabela["guard"]].iloc[
        0
    ]

    # --------------------------------------------------- relatório do principal
    print(
        f"\n=== Limiar principal: f ≤ {principal['freq_cutoff']} "
        f"({'quartil inferior' if args.quantil_principal == 0.25 else 'quantil'} da massa de "
        f"tokens, q={args.quantil_principal:.2f}), guarda ligada ==="
    )
    print("\n".join(detalhe_principal["word_ledger"]))  # type: ignore[arg-type]
    print(
        "  (as palavras 'descartadas' acima NÃO saem da análise: são o grupo de\n"
        "   comparação das não-chaves, item 3 abaixo.)"
    )
    print("\n".join(detalhe_principal["window_ledger"]))  # type: ignore[arg-type]
    print(
        f"\n  tipos de chave: {principal['n_key_types']} | tokens de chave: "
        f"{principal['n_key_tokens']} (NE {principal['n_key_tokens_ne']}, "
        f"SE {principal['n_key_tokens_se']})"
    )

    print("\n--- 1. Erro sobre chaves de busca (substituição + deleção) ---")
    print(f"{'conjunto':<14}{'NE':>9}{'SE':>9}{'razão':>8}{'lacuna':>10}{'IC 95%':>22}  zero?")
    for rotulo, pre in (("chaves", "key"), ("não-chaves", "nonkey")):
        marca = "cruza" if principal[f"{pre}_crosses_zero"] else "NÃO cruza"
        print(
            f"{rotulo:<14}{principal[f'{pre}_ne_pct']:>8.2f}%{principal[f'{pre}_se_pct']:>8.2f}%"
            f"{principal[f'{pre}_ne_pct'] / principal[f'{pre}_se_pct']:>7.2f}x"
            f"{principal[f'{pre}_gap_pp']:>+9.2f} pp  "
            f"[{principal[f'{pre}_ci_lo_pp']:>+6.2f}, {principal[f'{pre}_ci_hi_pp']:>+6.2f}]"
            f"   {marca}"
        )
    print(
        f"\n  reamostras com lacuna > 0 nas chaves: {principal['key_frac_positive']:.4f}\n"
        "  referência: lacuna de WER deste sistema (todas as palavras, com inserção):\n"
        f"    {_pp(lacuna_wer['gap_pp'])} pp  IC [{_pp(lacuna_wer['ci_lo_pp'])}; "
        f"{_pp(lacuna_wer['ci_hi_pp'])}]  ({args.wer_regional})"
    )

    print("\n--- 2. Resultado ERRADO ou resultado VAZIO: a chave é trocada ou desaparece? ---")
    print(f"{'tipo':<26}{'NE':>9}{'SE':>9}{'lacuna':>10}{'IC 95%':>22}  zero?")
    for rotulo, pre in (
        ("substituída (resp. errada)", "key_sub"),
        ("deletada (resp. vazia)", "key_del"),
    ):
        marca = "cruza" if principal[f"{pre}_crosses_zero"] else "NÃO cruza"
        print(
            f"{rotulo:<26}{principal[f'{pre}_ne_pct']:>8.2f}%{principal[f'{pre}_se_pct']:>8.2f}%"
            f"{principal[f'{pre}_gap_pp']:>+9.2f} pp  "
            f"[{principal[f'{pre}_ci_lo_pp']:>+6.2f}, {principal[f'{pre}_ci_hi_pp']:>+6.2f}]"
            f"   {marca}"
        )

    print("\n--- 3. Chaves contra não-chaves: o WER subestima o dano à busca? ---")
    print(
        "  taxa das chaves − taxa das não-chaves, DENTRO de cada região:\n"
        f"    NE {principal['key_ne_pct']:.2f}% − {principal['nonkey_ne_pct']:.2f}% = "
        f"{principal['excess_ne_pp']:+.2f} pp"
        f"      SE {principal['key_se_pct']:.2f}% − {principal['nonkey_se_pct']:.2f}% = "
        f"{principal['excess_se_pp']:+.2f} pp\n"
        + (
            "  Em termos ABSOLUTOS o modelo erra MENOS nas chaves nas duas regiões — as\n"
            "  não-chaves são dominadas por palavra funcional, que ele deleta muito. Logo\n"
            "  'erra mais nas chaves' é FALSO como leitura absoluta, e dizê-lo seria errado.\n"
            if principal["excess_ne_pp"] < 0 and principal["excess_se_pp"] < 0
            else "  Em termos absolutos, chaves e não-chaves NÃO têm o mesmo sinal de excesso\n"
            "  nas duas regiões; ler a tabela acima antes de qualquer frase sobre isso.\n"
        )
        + "  O que difere entre as regiões é a DISPARIDADE:\n"
        f"    razão NE/SE  {principal['key_ne_pct'] / principal['key_se_pct']:.2f}x nas chaves "
        f"contra {principal['nonkey_ne_pct'] / principal['nonkey_se_pct']:.2f}x nas não-chaves\n"
        f"    lacuna das lacunas {principal['did_pp']:+.2f} pp  "
        f"IC [{principal['did_ci_lo_pp']:+.2f}, {principal['did_ci_hi_pp']:+.2f}]  "
        f"({'cruza zero' if principal['did_crosses_zero'] else 'NÃO cruza zero'})\n"
        + (
            f"  Leitura: a lacuna de WER ({_pp(lacuna_wer['gap_pp'])} pp, todas as palavras)\n"
            "  SUBESTIMA o dano à busca. O dano não é proporcional ao WER; ele está\n"
            "  concentrado justamente nas palavras raras, que são as que servem de chave."
            if principal["did_pp"] > 0 and not principal["did_crosses_zero"]
            else "  Leitura: a diferença em diferenças NÃO sustenta que o WER subestime o\n"
            "  dano à busca neste sistema."
        )
    )

    print("\n--- 4. Janelas que perdem ao menos uma chave ('esta história é encontrável?') ---")
    print(
        f"  NE {principal['window_loss_ne_pct']:.1f}% de {principal['n_windows_eligible_ne']} "
        f"janelas | SE {principal['window_loss_se_pct']:.1f}% de "
        f"{principal['n_windows_eligible_se']}\n"
        f"  lacuna {principal['window_loss_gap_pp']:+.2f} pp  "
        f"IC [{principal['window_loss_ci_lo_pp']:+.2f}, {principal['window_loss_ci_hi_pp']:+.2f}]"
        f"  ({'cruza zero' if principal['window_loss_crosses_zero'] else 'NÃO cruza zero'})"
    )
    ccdf = detalhe_principal["losses_ccdf"]
    print(f"\n  cauda (descritivo){'NE':>12}{'SE':>9}")
    for k in (1, 2, 3, 5):
        print(
            f"  ≥ {k} chave(s) perdida(s){100 * ccdf['NE'][f'>= {k}']:>11.1f}%"  # type: ignore[index]
            f"{100 * ccdf['SE'][f'>= {k}']:>8.1f}%"  # type: ignore[index]
        )

    # ---------------------------------------- inserção de termo que não foi dito
    # Terceiro modo de falha da busca, fora do estimando porque inserção não tem
    # palavra de referência: o ASR ESCREVE um termo raro que ninguém disse, e a
    # história passa a aparecer numa busca errada. Descritivo, sem IC.
    corte_principal = int(principal["freq_cutoff"])
    insercoes = pares[pares["kind"] == "insert"]
    print("\n--- Extra, descritivo: inserção de termo raro (falso positivo de busca) ---")
    print(f"{'região':<8}{'inserções':>11}{'raras':>8}{'por 1k palavras':>17}")
    palavras_por_regiao = {
        regiao: sum(
            len(tokens_de_janela[w])
            for w in tokens_de_janela
            if regiao_de_falante[falante_de[w]] == regiao
        )
        for regiao in REGIOES
    }
    insercoes_raras = []
    for regiao in REGIOES:
        sel = insercoes[insercoes["region"] == regiao]
        raras = sum(1 for h in sel["hypothesis"] if frequencias.get(h, 0) <= corte_principal)
        insercoes_raras.append(
            {
                "region": regiao,
                "n_insertions": len(sel),
                "n_rare": raras,
                "per_1k_reference_words": 1000 * raras / palavras_por_regiao[regiao],
            }
        )
        print(
            f"{regiao:<8}{len(sel):>11}{raras:>8}"
            f"{1000 * raras / palavras_por_regiao[regiao]:>17.2f}"
        )

    # ------------------------------------------------------------ sensibilidade
    print("\n=== Sensibilidade ao limiar e à guarda (a mesma lacuna, 10 construções) ===")
    print(
        f"{'quantil':>8}{'f* ≤':>6}{'guarda':>8}{'chaves (tok)':>14}"
        f"{'chave NE':>10}{'chave SE':>10}{'lacuna':>9}{'IC 95%':>20}{'não-chave':>11}"
    )
    for _, linha in tabela.iterrows():
        print(
            f"{linha['mass_quantile']:>8.2f}{linha['freq_cutoff']:>6}"
            f"{'sim' if linha['guard'] else 'não':>8}{linha['n_key_tokens']:>14}"
            f"{linha['key_ne_pct']:>9.2f}%{linha['key_se_pct']:>9.2f}%"
            f"{linha['key_gap_pp']:>+8.2f}  [{linha['key_ci_lo_pp']:>+5.2f},"
            f"{linha['key_ci_hi_pp']:>+6.2f}]{linha['nonkey_gap_pp']:>+10.2f}"
        )
    com_guarda = tabela[tabela["guard"]].sort_values("mass_quantile")
    monotona = com_guarda["key_gap_pp"].is_monotonic_decreasing
    gap_principal = com_guarda.loc[
        com_guarda["mass_quantile"] == args.quantil_principal, "key_gap_pp"
    ]
    e_menor = bool(len(gap_principal)) and gap_principal.iloc[0] <= com_guarda["key_gap_pp"].min()
    print(
        "\n  A última coluna é a lacuna nas NÃO-chaves, para leitura lado a lado.\n"
        "  Leitura (com guarda): a lacuna nas chaves "
        + ("É" if monotona else "NÃO é")
        + " monotonicamente maior quanto mais raro o corte, e o limiar principal "
        + ("É" if e_menor else "NÃO é")
        + " o que dá o MENOR valor da grade."
    )

    # -------------------------------------------------------------- artefatos
    destino = args.outputs
    tabela.to_csv(destino / f"retrieval_keys_{version}.csv", index=False)
    resumo = {
        "normalizer_version": version,
        "model_key": args.model_key,
        "framing": (
            "CORAA-MUPE vem do Museu da Pessoa (história oral); a tarefa natural do "
            "acervo é achar histórias de vida. A medida é a taxa de erro do ASR "
            "restrita às palavras que servem de chave de busca, NE contra SE."
        ),
        "key_definition": {
            "primary_criterion": "frequência do tipo nas 1.602 transcrições de referência",
            "threshold_rule": (
                "maior corte inteiro f* cuja massa de tokens acumulada não excede o quantil pedido"
            ),
            "main_mass_quantile": args.quantil_principal,
            "main_freq_cutoff": corte_principal,
            "grid": {f"{q:.2f}": limiares[q] for q in quantis},
            "guard": {
                "closed_class_forms": len(PALAVRAS_FUNCIONAIS),
                "min_characters": MIN_CARACTERES,
                "role": "secundária; só remove candidatos; reportada ligada e desligada",
            },
            "insertions_excluded": (
                "inserção não tem palavra de referência e não pode estropiar uma chave "
                "existente; entra só na tabela descritiva de falso positivo"
            ),
        },
        "corpus": {
            "n_windows": int(len(janelas)),
            "n_types": len(frequencias),
            "n_reference_tokens": total_tokens,
            "n_windows_zero_edits": len(sem_pares),
        },
        "bootstrap": {
            "n_resamples": reamostras.n_resamples,
            "seed": reamostras.seed,
            "stratify_by": reamostras.stratify_by,
            "ci_level": boot.ci_level,
            "ci_type": boot.ci_type,
            "aggregation": boot.aggregation,
            "stratum_sizes": reamostras.observed_stratum_sizes,
            "unit": "falante",
        },
        "main": {k: (v.item() if hasattr(v, "item") else v) for k, v in principal.items()},
        "losses_ccdf": detalhe_principal["losses_ccdf"],
        "rare_insertions": insercoes_raras,
        "sensitivity": linhas,
        "exclusion_ledgers": trilhas,
        "reference_wer_gap": {
            "source": str(args.wer_regional),
            "gap_pp": lacuna_wer["gap_pp"],
            "ci_pp": [lacuna_wer["ci_lo_pp"], lacuna_wer["ci_hi_pp"]],
        },
    }
    (destino / f"retrieval_keys_{version}.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # Arquivos à parte (o JSON acima não muda): as contagens por janela do
    # limiar principal, para a escala de razão e a comparação pareada entre
    # sistemas no scripts/22.
    pd.DataFrame(
        detalhe_principal["registros"],
        columns=["window_id", "speaker_code", "substitutions", "deletions", "n_reference_words"],
    ).to_csv(destino / f"retrieval_keys_por_janela_{version}.csv", index=False)
    (destino / f"retrieval_keys_por_janela_{version}.meta.json").write_text(
        json.dumps(
            {
                "model_key": args.model_key,
                "normalizer_version": version,
                "mass_quantile": args.quantil_principal,
                "freq_cutoff": detalhe_principal["cutoff"],
                "guard": True,
                "n_key_types": detalhe_principal["n_key_types"],
                "key_set_sha256": detalhe_principal["chaves_sha256"],
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"\n# escritos em {destino}:"
        f"\n  - retrieval_keys_{version}.json"
        f"\n  - retrieval_keys_{version}.csv  ({len(tabela)} linhas: limiar × guarda)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
