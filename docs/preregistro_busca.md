# Pré-registro — experimento de busca (o documento é encontrado?)

**Data:** 2026-11-26. Escrito e commitado **antes** de existir código que leia saída
de ASR para busca. Quando este arquivo foi escrito, não existia nenhum resultado de
busca sobre transcrição de ASR, nem agregado nem por região.

**Plano de execução:**
`~/.claude/plans/pasted-content-id-bbd4-leia-d-cuddly-beaver-of-ea3e0ef6-45f5-4b85-99a3-fffebea27d1a.md`
(aprovado pelo autor em 26/11). Este arquivo fixa o que se mede e como se lê.

**Herda, por referência, de `docs/preregistro_familias_asr.md` (commit `96a8e9f`):** os
três sistemas e as saídas usadas (§2), o bootstrap (§3), as duas escalas (§4) e o
critério de replicação (§5). Aquele arquivo não é alterado.

---

## 1. Por que

A medida de consequência do trabalho é a lacuna nas chaves de busca (`scripts/11`).
Ela é um proxy: conta **palavra perdida**, (S+D)/N nas chaves, a partir do
alinhamento. A pergunta deste pré-registro é a do item 2 do `docs/backlog.md`:
**a palavra perdida vira documento não encontrado, e mais no NE?**

## 2. O que já se sabe, e o que é cego

**Não é cego:** o proxy por região, nos três sistemas (`docs/relatorio_progresso.md`,
§20.4). Chaves erradas: `large_v3` 8,37% contra 5,84% (razão 1,43), `bp400_xlsr`
35,01% contra 26,34% (1,33), `azure` 12,86% contra 9,15% (1,41). A direção esperada é
NE pior. Quem desenhou este experimento conhecia esses números.

**É cego:** todo resultado no nível do documento. Nenhuma consulta foi rodada contra
transcrição de ASR.

**Medido só na referência, em 26/11, para escolher o desenho.** Sondas de leitura, sem
script versionado; o `scripts/25` as reproduz antes de qualquer leitura de ASR. Se um
número divergir, este arquivo ganha nota datada (§12).

| medida (referência, normalizador `v1`, chaves f* = 52 com guarda) | NE | SE |
|---|---|---|
| janelas / falantes | 307 / 33 | 1.295 / 132 |
| pares (janela, termo-chave) | 6.328 | 29.490 |
| … termo aparece 1 vez na janela | 84,3% | 86,0% |
| … termo só existe nesta janela (df = 1) | 1.032 | 5.579 |
| … termo existe em até 10 janelas (df ≤ 10) | 3.786 | 18.222 |
| janelas sem nenhum termo de df ≤ 10 | 0 | 0 |
| consultas de 2 termos (§6, S2), antes da elegibilidade | 1.372 | 6.034 |
| … janela de origem em 1º lugar no índice da referência | 98,8% | 99,1% |

As janelas de um falante não são contíguas (0 sobreposições; intervalo mediano de
440 s entre janelas consecutivas), e cada falante tem 377 s de áudio transcrito na
mediana. **"A entrevista" não existe neste material**: o documento é o trecho.

## 3. Coleção e documentos

- **Documento:** a janela. São 1.602 por índice.
- **Texto do documento** no índice de um sistema: `normalize(hipótese, "v1")`,
  separado em espaços. No índice da referência: `normalize(reference_text, "v1")`.
- **Termo:** o token do normalizador `v1`, sem radicalização e sem remoção de acento.
  É a mesma identidade de palavra do WER e das chaves.
- Janela que o sistema devolveu vazia é documento de tamanho 0 e nunca é devolvida.
- Os três sistemas cobrem as 1.602 janelas. Se um índice tiver menos, o script para.
- **O índice é o acervo e fica fixo.** O bootstrap reamostra os falantes das janelas
  buscadas, não os documentos do índice.

## 4. Consultas — só da referência

- **Conjunto de chaves:** o do `scripts/11`, `conjunto_de_chaves` com quantil de massa
  0,25 e guarda ligada. Impressão digital exigida:
  `09718a5631100faf2de5f3bfde6b7d31efdea7e408acad7f9127d59fdff8c3c1`.
- **df(t):** número de janelas cuja referência normalizada contém o termo t.
- **Consulta primária:** um termo. Todo tipo-chave com df ≤ 10 é uma consulta
  (censo, sem sorteio). "O termo cabe na primeira página de resultados."
- **Documento relevante:** toda janela cuja referência contém o termo.
- **Unidade:** o par (termo, janela relevante). O par conta para a região do falante
  da janela.
- **Sem tipo de termo.** A referência vem em minúsculas e sem pontuação, o projeto
  não tem NER e tipar com LLM seria serviço externo. Lugar, pessoa e profissão não
  saem da referência de modo determinístico; ano vem por extenso e pede busca por
  frase.
- O conjunto de consultas é congelado pelo `scripts/25` (impressão digital em
  `outputs/busca_consultas_v1.meta.json`) e commitado antes de qualquer leitura de
  ASR. O `scripts/26` confere a impressão digital e para se ela diferir.

## 5. Motor e desfecho primário

**Motor:** BM25 Okapi, implementado no repositório (`src/nefair/analysis/search.py`),
parâmetros em `configs/search.yaml`.

- pontuação de um documento d para a consulta q:
  Σ_t idf(t) · tf(t,d) · (k1 + 1) / (tf(t,d) + k1 · (1 − b + b · |d| / avgdl));
- idf(t) = ln(1 + (N − df_i(t) + 0,5) / (df_i(t) + 0,5)), com df_i e avgdl **do
  índice consultado**;
- k1 = 1,2 e b = 0,75;
- ordem: pontuação decrescente, depois `window_id` crescente;
- documento sem nenhum termo da consulta não é devolvido.

**Desfecho primário (P1).** Fração dos pares (termo, janela relevante) em que a
janela **não está entre os 10 primeiros** resultados no índice do sistema. Por
região: soma das falhas sobre soma dos pares (`pooled`).

**P2.** O mesmo, com a escolaridade controlada: padronização direta
(`standardize_gap`) nos falantes com estrato, por sistema, sem pareamento, como no
`scripts/16`.

**Escalas, ambas primárias:** lacuna NE − SE em pontos percentuais e razão NE/SE,
das mesmas reamostras.

No índice da referência a taxa de P1 é 0 por construção (df ≤ 10 e corte em 10).
Toda falha é, portanto, atribuível ao ASR. O script verifica isso (§8).

## 6. Secundários, fixados aqui

| | desfecho | definição |
|---|---|---|
| S1 | item conhecido estrito | pares com df = 1; falha no 1º lugar e nos 10 primeiros |
| S2 | consulta de 2 termos | abaixo |
| S3 | documento = falante | abaixo |
| S4 | analisador tolerante | abaixo |
| S5 | resultado errado (descritivo, sem IC) | janela entre os 10 primeiros de uma consulta primária cujo termo a referência dela não tem; por região da janela intrusa, por mil palavras de referência |
| S6 | busca contra proxy | P1 − lacuna das chaves do `scripts/11`, em pp, e razão das razões, nas mesmas reamostras |
| S7 | média por janela | fração de pares com falha em cada janela, média por região, com o mesmo bootstrap |

**S2.** Para cada janela, os termos elegíveis da consulta primária são ordenados pelo
sha256 de `"<window_id>|<termo>"` (UTF-8, hexadecimal, crescente). As consultas são
os pares consecutivos e disjuntos (1º com 2º, 3º com 4º, …), no máximo 5 por janela.
A consulta é elegível se, no índice da referência, a janela de origem fica em 1º
lugar com pontuação estritamente maior que a do 2º (diferença > 1e-12). Desfechos no
índice do sistema: falha no 1º lugar, falha nos 10 primeiros (pp e razão) e MRR
(diferença NE − SE; recíproco 0 quando a janela não é devolvida).

**S3.** Documento = as janelas do falante concatenadas em ordem de `window_id` (165
documentos). O conjunto de chaves é o mesmo. df entre falantes; termo elegível com
df ≤ 10; par (termo, falante relevante); falha = fora dos 10 primeiros. No texto,
esse documento se chama "os trechos do falante", nunca "a entrevista".

**S4.** O token passa por `_sem_acento` e `rstrip("s")`, a regra que define as
categorias `diacritico` e `plural_s` no `scripts/09`, na consulta e nos dois
índices. Token que fica vazio sai. Termos que colapsam viram uma consulta só. df e
elegibilidade (df ≤ 10) são recalculados sob o analisador; o desfecho é o de P1.

## 7. Sistemas, estatística e replicação

- **Sistemas:** `large_v3`, `bp400_xlsr` e `azure`, com as transcrições commitadas.
  O conjunto de consultas é idêntico nos três.
- **Bootstrap:** bloco `wer_bootstrap` de `configs/analysis.yaml` (5.000 reamostras,
  semente 20261026, estratificado por região, falante como unidade, percentílico,
  95%). O conjunto de falantes é o do `scripts/11`, logo os sorteios são os mesmos.
- **P2:** as reamostras são as dos falantes com estrato de escolaridade (151 no
  `scripts/16`).
- **Critério de replicação**, por sistema e por desfecho primário, nas duas escalas:

| resultado | definição |
|---|---|
| **replica** | mesmo sinal (NE pior) e IC 95% exclui o nulo |
| **consistente** | mesmo sinal, IC inclui o nulo |
| **não replica** | lacuna ≤ 0 (ou razão ≤ 1) |

- **Secundário entre sistemas:** diferença pareada sistema − `large_v3` de P1, em pp
  e em razão das razões.

## 8. Portão, antes de qualquer número por região

Tudo agregado, **sem quebra por região**.

**G1, estrutural, por sistema:** 1.602 documentos no índice; impressão digital das
chaves e das consultas igual à congelada; P1 = 0 no índice da referência; toda
consulta de S2 com a janela de origem em 1º no índice da referência; a soma dos
pares por falante igual ao total de pares.

**G2, âncora:** a taxa agregada de P1 tem de ficar entre **0,5× e 2,0×** a taxa
agregada de chaves erradas do mesmo sistema, (S+D)/N em
`retrieval_keys_por_janela_v1.csv`. **Derivado** dos artefatos commitados: 6,30%
(`large_v3`), 27,90% (`bp400_xlsr`), 9,82% (`azure`). Motivo da faixa: P1 se
restringe a termos de df ≤ 10, mais raros que o conjunto de chaves, e o proxy cresce
quanto mais rara a chave (relatório, §17.3), o que empurra para cima; contar o termo
uma vez por janela, sem depender do alinhamento, empurra para baixo.

**Se o portão falhar:** parar. Corrigir só bugs destas classes: normalização
diferente entre consulta e índice; transcrições de outro sistema; df ou
elegibilidade calculados no índice errado; ordem ou desempate. **Nunca** mudar k1,
b, o teto de df ou o corte em 10 para cair na faixa. Sem bug encontrado, o valor
fora da faixa é reportado e a decisão volta ao autor.

**Cláusula de piso.** Desfecho cuja taxa agregada de falha fique abaixo de 1% é
reportado como "no piso" e **não** é lido como ausência de disparidade.

## 9. O que cada padrão significa (fixado antes)

| padrão | leitura |
|---|---|
| P1 replica ou é consistente nos três | a perda de palavras vira trecho não devolvido na busca por um termo raro, em três famílias de ASR |
| P1 não replica | o proxy não se converte em documento não encontrado; o texto fica em "palavra perdida" |
| P1 replica e P2 só consistente | o dano à busca existe; a parte atribuível à região, com a escolaridade igualada, não se separa de zero |
| S2 no piso nos 10 primeiros | a redundância de uma consulta de dois termos absorve a perda; a afirmação vale para busca de termo único |
| S2 com lacuna no 1º lugar, sem lacuna nos 10 primeiros | o trecho do NE é encontrado, mas ranqueado abaixo |
| S3 sem lacuna | com os trechos do falante juntos, a repetição do termo absorve a perda |
| S4 encolhe a lacuna de P1 | parte do dano é acento e plural, que um buscador com radicalização absorve |

**Expectativa declarada.** P1 deve cair perto do proxy: em cerca de 85% dos pares o
termo aparece uma única vez na janela. O ganho de P1 é de unidade (documento em vez
de palavra) e de independência do alinhamento. Os resultados em aberto são S2 e S3.

Todo resultado é reportado, inclusive "a lacuna desaparece".

## 10. Regras de execução

- A execução principal é a de análise. Não há melhor-de-N.
- Tudo é determinístico: duas execuções geram os mesmos bytes.
- Nada é retranscrito e nada é enviado a serviço externo.
- Nenhum artefato versionado novo contém texto do MuPe: só contagens e impressões
  digitais. A lista de consultas com as palavras fica em
  `outputs/busca_consultas_v1.parquet`, fora do git pelo `.gitignore`.
- Todo par, consulta ou janela que saia de uma conta é contado, com o motivo.
- Medição nova entra primeiro em `docs/relatorio_progresso.md`.

## 11. D8 e limitações herdadas

O D8 segue aberto (`contamination_checked: false`) e **não bloqueia** este
experimento: o portão `assert_contamination_checked` só existe na execução da trilha
de compreensão (`src/nefair/run/runner.py`). O que ele impõe aqui é leitura:

- a taxa absoluta de sucesso da família Whisper é um teto, e a consulta nasce de uma
  referência que veio de WhisperX (`leal2025`, §3.3);
- por isso a razão NE/SE e o `bp400_xlsr`, de treino verificável, pesam mais que o
  nível absoluto de qualquer sistema;
- a chave de busca segue aproximada por frequência (relatório, §23, item 18);
- busca densa não é testada: o resultado vale para busca lexical.

## 12. Desvios

Qualquer desvio deste arquivo entra aqui, com data e motivo. O texto acima não é
editado depois do primeiro resultado.

## 13. Ordem de corte, se faltar tempo

S6, S5, S3, S4, S7. Ficam P1 e P2 nos três sistemas, S1 e S2.

## 14. Fora do escopo

Consulta tipada (lugar, pessoa, profissão), busca por frase para anos, busca densa,
radicalizador completo, o `whisper-1` e o braço do entrevistador.
