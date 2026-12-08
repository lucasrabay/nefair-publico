# nefair

> **Summary (EN).** Code, pre-registrations and aggregate results of an
> undergraduate thesis (UFPB, 2026) that audits regional bias in automatic speech
> recognition for Brazilian Portuguese. It compares speakers born in the Northeast
> and in the Southeast of Brazil on the CORAA-MUPE-ASR corpus (oral-history
> interviews), across three ASR systems: Whisper large-v3, `lgris/bp400-xlsr`
> (CTC) and Azure AI Speech. No corpus text is included: no reference
> transcripts, no ASR outputs, no word lists. To reproduce the results, accept the
> corpus terms on Hugging Face and run the pipeline described below. Code: MIT.
> Pre-registrations and aggregate results: CC BY 4.0.

Este repositório é o código do Trabalho de Conclusão de Curso

> **Viés regional em modelos de reconhecimento automático de fala: uma auditoria
> Nordeste–Sudeste de três famílias de ASR para o português brasileiro**
> Lucas Rabay Butcher. Orientador: Prof. Dr. Jorge Henrique Norões Viana.
> Bacharelado em Ciência de Dados para Negócios, Centro de Ciências Sociais
> Aplicadas, Universidade Federal da Paraíba (UFPB), 2026.

O trabalho mede, no corpus [CORAA-MUPE-ASR](https://huggingface.co/datasets/nilc-nlp/CORAA-MUPE-ASR),
a diferença de erro de transcrição entre falantes nascidos no Nordeste (NE) e no
Sudeste (SE), em três sistemas de arquiteturas e fornecedores diferentes: Whisper
`large-v3`, o CTC `lgris/bp400-xlsr` e o Azure AI Speech. Nos três sistemas, a
taxa de substituição, o erro nas palavras que servem de chave de busca (também com
a escolaridade controlada) e a falha de recuperação numa busca lexical (desfecho
P1) são maiores no NE, com o IC 95% excluindo o nulo
(`outputs/cross_system_v1.json`, `outputs/busca_cross_system_v1.json`).

Aqui estão o código, os dois pré-registros e os resultados agregados, para que um
leitor de fora possa conferir e reproduzir o trabalho.

## O que não está aqui, e por quê

- **Nenhum texto do corpus.** O CORAA-MUPE-ASR é distribuído mediante aceite de
  termos, e a licença tem uma cláusula de não derivados cujo alcance não foi
  esclarecido. Por isso não há aqui transcrições de referência, transcrições dos
  sistemas, trechos de fala, listas de palavras (pares de erro, chaves de busca,
  consultas), itens gerados a partir das falas nem amostras de revisão. Quem quiser
  reproduzir baixa o corpus e roda o pipeline. **As transcrições dos três sistemas
  podem ser pedidas ao autor.**
- **O código que gerou as transcrições do Whisper large-v3 não faz parte deste
  repositório.** Os parâmetros ficaram gravados em cada registro das transcrições e
  no pré-registro: `faster-whisper`, modelo `large-v3`, `language="pt"`,
  `task="transcribe"`, `beam_size=5`, `temperature=0.0`,
  `condition_on_previous_text=False`, `vad_filter=False`, GPU NVIDIA L4 no Modal.
  O tipo de computação (`compute_type`) não foi registrado. Os outros dois sistemas
  têm o runner aqui (`scripts/19`, `scripts/20`).
- **Documentos de trabalho.** Os pré-registros citam um plano de execução, o
  backlog e o relatório de progresso do projeto, além do código de decisão "D8"
  (verificação de contaminação do ASR). Esses documentos são internos e não fazem
  parte desta versão. Os pré-registros são publicados sem alteração, para que o
  SHA-256 deles continue conferível (ver [Pré-registros](#pré-registros)).
- **O instrumento de compreensão.** O trabalho começou com uma tarefa de múltipla
  escolha sobre o conteúdo das falas, descontinuada porque os itens podiam ser
  respondidos sem ouvir o áudio (Apêndice A do TCC). O código está aqui
  (`scripts/03`–`05`, `13`, `14`, `src/nefair/items/`, `src/nefair/run/`), mas os
  itens e as saídas dele não.

## Ambiente

O projeto usa [uv](https://docs.astral.sh/uv/) e Python ≥ 3.11. As versões ficam
fixadas no `uv.lock`.

```bash
uv sync --frozen                 # cria .venv com runtime + dev
uv run pytest -q                 # offline, sem credencial: 585 passam, 3 pulados
uv run ruff check .
```

Dois dos testes pulados exercitam o CTC e pedem `torch` e `transformers`, do extra
`local` (o mesmo de que o `scripts/19` precisa para o teste de fumaça na CPU):

```bash
uv sync --frozen --extra local   # + torch e transformers (pesado)
uv run pytest -q                 # 587 passam, 1 pulado (o que exige rede e HF_TOKEN)
```

A suíte roda sem rede e sem nenhuma chave: todo provedor externo fica atrás de um
`Protocol` (`src/nefair/models/base.py`) com uma implementação falsa determinística.

## Credenciais e custos

Copie `.env.example` para `.env` e preencha só o que for usar. O `.env` nunca vai
para o git.

| credencial | para quê | custo / exigência |
|---|---|---|
| `HF_TOKEN` | ler o corpus (metadados e áudio) | gratuito; exige aceitar os termos do dataset no Hugging Face |
| Modal (`~/.modal.toml`, `uv run --with modal==1.6.2 modal token new`) | transcrever com o `bp400-xlsr` (`scripts/19`) | GPU NVIDIA L4; ~US$ 1–3 segundo o pré-registro |
| `AZURE_SPEECH_*`, `AZURE_BLOB_CONTAINER_URL`, `AZURE_SAS_*` | transcrever com o Azure AI Speech em lote (`scripts/20`) | recurso de fala S0 em `brazilsouth` e uma conta de armazenamento; US$ 0,18 por hora de áudio, ~US$ 3,13 a execução principal (17,4 h) e ~US$ 0,79 as duas reexecuções de determinismo |
| `ANTHROPIC_API_KEY` | recuperar a escolaridade da narrativa (`scripts/15`) e gerar itens do instrumento de compreensão | pago; dispensável para reproduzir os resultados, porque a variável codificada está versionada |
| `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `QWEN_API_KEY` | só o instrumento de compreensão | pago; dispensável |

## O corpus

- Dataset: [`nilc-nlp/CORAA-MUPE-ASR`](https://huggingface.co/datasets/nilc-nlp/CORAA-MUPE-ASR).
  Aceite os termos na página do dataset e gere um token de leitura.
- Revisão usada: `d3d5f9c699bd619f9e1c45681cabf214d1b080e1`, fixada em
  `configs/corpus_audit.yaml`.
- Os scripts leem só as colunas de metadados, por intervalos de bytes, sem baixar o
  áudio. O áudio das 1.602 janelas do estudo (~1,9 GB) é baixado à parte pelo
  `scripts/02`.

## Passo a passo

Tudo roda da raiz do repositório. Os scripts que aceitam `--system` rodam uma vez
por sistema: `large_v3` (default, saídas em `outputs/`), `bp400_xlsr` e `azure`
(saídas em `outputs/sistemas/<sistema>/`). Os números das tabelas são os do TCC,
na ordem de `capitulos/principal.tex` e `capitulos/apendice.tex`. O rótulo LaTeX
vem ao lado.

| # | comando | saída versionada | no TCC |
|---|---|---|---|
| 1 | `uv run scripts/run_corpus_audit.py --config configs/corpus_audit.yaml` | `corpus_audit_report.md` e os CSVs de contagem | Tabelas 1–4 (`corpus_filtragem`, `corpus_composicao_regional`, `corpus_estados_ne`, `corpus_idade_regiao`) |
| 2 | `uv run scripts/00_metadata_cache.py --config configs/corpus_audit.yaml` | nenhuma (caches em `outputs/asr/`, ignorados) | insumo dos scripts 08, 09, 15, 16, 17 e 18 |
| 3 | `uv run scripts/01_build_windows.py --config configs/windows.yaml`, depois `uv run scripts/29_falantes_abaixo_da_meta.py` (perfil descritivo dos falantes com menos de dez janelas; lê as janelas e o cache do passo 2) | `windows_report.md` (as janelas, com o texto de referência, ficam em `outputs/windows.parquet`, ignorado); `falantes_abaixo_da_meta_v1.{json,csv}` | Tabelas 5 e 8 (`elegibilidade_falantes`, `elegibilidade_segmentos`); números da subseção “Assimetrias regionais das janelas” (`subsec:assimetrias`) |
| 4 | `uv run scripts/eligible_gender.py --config configs/corpus_audit.yaml` | `gender_eligible_by_region.csv` | Tabela 7 (`elegiveis_genero`) |
| 5 | `uv run scripts/02_fetch_audio.py --config configs/windows.yaml` | nenhuma (áudio em `outputs/audio/`, ignorado) | — |
| 6 | transcrições: Whisper `large-v3` (runner fora deste repositório, ver acima); `scripts/19_transcribe_ctc_modal.py` (Modal); `scripts/20_transcribe_azure.py` (`models`, `upload`, `submit`, `status`, `fetch`) | nenhuma (`outputs/asr/*.jsonl`, ignorado). As do `large-v3` têm de estar em `outputs/asr/transcricoes_informante_largev3.jsonl` (e `_det1`, `_det2`), uma linha JSON `{"window_id", "text"}` por janela | Tabela 11 (`sistemas_asr`); `outputs/sistemas/azure/modelo_fixado.json` e `modelos_base_ptbr.json` são a escolha do modelo do Azure |
| 7 | `uv run scripts/23_sanity_gate.py --config configs/analysis.yaml --system {bp400_xlsr,azure}` | `sistemas/*/portao_*.json` | Tabela 12 (`portao_sanidade`) |
| 8 | `uv run scripts/21_determinism.py --system {large_v3,bp400_xlsr,azure}` | `determinismo_*.json` | Tabela 13 (`determinismo`) |
| 9 | `uv run scripts/08_wer_regional.py --config configs/analysis.yaml --system …` | `wer_regional_v1.json`, `wer_por_falante_v1.csv`, `wer_por_estado_v1.csv` | Tabelas 15, 16, 18, 24, 26, 27, 28 |
| 10 | `uv run scripts/09_error_pairs.py --config configs/analysis.yaml --system …`, depois `uv run scripts/28_substituicao_categoria_ic.py --config configs/analysis.yaml --system large_v3` (só no `large_v3`; usa a classificação do 09 e refaz as mesmas reamostras de falantes do 08) | `error_pairs_v1.json`; `substituicao_categoria_ic_v1.json` (intervalos por categoria) | Tabela 29 (`substituicao_lacuna_categoria`) |
| 11 | `uv run scripts/10_robustness.py --config configs/analysis.yaml` | `leave_one_out_v1.{json,csv}` | Tabela 25 (`loo`) |
| 12 | `uv run scripts/12_content_divergence.py --config configs/analysis.yaml` | `content_divergence_v1.{json,csv}` | Tabela 30 (`divergencia_conteudo`) |
| 13 | `uv run scripts/11_retrieval_keys.py --config configs/analysis.yaml --system …` | `retrieval_keys_v1.{json,csv}`, `retrieval_keys_por_janela_v1.{csv,meta.json}` | Tabelas 33–36 (`chaves`, `chaves_perdas_janela`, `chaves_falso_positivo`, `chaves_sensibilidade`) |
| 14 | `uv run scripts/16_education_control.py --config configs/analysis.yaml --system … --validation outputs/escolaridade_codificada_validacao_v1.csv --application outputs/escolaridade_codificada_aplicacao_v1.csv` | `education_control.json`, `education_control_por_falante.csv` | Tabelas 39 e 40 (`escolaridade_lacuna`, `escolaridade_estratos`) |
| 15 | `uv run scripts/17_insertion_sample.py --config configs/analysis.yaml --no-audio`, depois `uv run scripts/18_insertion_review.py --config configs/analysis.yaml`. O 17 lê a duração dos WAVs do passo 5; `--no-audio` só dispensa os recortes de áudio (que exigem `ffmpeg`) | nenhuma: a amostra e a revisão trazem palavras do corpus e ficam ignoradas. Os rótulos da revisão cega estão em `insertion_labels_v1.json` | Tabelas 19, 31 e 32 (`wer_sem_insercao`, `revisao_cega`, `borda_segmento`): compare com o TCC |
| 16 | `uv run scripts/22_cross_system.py --config configs/analysis.yaml` (depois dos passos 9, 13, 14 e 15 nos três sistemas) | `cross_system_v1.{json,csv}` | Tabelas 20–23 (`familias_lacuna`, `familias_razao`, `familias_escolaridade`, `familias_pareado`) |
| 17 | `uv run --with matplotlib==3.9.2 scripts/24_figura_familias.py` | `figuras/familias_asr_razao.{pdf,png}` | figura não incluída no texto final |
| 18 | `uv run scripts/25_search_queries.py --config configs/analysis.yaml` | `busca_consultas_v1.meta.json` (as consultas ficam em `busca_consultas_v1.parquet`, ignorado) | — |
| 19 | `uv run scripts/26_search_eval.py --config configs/analysis.yaml --system …` | `busca_v1.json`, `busca_portao_v1.json`, `busca_por_falante_v1.csv` | — |
| 20 | `uv run scripts/27_search_cross_system.py --config configs/analysis.yaml` | `busca_cross_system_v1.{json,csv}` | Tabelas 37 e 38 (`busca_primarios`, `busca_secundarios`) |

Casos à parte:

- **Escolaridade (Tabela 9, `escolaridade_validacao`).** A variável foi recuperada
  da narrativa por um LLM (`scripts/15_recover_schooling.py`, modelo
  `claude-opus-5-5`, protocolo em `configs/schooling.yaml` e
  `src/nefair/corpus/schooling.py`). O veredito do portão de validação está em
  `outputs/schooling_gate.json`. O nível codificado de cada falante está em
  `outputs/escolaridade_codificada_{validacao,aplicacao}_v1.csv`, sem as frases das
  entrevistas que o justificam. Rodar o 15 de novo exige a chave da Anthropic, e o
  resultado depende de o modelo continuar disponível.
- **Rótulos da revisão cega das inserções.** `outputs/insertion_labels_v1.json`
  traz só o identificador de cada item amostrado (`<janela>:h<posição>`), a
  categoria atribuída e se o rótulo foi dado às cegas. As notas livres do revisor
  foram retiradas, porque citavam palavras das falas. O script 18 usa só esses três
  campos.
- **Sem script versionado:** a Tabela 6 (`elegiveis_idade`, idade dos falantes
  elegíveis) e a Tabela 10 (`varredura_tolerancia`, cujos números estão em
  `outputs/gap_tolerance_sweep.csv`, uma execução do janelamento para cada valor de
  `gap_tolerance_s`).
- **Tabelas qualitativas:** 14 (`normalizacao`, regras do normalizador
  `src/nefair/metrics/normalize.py`), 17 (`categorias_substituicao`) e a Figura 1
  (`fig:pipeline`).
- **Instrumento de compreensão (Apêndice A, Tabelas 41 e 42):** exige chamadas
  pagas a LLM e os itens, que não estão aqui. Não é reproduzível só com este
  repositório.

## O que é determinístico, e o que não é

- **Determinístico.** Janelamento, normalização, WER, pares de erro, chaves de
  busca, busca BM25 e bootstrap. Com as mesmas transcrições, duas execuções geram
  os mesmos bytes.
- **Bootstrap.** 5.000 reamostras com semente 20261026, no nível do falante,
  estratificado por região, intervalo percentílico de 95%, taxas agregadas como
  soma de erros sobre soma de palavras (bloco `wer_bootstrap` de
  `configs/analysis.yaml`).
- **Decodificação.**
  - Whisper `large-v3`: os parâmetros listados acima.
  - `bp400-xlsr`: revisão `22bd0ba76c39569ce00a2133870d641d367fbee9`, pesos
    conferidos por sha256, decodificação CTC gulosa (argmax) sem modelo de
    linguagem, float32, lote 1 (`scripts/19`).
  - Azure: transcrição em lote, API `2025-10-15`, modelo base `pt-BR`
    `20250815`, campo `lexical`, `punctuationMode: None`,
    `profanityFilterMode: None` (`scripts/20`,
    `outputs/sistemas/azure/modelo_fixado.json`).
- **Repetibilidade medida.** Três execuções das 200 primeiras janelas por sistema.
  As 600 transcrições comparadas são idênticas em texto nos três sistemas. Os
  arquivos das duas reexecuções (`_det1`, `_det2`) são idênticos byte a byte só no
  `large-v3` (`determinismo_*.json`).
- **O que depende de serviço externo.** A transcrição do Azure só se repete
  enquanto o modelo base `20250815` estiver disponível no serviço. A data de
  descontinuação da transcrição informada pela Azure é 2027-10-15
  (`modelo_fixado.json`). Depois disso, a regra de escolha do pré-registro (§9)
  apontará outro modelo, e os números do Azure não serão mais reproduzíveis à
  risca. O mesmo vale para o LLM usado na escolaridade.

## Pré-registros

Os dois arquivos em `docs/` são cópias, byte a byte, dos que foram versionados no
repositório de trabalho do projeto. Cada um tem um único commit lá.

| arquivo | o que fixou | data e commit (repositório privado) | SHA-256 |
|---|---|---|---|
| `docs/preregistro_familias_asr.md` | Os dois sistemas a acrescentar ao `large-v3` e as versões deles. O mesmo instrumento para os três (janelas, referência, normalizador, bootstrap). Os desfechos primários (substituição, chaves de busca, chaves com escolaridade controlada), em pp e em razão NE/SE. O critério de replicação e a leitura de cada padrão de resultado. As regras de falha e de determinismo. O portão de sanidade do `bp400` e a regra de escolha do modelo do Azure. | 2026-11-06 17:10 (−03:00), commit `96a8e9f` | `f1a7017276480919ce44e39d894e8c55837938267c9fa3ee723261460d3bfb17` |
| `docs/preregistro_busca.md` | O experimento de busca: o documento (a janela), as consultas construídas só da referência, o motor BM25 e seus parâmetros, o desfecho primário P1 (janela relevante fora dos 10 primeiros) e P2 (com a escolaridade controlada), os secundários S1–S7, o portão e a leitura de cada padrão. | 2026-11-26 16:26 (−03:00), commit `b35c55d` (o mesmo commit traz `configs/search.yaml`) | `80df3507d589dd6336738d15af26e1b8a3a00e2b52646a2869864d06832a60ba` |

Para conferir: `shasum -a 256 docs/preregistro_*.md`.

**Sobre as datas.** O histórico deste repositório público é novo: começa num único
commit e não carrega as datas do trabalho. As datas e os hashes acima vêm do
repositório privado onde o trabalho foi feito, que não foi aberto porque o
histórico dele contém texto do corpus. No mesmo repositório, as primeiras
transcrições do `bp400-xlsr` e do Azure foram versionadas depois do primeiro
pré-registro (commits `a14f286`, 2026-11-06 17:56, e `a1a8db0`, 2026-11-07), e o
resultado da busca, depois do segundo (`09bf5ca`, 2026-11-26 16:44). **O
repositório privado fica disponível para conferência, mediante pedido ao autor.**

## Licença

- Código (`src/`, `scripts/`, `tests/`, `configs/`): [MIT](LICENSE).
- Pré-registros, este README e os resultados agregados em `outputs/`:
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt-br).
- O corpus CORAA-MUPE-ASR **não** está incluído e segue os termos dele.

## Como citar

```bibtex
@misc{butcher2026viesregional,
  author       = {Butcher, Lucas Rabay},
  title        = {Viés regional em modelos de reconhecimento automático de fala:
                  uma auditoria {Nordeste--Sudeste} de três famílias de {ASR}
                  para o português brasileiro},
  howpublished = {Trabalho de Conclusão de Curso (Bacharelado em Ciência de Dados
                  para Negócios), Universidade Federal da Paraíba},
  address      = {João Pessoa},
  year         = {2026},
  note         = {Código: https://github.com/lucasrabay/nefair-publico}
}
```
