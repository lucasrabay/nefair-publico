# Pré-registro — duas famílias de ASR a mais (`bp400-xlsr` e Azure)

**Data:** 2026-11-06. Escrito e commitado **antes** de qualquer transcrição dos
sistemas novos. Quando este arquivo foi escrito, não existia nenhum número desses
sistemas, regional ou agregado.

**Plano de execução:** `~/.claude/plans/yes-you-should-plan-binary-starfish.md`
(aprovado pelo autor em 06/11). Este arquivo fixa o que se mede e como se lê; o
plano fixa a engenharia.

---

## 1. Por que

Todo resultado do trabalho vem hoje da família Whisper (`large-v3`; o `whisper-1`
replicou a direção). E a referência do MuPe nasceu de WhisperX com `large-v2`
(`leal2025` §3.3), o que dá vantagem embutida à família.

A revisão cega das inserções (06/11) deixou o WER total frágil: no pior caso, sem
inserções, +1,07 pp [−0,26; +2,35]. A espinha do argumento passou a ser a
**substituição** e as **chaves de busca**.

A pergunta deste pré-registro: **a disparidade nas palavras trocadas e nas chaves
de busca aparece em sistemas de outra arquitetura e de outro fornecedor?**

## 2. Sistemas

| chave | sistema | arquitetura | versão fixada | onde roda |
|---|---|---|---|---|
| `large_v3` | `faster-whisper` large-v3, beam 5, temperatura 0 | seq2seq autorregressivo | já medido; transcrições commitadas | Modal, L4 |
| `bp400_xlsr` | `lgris/bp400-xlsr` | CTC puro (`Wav2Vec2ForCTC`), decodificação gulosa, **sem modelo de linguagem**, fp32, lote 1 | revisão `22bd0ba76c39569ce00a2133870d641d367fbee9`; pesos `pytorch_model.bin` sha256 `2550cec335f429cc025cb0722bf577a2fd78cdbe95fd5570bb3cfd010e93898d` | Modal, L4 (driver 610.57.04, sondado em 06/11); torch 2.14.0+cu130, cuDNN 9.24, transformers 5.17.0, modal 1.6.2 |
| `azure` | Azure AI Speech, transcrição em lote, `pt-BR` | comercial, não documentada | modelo base fixado pela regra da §9, commitado antes da submissão; API `2025-10-15` | `brazilsouth` |

**Saída usada de cada sistema.** `large_v3`: o texto como já está commitado.
`bp400_xlsr`: a saída do decodificador CTC (minúsculas, sem pontuação, sem
dígitos; o vocabulário do modelo tem 44 símbolos). `azure`: o campo `lexical`
("the actual words recognized"), com `punctuationMode: None` e
`profanityFilterMode: None`.

**Treino e contaminação (D8).** O `bp400-xlsr` foi treinado em sete corpora
brasileiros nomeados no card (CETUC, Common Voice, LaPS BM, MLS, Multilingual
TEDx-pt, SID, VoxForge; 437,2 h), nenhum deles MuPe ou CORAA. O repositório do
modelo não tem arquivo de LM; o LM 4-grama que o card menciona é externo e **não**
é usado. Os dados de treino do Azure não são documentados: a contaminação não é
verificável e isso entra como limitação declarada.

## 3. O mesmo instrumento para os três

- As mesmas 1.602 janelas, a mesma referência (`normalized_text`), o normalizador
  `v1` e o mesmo bootstrap: 5.000 reamostras, semente 20261026, estratificado por
  região, falante como unidade.
- O conjunto de chaves de busca é construído **só da referência** (q = 0,25, com a
  guarda de classe fechada). É idêntico entre sistemas, e o script de comparação
  verifica isso.
- **Assimetria declarada:** o normalizador `v1` reescreve números e símbolos que o
  Whisper escreve com algarismos; o `lexical` do Azure e a saída do CTC já vêm por
  extenso. Isso muda o nível absoluto entre sistemas, não a comparação NE×SE
  dentro de cada um.

## 4. Desfechos

**Primários, por sistema (lacuna NE − SE):**

1. **substituição**, S/N, todas as palavras;
2. **chaves de busca**, (S+D)/N nas chaves, linha principal do `scripts/11`;
3. **chaves de busca com escolaridade controlada** (`scripts/16`), por sistema,
   sem pareamento entre sistemas.

**Duas escalas, ambas primárias:** pontos percentuais e a **razão NE/SE** (em
escala log, das mesmas reamostras). A razão é necessária porque o `bp400` deve
errar cerca de 3× mais que o `large-v3`, o que infla mecanicamente uma lacuna em
pp. E uma vantagem uniforme do Whisper na referência se cancela na razão, não em
pp.

**Reportado primeiro, como planejado desde o início:** o WER total e, logo em
seguida, o pior caso sem inserções.

**Secundários:** a diferença pareada sistema − `large_v3` da lacuna (pp e razão),
nas janelas comuns e com as mesmas reamostras. Descritivos: I, D e MER.

## 5. Critério de replicação

Por sistema e por desfecho primário:

| resultado | definição |
|---|---|
| **replica** | mesmo sinal (NE pior) e IC 95% exclui zero |
| **consistente** | mesmo sinal, IC inclui zero |
| **não replica** | lacuna ≤ 0 |

Com 33 falantes do NE, o IC de cada sistema isolado é largo. A evidência principal
é **a mesma direção nos três sistemas**.

**Efeito teto.** Um CTC sem LM erra muita palavra rara nas duas regiões, o que
pode comprimir a razão nas chaves para perto de 1. Se a substituição replicar no
`bp400` e as chaves saírem só "consistentes", isso não será lido como ausência de
disparidade nas chaves.

## 6. O que cada padrão significa para a afirmação (fixado antes)

| padrão | leitura |
|---|---|
| os três replicam ou são consistentes | a disparidade não é do Whisper; a afirmação sobe de "este modelo" para "sistemas de ASR de arquiteturas diferentes, inclusive comercial" |
| a lacuna do Azure é maior que a do `large-v3` (pareado, IC exclui zero) | "o melhor modelo aberto é o piso; o sistema em produção é pior" |
| `bp400` replica, Azure não | a disparidade não depende da referência nascida de Whisper, mas não aparece no produto comercial testado (na linha de Lopes, Andrade & Komati 2021); a afirmação fica nas arquiteturas abertas |
| `bp400` não replica | parte da lacuna do Whisper pode vir da proveniência da referência; a afirmação recua para "a família Whisper", e a ameaça da referência vira resultado |
| nenhum dos dois replica | a disparidade é específica do Whisper; reportado assim |

Todo resultado é reportado, inclusive "a lacuna desaparece".

## 7. Regras de execução

- **A execução principal é a de análise.** Não há melhor-de-N; as reexecuções de
  determinismo só medem ruído.
- Janela que o sistema devolve **sem palavras** → `""` (status `ok_vazio`),
  contada como deleções.
- Janela com **falha** ou ausente → fora do JSONL, registrada num arquivo de
  falhas, reexecutada uma vez. Se falhar de novo, fica excluída e contada. As
  comparações pareadas usam as janelas comuns, e qualquer número do `large-v3`
  recalculado num subconjunto sai rotulado como tal.
- **Determinismo:** as 200 primeiras janelas em ordem, rodadas mais duas vezes em
  contêineres ou jobs separados, como no `large-v3`. No Azure, a segunda
  reexecução é submetida pelo menos 24 h depois da primeira.

## 8. Portão de sanidade do `bp400` (antes de qualquer número por região)

**G1, estrutural, todas as janelas:** 1.602 de 1.602 registros; no máximo 1% vazios;
nenhum `<pad>`, `<s>` ou `</s>` na saída (sinal de decodificação errada) e todo
caractere dentro do vocabulário do modelo; razão entre palavras da hipótese e da
referência, agregada, em [0,75; 1,10]; CUDA disponível e GPU L4 confirmadas.
`<unk>` é símbolo legítimo do vocabulário: é contado e reportado, não reprova (o
normalizador `v1` o remove como marcação, e ele conta como deleção).

**Antes do G1, um teste de fumaça:** as 3 primeiras janelas transcritas na GPU do
Modal e na CPU local, com o mesmo código; os textos devem coincidir. Diferença é
reportada e investigada antes da execução completa.

**G2, âncora:** WER agregado nas 1.602 janelas, **sem quebra por região**, dentro
de **[25%; 50%]**. A âncora é o 38,38% do `leal2025` (Tabela 3) em segmentos de ~4 s
com a normalização deles. Nosso protocolo (janelas de ~39 s, normalizador mais
forte) leva o Whisper a 10–12% contra 16–18% do afinado em segmentos; o CTC ganha
menos com contexto, daí o piso em ~0,65×. Entradas mais longas que as de treino e
as junções entre segmentos justificam o teto em ~1,3×. O WER do split `test` sai
só como descritivo.

**Se o portão falhar:** parar. Corrigir só bugs destas classes: taxa de amostragem
ou leitura do áudio; normalização das features; dtype ou TF32; decodificação do
tokenizador; revisão errada do modelo. **Nunca** mudar a decodificação (LM, beam,
fatiamento, fp16) para cair na faixa. Sem bug encontrado, o valor fora da faixa é
reportado e a decisão volta ao autor.

**Azure:** G1 sem a verificação de vocabulário.

## 9. Regra de fixação do modelo do Azure

1. Listar os modelos base de `pt-BR` (`GET …/speechtotext/models/base`, filtro
   `locale eq 'pt-BR'`).
2. Excluir modelos Whisper: `displayName` contendo "Whisper" ou
   `supportedOutputFormats` sem `"Lexical"`.
3. Entre os restantes, o de `createdDateTime` mais recente cuja data
   `deprecationDates.transcriptionDateTime` seja posterior à data da execução.
4. Commitar a listagem completa e a escolha **antes** da submissão.

## 10. Fora do escopo

O braço do entrevistador (o áudio dele não está local); o quarto braço
(`Edresson/wav2vec2-large-xlsr-coraa-portuguese`); o experimento de busca, que vem
depois; o `whisper-1`.

## 11. Custos previstos

Azure: ~US$ 3,13 a execução principal (17,4 h a US$ 0,18/h em `brazilsouth`) e
~US$ 0,79 as duas reexecuções de 200 janelas. Modal: ~US$ 1–3.
