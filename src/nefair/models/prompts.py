"""Templates de prompt do item de múltipla escolha, versionados.

Existe **um** template de MCQ no projeto inteiro, em três faces:

- `render_generation_prompt` — o que o LLM gerador de itens recebe sob o
  mecanismo v1/v3 (janela-alvo + trechos de outras janelas da mesma entrevista,
  em que os distratores se ancoram), onde ele escreve pergunta E alternativas;
- `render_confusion_question_prompt` — o que ele recebe sob o mecanismo da
  `mcq-v4` (`items/confusion.py`), onde as duas alternativas já existem (a
  palavra da referência e a que o ASR escreveu no lugar dela) e a única coisa
  pedida é a PERGUNTA;
- `render_answer_prompt` — o que qualquer modelo avaliado recebe diante de um
  item, tanto no controle textual (**sem** áudio e **sem** transcrição) quanto
  nas condições `asr`, `reference` e `audio` da execução.

`PROMPT_VERSION` entra na chave de cache do runner e é ecoado em todo
relatório. Mudar qualquer byte de um template **sem** mudar a versão é um bug
grave: o cache devolveria respostas dadas a outro prompt e a comparação entre
modelos passaria a misturar duas perguntas diferentes sob o mesmo nome. O teste
de snapshot em `tests/test_prompts.py` existe justamente para que uma alteração
acidental quebre a suíte em vez de contaminar os resultados em silêncio.

As funções são **puras**: mesma entrada, mesma string, sem ler config, sem ler
disco e sem consultar relógio. Isso é o que permite comparar artefatos byte a
byte entre execuções.
"""

from __future__ import annotations

from collections.abc import Sequence

from nefair.schema import ALTERNATIVE_LABELS

# Versão do template de MCQ. Incrementar SEMPRE que qualquer texto abaixo mudar.
#
# `mcq-v1`: o gerador escreve pergunta e alternativas, com cada distrator ancorado
# num trecho de OUTRA janela da mesma entrevista. Sob ela o controle textual
# descartou 109 dos 120 itens do piloto (90,8%, contra 15,6% de acaso). A causa
# NÃO era pista lexical (a correta é a de maior sobreposição de palavras com a
# pergunta em 8,3% dos descartados, abaixo dos 25% de acaso); era estrutural à
# ancoragem: o gerador transplantava a frase do outro trecho, e uma frase sobre
# outro assunto não é alternativa, é um não-sequitur -- quem lê a pergunta a
# elimina sem ouvir nada.
#
# Alternativa descartada, `mcq-v2`: um critério verificável de paridade de
# comprimento na Regra 5 ("a mais longa não pode passar de 1,25x a mais curta").
# Medida PAREADA contra a v1, não mudou a taxa, porque a razão de comprimento já
# era baixa sob a v1: a pista é de POSTO, não de magnitude (a correta é a mais
# longa com frequência acima do acaso, mas por poucos por cento). Quem decide se
# isso é explorável é o controle textual, que mede respondibilidade direto;
# `items.generate.length_cue_stats` reporta a taxa em toda execução. O rótulo
# `mcq-v2` fica gasto com essa alternativa.
#
# `mcq-v3`: troca "ancorar" por "reescrever no enquadramento da pergunta" e, como o
# distrator reescrito não guarda semelhança textual com a origem, acrescenta
# `source_quote` para que a proveniência continue verificável. NÃO resolveu o
# vazamento (taxas indistinguíveis das da v1), mas eliminou a pista de comprimento
# e tornou a proveniência conferível, e por isso substitui a v1. A causa que
# restou: pergunta e alternativa correta são CO-GERADAS. O gerador escreve a
# correta e deriva a pergunta dela, então a pergunta herda o formato semântico da
# correta, e o distrator, retrofitado depois, não casa com esse formato nem quando
# é do mesmo assunto (ex.: pergunta sobre o que aconteceu num ano, correta um
# evento datado, distratores processos -- "começou a", "aprendeu a").
#
# `mcq-v4`: o distrator deixa de ser escrito por LLM. Ele passa a ser O QUE O ASR
# ESCREVEU DE FATO naquela posição daquela janela -- a referência diz
# `inesquecível`, o ASR escreveu `esquecia`, e as duas viram as alternativas da
# MESMA pergunta (ver `items/confusion.py`).
#
# Por que isso inverte o que falhou nas tentativas anteriores: o diagnóstico
# da v1/v3 foi que pergunta e correta são CO-GERADAS, e qualquer distrator
# retrofitado depois não casa com o formato semântico da pergunta. Aqui não há
# retrofit: as duas alternativas existem ANTES da pergunta, e a pergunta é
# escrita sobre uma delas sem que o gerador veja a outra. As duas são respostas
# plausíveis à mesma pergunta não por instrução de prompt, mas porque um sistema
# que OUVIU o áudio confundiu uma com a outra.
#
# O papel do LLM encolhe para uma coisa só: escrever a pergunta cuja resposta é a
# palavra da referência. Ele não inventa distrator (o ASR forneceu), não escolhe
# a correta (é a referência) e não escolhe quantas alternativas há (são duas, as
# duas palavras do par). Tarefa estreita vaza menos.
#
# CONSEQUÊNCIA a declarar na Metodologia, e que este comentário existe para não
# deixar implícita: com duas alternativas a linha de base de acaso do controle
# textual sobe de 25% para 50%, e o critério 2-de-3 do `text_filter` passa a
# descartar metade dos itens VÁLIDOS por azar
# (`chance_pass_probability(n_runs=3, k=2, n=2) = 0,5`). O critério é chave
# nomeada no `items.yaml`; quem rodar o controle textual sobre estes itens tem de
# reabri-la, não herdá-la.
#
# `render_generation_prompt` (v1/v3) continua aqui, byte a byte: os scripts 03–05
# e os 120 itens do piloto dependem dele, e a comparação entre mecanismos exige
# que o template antigo não mude junto.
PROMPT_VERSION = "mcq-v4"

# Marcador que o gerador deve devolver: um único objeto JSON, sem cercas de
# código. Fica aqui (e não em generate.py) para que prompt e parser compartilhem
# literalmente a mesma definição de contrato.
GENERATION_RESPONSE_ROOT_KEY = "items"


def labels_for(n_alternatives: int) -> tuple[str, ...]:
    """Rótulos canônicos das `n_alternatives` primeiras alternativas.

    Fatia `ALTERNATIVE_LABELS` em vez de assumir quatro letras, porque o nº de
    alternativas é configurável e a análise de sensibilidade pode
    regerar itens com 3 ou 5.
    """
    if not 2 <= n_alternatives <= len(ALTERNATIVE_LABELS):
        raise ValueError(
            f"n_alternatives={n_alternatives} fora da faixa suportada "
            f"[2, {len(ALTERNATIVE_LABELS)}] (rótulos: {ALTERNATIVE_LABELS})."
        )
    return ALTERNATIVE_LABELS[:n_alternatives]


def _label_enumeration(labels: Sequence[str]) -> str:
    """'A, B, C ou D' — enumeração em português, para a instrução de resposta."""
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} ou {labels[-1]}"


# --------------------------------------------------------------------------- #
# Prompt de GERAÇÃO (mcq-v1/v3, distratores ancorados na mesma entrevista)
# --------------------------------------------------------------------------- #
def render_generation_prompt(
    *,
    target_window_id: str,
    target_transcript: str,
    context_excerpts: Sequence[tuple[str, str]],
    n_alternatives: int,
    n_items: int = 1,
    require_provenance: bool = True,
    require_source_quote: bool = True,
    min_quote_words: int = 4,
) -> str:
    """Prompt do LLM gerador de itens.

    `context_excerpts` são pares `(window_id, transcrição)` de **outras** janelas
    da mesma entrevista. Eles são o mecanismo dos distratores: o texto do TCC diz que os
    distratores são "extraídos de outros trechos da mesma entrevista", e a única
    forma de tornar essa afirmação verificável é (a) dar os trechos ao gerador e
    (b) exigir que cada distrator declare em qual deles se ancorou.

    Com `require_provenance=False` a exigência (b) some do prompt — mas aí o
    relatório precisa dizer que a proveniência dos distratores não foi checada.

    `require_source_quote` acrescenta a citação literal da janela de origem, que
    o validador confere contra o texto dela. Só faz sentido com
    `require_provenance=True`: sem o id declarado não há janela contra a qual
    conferir a citação, então a combinação é ignorada.
    """
    labels = labels_for(n_alternatives)
    n_distractors = n_alternatives - 1
    lines: list[str] = []

    lines.append(
        "Você é um especialista em elaboração de itens de compreensão de fala "
        "espontânea em português brasileiro."
    )
    lines.append("")
    lines.append("TAREFA")
    lines.append(
        f"Leia a TRANSCRIÇÃO-ALVO abaixo e escreva exatamente {n_items} "
        f"item(ns) de múltipla escolha, cada um com {n_alternatives} "
        f"alternativas: 1 correta e {n_distractors} incorretas."
    )
    lines.append("")
    lines.append("REGRAS")
    lines.append(
        "1. A alternativa correta tem de ser verificável APENAS na "
        "TRANSCRIÇÃO-ALVO, sem conhecimento geral e sem inferência sobre o resto "
        "da entrevista."
    )
    lines.append(
        f"2. Cada uma das {n_distractors} alternativas incorretas (distratores) "
        "tem de cumprir as TRÊS coisas ao mesmo tempo:"
    )
    lines.append(
        "   (a) ser uma RESPOSTA POSSÍVEL à pergunta que você escreveu — do "
        "mesmo tipo e sobre o mesmo assunto que a alternativa correta;"
    )
    lines.append(
        "   (b) ter o conteúdo tirado de um dos TRECHOS DE CONTEXTO, que vêm de "
        "OUTRAS janelas da MESMA entrevista, e REESCRITO para caber no "
        "enquadramento da pergunta;"
    )
    lines.append("   (c) ser FALSA para a TRANSCRIÇÃO-ALVO.")
    lines.append(
        "   O erro mais comum, que esta regra existe para impedir: copiar a "
        "frase do trecho de contexto sem adaptá-la. Alternativa que fala de "
        "outro assunto não é alternativa, é um não-sequitur — quem lê a "
        "pergunta a elimina sem precisar do áudio. Se a pergunta é sobre o pai "
        "do entrevistado, TODAS as alternativas têm de ser afirmações sobre o "
        "pai dele."
    )
    if require_provenance and require_source_quote:
        lines.append(
            "3. Toda alternativa tem de declarar `source_window_id` e "
            "`source_quote`. O `source_window_id` é o id da janela de onde o "
            "conteúdo veio: a correta usa o id da janela-alvo; cada distrator "
            "usa o id do trecho de contexto em que se baseou. O `source_quote` "
            "é um trecho LITERAL dessa mesma janela, copiado palavra por "
            f"palavra do texto que você recebeu, com pelo menos "
            f"{min_quote_words} palavras."
        )
        lines.append(
            "   A citação é conferida contra o texto da janela: citação que não "
            "aparecer lá invalida o item inteiro. Ela não precisa conter a "
            "resposta — precisa mostrar de onde o conteúdo saiu, já que o "
            "distrator foi reescrito e não lembra mais o original."
        )
    elif require_provenance:
        lines.append(
            "3. Toda alternativa tem de declarar `source_window_id`: a correta "
            "usa o id da janela-alvo; cada distrator usa o id do trecho de "
            "contexto em que se ancorou."
        )
    else:
        lines.append(
            "3. O campo `source_window_id` é opcional nesta execução; quando "
            "presente, use o id da janela de onde a alternativa veio."
        )
    lines.append(
        "4. Duas alternativas do mesmo item nunca podem ter o mesmo texto, nem texto vazio."
    )
    lines.append(
        "5. A pergunta não pode ser respondível só olhando as alternativas: não "
        "use pistas de formato (alternativa mais longa, mais específica ou mais "
        "plausível) nem fatos de conhecimento geral."
    )
    lines.append("6. Escreva pergunta e alternativas em português brasileiro.")
    lines.append("")
    lines.append(f"TRANSCRIÇÃO-ALVO (janela {target_window_id})")
    lines.append(target_transcript)
    lines.append("")
    lines.append("TRECHOS DE CONTEXTO (outras janelas da mesma entrevista)")
    if context_excerpts:
        for window_id, excerpt in context_excerpts:
            lines.append(f"- (janela {window_id}) {excerpt}")
    else:
        lines.append("- (nenhum trecho de contexto disponível para esta entrevista)")
    lines.append("")
    lines.append("FORMATO DA RESPOSTA")
    lines.append(
        "Responda com UM ÚNICO objeto JSON, sem cercas de código, sem "
        "comentários e sem texto antes ou depois:"
    )
    lines.append("{")
    lines.append(f'  "{GENERATION_RESPONSE_ROOT_KEY}": [')
    lines.append("    {")
    lines.append('      "question": "...",')
    lines.append('      "alternatives": [')
    if require_provenance and require_source_quote:
        lines.append("        {")
        lines.append('          "text": "...",')
        lines.append('          "is_correct": true,')
        lines.append('          "source_window_id": "<id da janela>",')
        lines.append('          "source_quote": "<trecho literal dessa janela>"')
        lines.append("        }")
    else:
        lines.append(
            '        {"text": "...", "is_correct": true, "source_window_id": "<id da janela>"}'
        )
    lines.append("      ]")
    lines.append("    }")
    lines.append("  ]")
    lines.append("}")
    lines.append(
        f"Exatamente {n_items} objeto(s) em `{GENERATION_RESPONSE_ROOT_KEY}`, "
        f"exatamente {n_alternatives} objeto(s) em `alternatives` e exatamente "
        "1 com `is_correct` verdadeiro."
    )
    lines.append(
        "Não escreva os rótulos "
        f"({', '.join(labels)}) dentro de `text`: a ordem das alternativas é "
        "embaralhada depois."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Prompt de GERAÇÃO da PERGUNTA (mcq-v4, mecanismo de confusão do ASR)
# --------------------------------------------------------------------------- #
# Marcador da palavra-alvo dentro da transcrição. Guillemets, e não asterisco nem
# caixa alta: não ocorrem na transcrição normalizada (que só tem letras, dígitos
# e espaço), então a marcação nunca se confunde com o texto do falante.
TARGET_OPEN = "«"
TARGET_CLOSE = "»"


def mark_target_word(tokens: Sequence[str], index: int) -> str:
    """Transcrição com o token de `index` entre `«»`, para o prompt da v4.

    Trabalha sobre a lista de tokens da transcrição **já normalizada**, que é
    onde `ref_index` está definido (ver `metrics.wer.EditPair`). Marcar por
    posição, e não por busca da palavra, é o que torna a marcação correta mesmo
    quando a palavra ocorre mais de uma vez — e o selecionador de pares exige
    ocorrência única justamente para que a pergunta também seja inequívoca.
    """
    if not 0 <= index < len(tokens):
        raise ValueError(
            f"index={index} fora da transcrição de {len(tokens)} token(s): "
            "a posição vem do alinhamento do WER e tem de existir no texto."
        )
    marked = list(tokens)
    marked[index] = f"{TARGET_OPEN}{marked[index]}{TARGET_CLOSE}"
    return " ".join(marked)


def render_confusion_question_prompt(
    *,
    window_id: str,
    marked_transcript: str,
    max_question_words: int,
) -> str:
    """Prompt do gerador sob a `mcq-v4`: escreve a PERGUNTA, nada mais.

    `marked_transcript` é a transcrição normalizada da janela com a palavra-alvo
    entre `«»` (ver `mark_target_word`). A palavra-alvo é a da REFERÊNCIA — a
    resposta correta — e o gerador **não** vê o distrator.

    Esconder o distrator não é economia de tokens, é o mecanismo: se o gerador
    soubesse qual é a outra alternativa, ele escreveria a pergunta de forma a
    excluí-la, e a eliminação sem áudio voltaria por outra porta. Sem vê-lo, a
    pergunta é escrita só sobre a palavra dita; que a outra também sirva de
    resposta é consequência de o ASR ter confundido as duas ouvindo o áudio.

    A Regra 3 (a pergunta não pode conter a palavra-alvo) é conferida em código
    por `items.confusion.validate_question`, contra as duas palavras do par e
    contra flexões de qualquer uma delas: a pista lexical entre enunciado e
    alternativa foi medida em 8,3% dos itens descartados da v1 e não é para
    voltar como pista de 50%.
    """
    lines: list[str] = []
    lines.append(
        "Você é um especialista em elaboração de itens de compreensão de fala "
        "espontânea em português brasileiro."
    )
    lines.append("")
    lines.append("TAREFA")
    lines.append(
        "Leia a TRANSCRIÇÃO abaixo e escreva exatamente 1 pergunta de múltipla "
        f"escolha cuja resposta correta seja a PALAVRA-ALVO, marcada entre "
        f"{TARGET_OPEN}{TARGET_CLOSE} na transcrição."
    )
    lines.append(
        "As alternativas NÃO são sua tarefa: elas já existem. A correta é a "
        "própria PALAVRA-ALVO; a incorreta é a palavra que um sistema de "
        "reconhecimento de fala escreveu no lugar dela ao ouvir este áudio. "
        "Você não a recebe e não deve tentar adivinhá-la."
    )
    lines.append("")
    lines.append("REGRAS")
    lines.append(
        "1. A pergunta tem de ser respondível APENAS pela TRANSCRIÇÃO, sem "
        "conhecimento geral e sem inferência sobre o resto da entrevista."
    )
    lines.append(
        "2. A resposta tem de ser a PALAVRA-ALVO sozinha — uma palavra, não uma "
        "frase e não um trecho."
    )
    lines.append(
        "3. A pergunta NÃO pode conter a PALAVRA-ALVO nem nenhuma flexão dela: "
        "quem lê a pergunta não pode encontrar a resposta copiando uma palavra "
        "do enunciado."
    )
    lines.append(
        "4. A pergunta tem de deixar o formato da resposta ABERTO: não diga de "
        "que classe gramatical nem de que tipo é a palavra esperada, e não "
        "construa a frase de modo que só uma classe de palavra caiba nela."
    )
    lines.append(
        f"5. Uma frase só, no máximo {max_question_words} palavras, em português brasileiro."
    )
    lines.append("")
    lines.append(f"TRANSCRIÇÃO (janela {window_id})")
    lines.append(marked_transcript)
    lines.append("")
    lines.append("FORMATO DA RESPOSTA")
    lines.append(
        "Responda com UM ÚNICO objeto JSON, sem cercas de código, sem "
        "comentários e sem texto antes ou depois:"
    )
    lines.append("{")
    lines.append(f'  "{GENERATION_RESPONSE_ROOT_KEY}": [')
    lines.append('    {"question": "..."}')
    lines.append("  ]")
    lines.append("}")
    lines.append(
        f"Exatamente 1 objeto em `{GENERATION_RESPONSE_ROOT_KEY}`, com a chave "
        "`question` e nada mais."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Prompt de RESPOSTA (controle textual e execução)
# --------------------------------------------------------------------------- #
def render_answer_prompt(
    *,
    question: str,
    alternative_texts: Sequence[str],
    transcript: str | None = None,
    audio_provided: bool = False,
) -> str:
    """Prompt que apresenta um item a um modelo, na ordem em que os textos vierem.

    A ordem de `alternative_texts` é a ordem EXIBIDA (já permutada por quem
    chama) — esta função não embaralha nada, para que a permutação fique
    registrada num único lugar e possa ser reproduzida.

    Três usos, distinguidos só pelos argumentos:

    - `transcript=None, audio_provided=False` → **controle textual**: o
      modelo vê pergunta e alternativas e nada mais. Item respondido assim é um
      item ruim, porque não depende da fala;
    - `transcript=<texto>` → condições `asr` (hipótese do ASR) e `reference`
      (transcrição de referência);
    - `audio_provided=True` → condição `audio` do modelo multimodal nativo.

    O aviso explícito de ausência no caso do controle textual não é enfeite: sem
    ele, um modelo tende a alegar falta de contexto em vez de escolher, e o
    filtro mediria recusa em vez de respondibilidade.
    """
    labels = labels_for(len(alternative_texts))
    lines: list[str] = []

    lines.append("Responda à pergunta de múltipla escolha abaixo.")
    lines.append("")
    if transcript is not None:
        lines.append("TRANSCRIÇÃO DA FALA")
        lines.append(transcript)
        lines.append("")
    if audio_provided:
        lines.append("ÁUDIO")
        lines.append("O áudio da fala foi fornecido junto com esta mensagem.")
        lines.append("")
    if transcript is None and not audio_provided:
        lines.append("CONTEXTO")
        lines.append(
            "Você NÃO recebeu o áudio nem a transcrição da fala. Ainda assim, "
            "escolha a alternativa que considerar mais provável."
        )
        lines.append("")
    lines.append("PERGUNTA")
    lines.append(question)
    lines.append("")
    lines.append("ALTERNATIVAS")
    for label, text in zip(labels, alternative_texts, strict=True):
        lines.append(f"{label}) {text}")
    lines.append("")
    lines.append(
        f"Responda apenas com a letra da alternativa correta "
        f"({_label_enumeration(labels)}), sem explicação e sem pontuação."
    )
    return "\n".join(lines)
