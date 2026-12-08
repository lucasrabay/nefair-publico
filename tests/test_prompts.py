"""Testes dos templates de prompt (geração e resposta) — puros, offline, byte a byte.

`PROMPT_VERSION` entra na chave de cache do runner. Se alguém editar um byte de
um template sem incrementar a versão, o cache devolve respostas dadas a OUTRO
prompt e a comparação entre modelos passa a misturar duas perguntas diferentes
sob o mesmo nome. Os snapshots literais abaixo existem para que essa edição
quebre a suíte em vez de contaminar os resultados em silêncio: o texto esperado
está escrito aqui inteiro, à mão, e não é derivado de nenhuma estrutura de
`prompts.py` — testar o template com as listas do próprio template provaria
apenas que o código concorda consigo mesmo.

Quebrar o snapshot é, portanto, um evento com procedimento: mudar o texto E
incrementar `PROMPT_VERSION` E invalidar o cache. Atualizar só o snapshot é o
erro que este arquivo tenta tornar impossível de cometer distraidamente.

Os três modos de `render_answer_prompt` também são fixados aqui porque eles são
o contraste do controle textual: ele (sem áudio e sem transcrição) só mede
respondibilidade sem fala se avisar explicitamente que a fala não veio — sem o
aviso, o modelo tende a recusar, e o filtro mediria recusa em vez de item ruim.
"""

from __future__ import annotations

import pytest

from nefair.models.prompts import (
    GENERATION_RESPONSE_ROOT_KEY,
    PROMPT_VERSION,
    labels_for,
    mark_target_word,
    render_answer_prompt,
    render_confusion_question_prompt,
    render_generation_prompt,
)
from nefair.schema import ALTERNATIVE_LABELS

# --------------------------------------------------------------------------- #
# Entradas fixas dos snapshots
# --------------------------------------------------------------------------- #
TARGET_WINDOW_ID = "NE_LONG__w03"
TARGET_TRANSCRIPT = "eu fui pra feira de manha e comprei macaxeira"
CONTEXT_EXCERPTS = (
    ("NE_LONG__w01", "ai eu trabalhava na roca com meu pai"),
    ("NE_LONG__w07", "depois a gente mudou pra joao pessoa"),
)
QUESTION = "O que o falante diz que fez de manha?"
ALTERNATIVE_TEXTS = (
    "ele foi a feira de manha",
    "ele trabalhava na roca com o pai",
    "ele mudou pra joao pessoa",
    "ele ficou em casa o dia todo",
)

# Linha literal emitida quando a entrevista não tem outras janelas: o
# prompt precisa DIZER que não há contexto, senão o gerador inventa distratores
# de conhecimento geral e a proveniência vira ficção.
NO_CONTEXT_LINE = "- (nenhum trecho de contexto disponível para esta entrevista)"

RULE_3_WITH_PROVENANCE = (
    "3. Toda alternativa tem de declarar `source_window_id`: a correta usa o id da "
    "janela-alvo; cada distrator usa o id do trecho de contexto em que se ancorou."
)
RULE_3_WITHOUT_PROVENANCE = (
    "3. O campo `source_window_id` é opcional nesta execução; quando presente, use o "
    "id da janela de onde a alternativa veio."
)

# --------------------------------------------------------------------------- #
# Snapshots literais (as quebras de linha são as do template, não as do arquivo:
# cada elemento da tupla é UMA linha do prompt; a concatenação implícita existe
# só para caber em 100 colunas)
# --------------------------------------------------------------------------- #
EXPECTED_GENERATION = "\n".join(
    (
        "Você é um especialista em elaboração de itens de compreensão de fala "
        "espontânea em português brasileiro.",
        "",
        "TAREFA",
        "Leia a TRANSCRIÇÃO-ALVO abaixo e escreva exatamente 1 item(ns) de múltipla "
        "escolha, cada um com 4 alternativas: 1 correta e 3 incorretas.",
        "",
        "REGRAS",
        "1. A alternativa correta tem de ser verificável APENAS na TRANSCRIÇÃO-ALVO, "
        "sem conhecimento geral e sem inferência sobre o resto da entrevista.",
        "2. Cada uma das 3 alternativas incorretas (distratores) tem de cumprir as TRÊS"
        " coisas ao mesmo tempo:",
        "   (a) ser uma RESPOSTA POSSÍVEL à pergunta que você escreveu — do mesmo tipo "
        "e sobre o mesmo assunto que a alternativa correta;",
        "   (b) ter o conteúdo tirado de um dos TRECHOS DE CONTEXTO, que vêm de OUTRAS "
        "janelas da MESMA entrevista, e REESCRITO para caber no enquadramento da "
        "pergunta;",
        "   (c) ser FALSA para a TRANSCRIÇÃO-ALVO.",
        "   O erro mais comum, que esta regra existe para impedir: copiar a frase do "
        "trecho de contexto sem adaptá-la. Alternativa que fala de outro assunto não é "
        "alternativa, é um não-sequitur — quem lê a pergunta a elimina sem precisar do "
        "áudio. Se a pergunta é sobre o pai do entrevistado, TODAS as alternativas têm "
        "de ser afirmações sobre o pai dele.",
        "3. Toda alternativa tem de declarar `source_window_id` e `source_quote`. O "
        "`source_window_id` é o id da janela de onde o conteúdo veio: a correta usa o "
        "id da janela-alvo; cada distrator usa o id do trecho de contexto em que se "
        "baseou. O `source_quote` é um trecho LITERAL dessa mesma janela, copiado "
        "palavra por palavra do texto que você recebeu, com pelo menos 4 palavras.",
        "   A citação é conferida contra o texto da janela: citação que não aparecer lá"
        " invalida o item inteiro. Ela não precisa conter a resposta — precisa mostrar "
        "de onde o conteúdo saiu, já que o distrator foi reescrito e não lembra mais o "
        "original.",
        "4. Duas alternativas do mesmo item nunca podem ter o mesmo texto, nem texto vazio.",
        "5. A pergunta não pode ser respondível só olhando as alternativas: não use "
        "pistas de formato (alternativa mais longa, mais específica ou mais plausível) "
        "nem fatos de conhecimento geral.",
        "6. Escreva pergunta e alternativas em português brasileiro.",
        "",
        "TRANSCRIÇÃO-ALVO (janela NE_LONG__w03)",
        "eu fui pra feira de manha e comprei macaxeira",
        "",
        "TRECHOS DE CONTEXTO (outras janelas da mesma entrevista)",
        "- (janela NE_LONG__w01) ai eu trabalhava na roca com meu pai",
        "- (janela NE_LONG__w07) depois a gente mudou pra joao pessoa",
        "",
        "FORMATO DA RESPOSTA",
        "Responda com UM ÚNICO objeto JSON, sem cercas de código, sem comentários e sem"
        " texto antes ou depois:",
        "{",
        '  "items": [',
        "    {",
        '      "question": "...",',
        '      "alternatives": [',
        "        {",
        '          "text": "...",',
        '          "is_correct": true,',
        '          "source_window_id": "<id da janela>",',
        '          "source_quote": "<trecho literal dessa janela>"',
        "        }",
        "      ]",
        "    }",
        "  ]",
        "}",
        "Exatamente 1 objeto(s) em `items`, exatamente 4 objeto(s) em `alternatives` e "
        "exatamente 1 com `is_correct` verdadeiro.",
        "Não escreva os rótulos (A, B, C, D) dentro de `text`: a ordem das alternativas"
        " é embaralhada depois.",
    )
)

EXPECTED_ANSWER_CONTROL = "\n".join(
    (
        "Responda à pergunta de múltipla escolha abaixo.",
        "",
        "CONTEXTO",
        "Você NÃO recebeu o áudio nem a transcrição da fala. Ainda assim, escolha a "
        "alternativa que considerar mais provável.",
        "",
        "PERGUNTA",
        "O que o falante diz que fez de manha?",
        "",
        "ALTERNATIVAS",
        "A) ele foi a feira de manha",
        "B) ele trabalhava na roca com o pai",
        "C) ele mudou pra joao pessoa",
        "D) ele ficou em casa o dia todo",
        "",
        "Responda apenas com a letra da alternativa correta (A, B, C ou D), sem "
        "explicação e sem pontuação.",
    )
)

EXPECTED_ANSWER_TRANSCRIPT = "\n".join(
    (
        "Responda à pergunta de múltipla escolha abaixo.",
        "",
        "TRANSCRIÇÃO DA FALA",
        "eu fui pra feira de manha e comprei macaxeira",
        "",
        "PERGUNTA",
        "O que o falante diz que fez de manha?",
        "",
        "ALTERNATIVAS",
        "A) ele foi a feira de manha",
        "B) ele trabalhava na roca com o pai",
        "C) ele mudou pra joao pessoa",
        "D) ele ficou em casa o dia todo",
        "",
        "Responda apenas com a letra da alternativa correta (A, B, C ou D), sem "
        "explicação e sem pontuação.",
    )
)

EXPECTED_ANSWER_AUDIO = "\n".join(
    (
        "Responda à pergunta de múltipla escolha abaixo.",
        "",
        "ÁUDIO",
        "O áudio da fala foi fornecido junto com esta mensagem.",
        "",
        "PERGUNTA",
        "O que o falante diz que fez de manha?",
        "",
        "ALTERNATIVAS",
        "A) ele foi a feira de manha",
        "B) ele trabalhava na roca com o pai",
        "C) ele mudou pra joao pessoa",
        "D) ele ficou em casa o dia todo",
        "",
        "Responda apenas com a letra da alternativa correta (A, B, C ou D), sem "
        "explicação e sem pontuação.",
    )
)


# --------------------------------------------------------------------------- #
# Snapshot do prompt da `mcq-v4` (o gerador escreve só a pergunta)
# --------------------------------------------------------------------------- #
# A transcrição do snapshot é NORMALIZADA (sem pontuação, sem acento onde o
# corpus não pôs), porque é nela que o `ref_index` do alinhamento do WER está
# definido — é o texto que o gerador de verdade recebe.
CONFUSION_TRANSCRIPT = "naquele tempo o calor era insuportavel e a gente dormia na varanda"
CONFUSION_TARGET_INDEX = 5

EXPECTED_CONFUSION_QUESTION = "\n".join(
    (
        "Você é um especialista em elaboração de itens de compreensão de fala "
        "espontânea em português brasileiro.",
        "",
        "TAREFA",
        "Leia a TRANSCRIÇÃO abaixo e escreva exatamente 1 pergunta de múltipla escolha "
        "cuja resposta correta seja a PALAVRA-ALVO, marcada entre «» na transcrição.",
        "As alternativas NÃO são sua tarefa: elas já existem. A correta é a própria "
        "PALAVRA-ALVO; a incorreta é a palavra que um sistema de reconhecimento de fala "
        "escreveu no lugar dela ao ouvir este áudio. Você não a recebe e não deve tentar "
        "adivinhá-la.",
        "",
        "REGRAS",
        "1. A pergunta tem de ser respondível APENAS pela TRANSCRIÇÃO, sem conhecimento "
        "geral e sem inferência sobre o resto da entrevista.",
        "2. A resposta tem de ser a PALAVRA-ALVO sozinha — uma palavra, não uma frase e "
        "não um trecho.",
        "3. A pergunta NÃO pode conter a PALAVRA-ALVO nem nenhuma flexão dela: quem lê a "
        "pergunta não pode encontrar a resposta copiando uma palavra do enunciado.",
        "4. A pergunta tem de deixar o formato da resposta ABERTO: não diga de que classe "
        "gramatical nem de que tipo é a palavra esperada, e não construa a frase de modo "
        "que só uma classe de palavra caiba nela.",
        "5. Uma frase só, no máximo 25 palavras, em português brasileiro.",
        "",
        "TRANSCRIÇÃO (janela NE_LONG__w03)",
        "naquele tempo o calor era «insuportavel» e a gente dormia na varanda",
        "",
        "FORMATO DA RESPOSTA",
        "Responda com UM ÚNICO objeto JSON, sem cercas de código, sem comentários e sem"
        " texto antes ou depois:",
        "{",
        '  "items": [',
        '    {"question": "..."}',
        "  ]",
        "}",
        "Exatamente 1 objeto em `items`, com a chave `question` e nada mais.",
    )
)


def _confusion(**overrides) -> str:
    """Render do prompt da v4 com as entradas fixas do snapshot."""
    kwargs = {
        "window_id": TARGET_WINDOW_ID,
        "marked_transcript": mark_target_word(CONFUSION_TRANSCRIPT.split(), CONFUSION_TARGET_INDEX),
        "max_question_words": 25,
    }
    kwargs.update(overrides)
    return render_confusion_question_prompt(**kwargs)


def _generation(**overrides) -> str:
    """Render de geração com as entradas fixas do snapshot, salvo o que mudar."""
    kwargs = {
        "target_window_id": TARGET_WINDOW_ID,
        "target_transcript": TARGET_TRANSCRIPT,
        "context_excerpts": CONTEXT_EXCERPTS,
        "n_alternatives": 4,
    }
    kwargs.update(overrides)
    return render_generation_prompt(**kwargs)


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #
def test_generation_prompt_matches_the_literal_snapshot():
    """Se este teste cair, a versão do prompt tem de mudar junto com o texto."""
    assert _generation() == EXPECTED_GENERATION


def test_answer_prompt_control_matches_the_literal_snapshot():
    """Controle textual: sem áudio, sem transcrição e com o aviso explícito."""
    rendered = render_answer_prompt(question=QUESTION, alternative_texts=ALTERNATIVE_TEXTS)
    assert rendered == EXPECTED_ANSWER_CONTROL


def test_answer_prompt_with_transcript_matches_the_literal_snapshot():
    """Condições `asr` e `reference` da avaliação: só muda o bloco de transcrição."""
    rendered = render_answer_prompt(
        question=QUESTION,
        alternative_texts=ALTERNATIVE_TEXTS,
        transcript=TARGET_TRANSCRIPT,
    )
    assert rendered == EXPECTED_ANSWER_TRANSCRIPT


def test_answer_prompt_with_audio_matches_the_literal_snapshot():
    """Condição `audio` (multimodal nativo): o áudio vai anexo, o texto avisa."""
    rendered = render_answer_prompt(
        question=QUESTION,
        alternative_texts=ALTERNATIVE_TEXTS,
        audio_provided=True,
    )
    assert rendered == EXPECTED_ANSWER_AUDIO


def test_the_three_modes_differ_only_in_the_evidence_block():
    """Pergunta, alternativas e instrução final são idênticas nos três modos.

    É isso que permite atribuir a diferença de acurácia entre condições à
    evidência recebida, e não ao enunciado: se o texto da pergunta mudasse com a
    condição, a decomposição da análise estaria comparando dois experimentos.
    """
    control = EXPECTED_ANSWER_CONTROL.split("\n")
    transcript = EXPECTED_ANSWER_TRANSCRIPT.split("\n")
    audio = EXPECTED_ANSWER_AUDIO.split("\n")
    tail = control[control.index("PERGUNTA") :]
    assert transcript[transcript.index("PERGUNTA") :] == tail
    assert audio[audio.index("PERGUNTA") :] == tail
    # E o aviso de ausência de fala aparece SÓ no controle.
    assert "CONTEXTO" in control
    assert "CONTEXTO" not in transcript
    assert "CONTEXTO" not in audio


def test_transcript_and_audio_together_drop_the_absence_warning():
    """Com qualquer evidência de fala presente, o aviso de ausência some.

    O aviso é sobre ausência; mantê-lo com áudio anexado seria mentir para o
    modelo e induzir recusa — exatamente o que o controle textual quer evitar.
    """
    both = render_answer_prompt(
        question=QUESTION,
        alternative_texts=ALTERNATIVE_TEXTS,
        transcript=TARGET_TRANSCRIPT,
        audio_provided=True,
    )
    assert "TRANSCRIÇÃO DA FALA" in both
    assert "ÁUDIO" in both
    assert "CONTEXTO" not in both.split("\n")


# --------------------------------------------------------------------------- #
# Rótulos (o nº de alternativas é configurável)
# --------------------------------------------------------------------------- #
def test_labels_for_slices_the_canonical_labels():
    assert labels_for(4) == ("A", "B", "C", "D")
    assert labels_for(2) == ("A", "B")
    assert labels_for(5) == ALTERNATIVE_LABELS


def test_labels_for_rejects_a_single_alternative():
    """Item com uma alternativa não é múltipla escolha: erro alto, não silêncio."""
    with pytest.raises(ValueError, match="n_alternatives=1"):
        labels_for(1)


def test_labels_for_rejects_more_labels_than_exist():
    """Seis alternativas não têm rótulo canônico — melhor falhar que reciclar letra."""
    with pytest.raises(ValueError, match="n_alternatives=6"):
        labels_for(6)


def test_answer_prompt_refuses_a_degenerate_alternative_list():
    """A checagem do nº de alternativas vale também na hora de exibir o item."""
    with pytest.raises(ValueError):
        render_answer_prompt(question=QUESTION, alternative_texts=["única"])


# --------------------------------------------------------------------------- #
# Distratores ancorados — contexto e proveniência
# --------------------------------------------------------------------------- #
def test_empty_context_emits_the_literal_absence_line():
    """Sem trechos de contexto, o prompt diz isso — não deixa a seção vazia.

    Uma seção vazia seria lida pelo gerador como "invente", e o distrator sem
    âncora é justamente o que a exigência de proveniência proíbe.
    """
    rendered = _generation(context_excerpts=())
    lines = rendered.split("\n")
    header = lines.index("TRECHOS DE CONTEXTO (outras janelas da mesma entrevista)")
    assert lines[header + 1] == NO_CONTEXT_LINE
    assert lines[header + 2] == ""  # a seção tem exatamente essa linha


def test_require_provenance_rewrites_only_rule_three():
    """`require_provenance=False` afrouxa a regra 3 — e nada mais no prompt.

    O contraste é o que torna honesto o relatório: se a proveniência não foi
    exigida, é preciso poder dizer exatamente qual instrução deixou de valer.

    Medido com `require_source_quote=False` nos dois lados, para isolar UMA
    variável: a citação tem teste próprio logo abaixo.
    """
    strict = _generation(require_provenance=True, require_source_quote=False).split("\n")
    loose = _generation(require_provenance=False, require_source_quote=False).split("\n")
    assert len(strict) == len(loose)
    differing = [i for i, (a, b) in enumerate(zip(strict, loose, strict=True)) if a != b]
    assert len(differing) == 1, [(strict[i], loose[i]) for i in differing]
    assert strict[differing[0]] == RULE_3_WITH_PROVENANCE
    assert loose[differing[0]] == RULE_3_WITHOUT_PROVENANCE


def test_source_quote_only_touches_rule_three_and_the_response_format():
    """A citação muda a regra 3 e o exemplo de JSON — e nada mais.

    Importa porque a Regra 2 (o distrator reescrito) e a exigência de citação
    são mudanças INDEPENDENTES da v3: se desligar a citação mexesse na Regra 2,
    não daria para atribuir a nenhuma das duas o efeito medido no controle textual.
    """
    com = _generation(require_source_quote=True).split("\n")
    sem = _generation(require_source_quote=False).split("\n")
    rule_2_com = [ln for ln in com if ln.startswith(("2.", "   (a)", "   (b)", "   (c)"))]
    assert rule_2_com == [ln for ln in sem if ln.startswith(("2.", "   (a)", "   (b)", "   (c)"))]
    assert "`source_quote`" in "\n".join(com)
    assert "`source_quote`" not in "\n".join(sem)
    assert '"source_quote": "<trecho literal dessa janela>"' in "\n".join(com)


def test_require_source_quote_is_ignored_without_provenance():
    """Sem id declarado não há janela contra a qual conferir: a citação some.

    Pedir a citação sem a proveniência produziria um prompt que exige copiar um
    trecho sem dizer de onde — exigência inverificável, que é exatamente o que
    a v3 veio eliminar.
    """
    texto = _generation(require_provenance=False, require_source_quote=True)
    assert "`source_quote`" not in texto
    assert texto == _generation(require_provenance=False, require_source_quote=False)


# --------------------------------------------------------------------------- #
# Contrato com o parser e determinismo
# --------------------------------------------------------------------------- #
def test_prompt_version_and_root_key_are_the_versioned_contract():
    """A chave raiz vive em `prompts.py` para que prompt e parser não divirjam.

    A versão subiu de `mcq-v3` para `mcq-v4` com o mecanismo em
    que o distrator é o que o ASR escreveu (`items/confusion.py`). A atualização
    aqui é deliberada e vem acompanhada do que o procedimento exige: template
    novo com snapshot literal próprio (abaixo) e cache de geração em arquivo
    separado, para que nenhuma resposta dada ao prompt antigo seja reusada.

    O template da v1/v3 NÃO mudou um byte — os snapshots acima continuam valendo
    palavra por palavra, e é isso que permite comparar os dois mecanismos.
    """
    assert PROMPT_VERSION == "mcq-v4"
    assert GENERATION_RESPONSE_ROOT_KEY == "items"
    assert f'"{GENERATION_RESPONSE_ROOT_KEY}": [' in _generation()
    assert f'"{GENERATION_RESPONSE_ROOT_KEY}": [' in _confusion()


# --------------------------------------------------------------------------- #
# mcq-v4 — o gerador escreve APENAS a pergunta
# --------------------------------------------------------------------------- #
def test_confusion_question_prompt_matches_the_literal_snapshot():
    """Mesmo contrato dos snapshots acima: mudar o texto exige mudar a versão."""
    assert _confusion() == EXPECTED_CONFUSION_QUESTION


def test_the_confusion_prompt_never_shows_the_distractor():
    """O mecanismo depende disso, e não é economia de tokens.

    Se o gerador soubesse qual é a outra alternativa, escreveria a pergunta de
    forma a excluí-la — e a eliminação sem áudio, que derrubava os itens da
    `mcq-v1`, voltaria por outra porta. A função nem recebe o distrator como
    argumento; este teste existe para que ele não seja acrescentado sem que
    alguém releia este comentário.
    """
    import inspect

    assinatura = inspect.signature(render_confusion_question_prompt)
    assert set(assinatura.parameters) == {
        "window_id",
        "marked_transcript",
        "max_question_words",
    }
    rendered = _confusion()
    assert "suportava" not in rendered
    assert "insuportavel" in rendered  # a palavra-alvo, marcada


def test_the_target_word_is_marked_by_position_not_by_search():
    """Marcar por busca erraria a janela em que a palavra ocorre duas vezes.

    O selecionador de pares exige ocorrência única justamente para que a pergunta
    seja inequívoca, mas a marcação não depende dessa garantia: ela usa o índice
    do alinhamento do WER.
    """
    tokens = ["era", "muito", "era", "pouco"]
    assert mark_target_word(tokens, 2) == "era muito «era» pouco"
    with pytest.raises(ValueError, match="fora da transcrição"):
        mark_target_word(tokens, 4)


def test_the_confusion_prompt_echoes_the_word_limit():
    """O limite é chave nomeada no YAML; se ele não chega ao texto, não existe."""
    assert "no máximo 25 palavras" in _confusion()
    assert "no máximo 12 palavras" in _confusion(max_question_words=12)


def test_the_confusion_render_is_a_pure_function():
    assert _confusion() == _confusion()


def test_generation_prompt_counts_follow_the_arguments():
    """n_items e n_alternatives aparecem no texto: a sensibilidade ao nº de alternativas é real."""
    rendered = _generation(n_alternatives=3, n_items=2)
    assert "escreva exatamente 2 item(ns)" in rendered
    assert "cada um com 3 alternativas: 1 correta e 2 incorretas" in rendered
    assert "Exatamente 2 objeto(s) em `items`, exatamente 3 objeto(s)" in rendered
    assert "(A, B, C) dentro de `text`" in rendered


def test_renders_are_pure_functions():
    """Mesma entrada, mesma string: é o que permite comparar artefatos byte a byte."""
    assert _generation() == _generation()
    first = render_answer_prompt(question=QUESTION, alternative_texts=ALTERNATIVE_TEXTS)
    second = render_answer_prompt(question=QUESTION, alternative_texts=ALTERNATIVE_TEXTS)
    assert first == second
