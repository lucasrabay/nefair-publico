"""Definição de CHAVE DE BUSCA: o vocabulário cujo erro custa recuperabilidade.

Este módulo existe para que a definição de chave viva num único lugar. Ela é
usada por `scripts/11_retrieval_keys.py` e também pelo controle de escolaridade
(`scripts/16_education_control.py`), que precisa
reconstruir as mesmas contagens restritas a chave por falante. Uma lista de 249
formas de classe fechada duplicada em dois arquivos é exatamente o tipo de coisa
que deriva sem ninguém notar, e aí dois números do mesmo capítulo passam a medir
conjuntos diferentes com o mesmo nome.

A ideia da medida: o WER pesa `de`, `que` e `então` igual a `Petrolina`, `sertão`
e `minha avó Maria`. Para qualquer uso real de uma transcrição — buscar nela,
indexar, extrair um fato — as palavras raras são o valor inteiro e as comuns são
cola. Restringir a taxa de erro às raras mede o dano à recuperabilidade; a
comparação contra as não-chaves diz se o WER agregado subestima esse dano.
"""

from __future__ import annotations

from collections import Counter

from nefair.schema import ExclusionLedger

# Grade de quantis da MASSA DE TOKENS. Não são quantis da distribuição de tipos:
# 49,3% dos tipos são hapax, então o quartil da distribuição de tipos é 1 e os
# quantis de tipos colapsam todos na cauda. O quantil de massa pergunta outra
# coisa, que é a que interessa — "o quarto mais raro do TEXTO CORRIDO" — e é
# monótono e interpretável.
QUANTIS_DE_MASSA: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25)
# O quartil inferior. Mais frouxo da grade e, por isso, o corte conservador.
QUANTIL_PRINCIPAL = 0.25

# Formas de classe fechada do PT-BR. Guarda SECUNDÁRIA sobre o critério de
# frequência, não critério: ela só tira candidatos que a frequência já tinha
# aprovado. Construída de cima para baixo a partir das classes fechadas (artigo,
# preposição e contração, conjunção, pronome, determinante, quantificador,
# advérbio dêitico e de negação/grau), e não de uma lista de stopwords de
# prateleira, porque o que se quer excluir é exatamente "palavra que não nomeia
# nada" — e classe fechada é a definição linguística disso.
#
# Ficaram DE FORA, de propósito: as formas verbais de `ser`, `estar`, `ter`,
# `haver` e `ir`. Algumas delas são raras o bastante para passar o corte
# (`tivesse`, `havia`, `temos`) e não são chave de busca, mas listá-las
# exigiria a tabela de conjugação inteira ou um lematizador de PT-BR, que o
# projeto não tem. Em vez de uma lista pela metade com aparência de completa, o
# resíduo fica DENTRO das chaves e é declarado: ele empurra a taxa de erro das
# chaves no limiar frouxo na direção da taxa geral, isto é, CONTRA o achado.
PALAVRAS_FUNCIONAIS: frozenset[str] = frozenset(
    """
    o a os as um uma uns umas
    ao aos à às do da dos das dum duma duns dumas no na nos nas num numa nuns numas
    de em com sem por para pra pro pras pros per pelo pela pelos pelas sob sobre
    entre contra até após desde durante perante mediante conforme consoante exceto salvo trás
    e nem mas porém contudo todavia entretanto ou porque pois porquanto portanto logo
    que se caso embora conquanto quando enquanto como senão
    eu tu você vocês ele ela eles elas nós vós me mim te ti si lhe lhes
    comigo contigo consigo conosco convosco cê cês
    meu minha meus minhas teu tua teus tuas seu sua seus suas
    nosso nossa nossos nossas vosso vossa vossos vossas dele dela deles delas
    este esta estes estas isto esse essa esses essas isso aquele aquela aqueles aquelas aquilo
    neste nesta nestes nestas nisto nesse nessa nesses nessas nisso
    naquele naquela naqueles naquelas naquilo deste desta destes destas disto
    desse dessa desses dessas disso daquele daquela daqueles daquelas daquilo
    quem qual quais cujo cuja cujos cujas onde aonde donde cadê
    quanto quanta quantos quantas
    algum alguma alguns algumas alguém algo nenhum nenhuma ninguém nada tudo
    todo toda todos todas outro outra outros outras muito muita muitos muitas
    pouco pouca poucos poucas qualquer quaisquer vários várias tanto tanta tantos tantas
    cada demais mais menos bastante ambos ambas
    não nunca jamais sim também já ainda sempre talvez apenas só somente quase
    tão aqui ali lá cá aí
    """.split()
)

# Segundo componente da guarda. Token raro de 1–2 caracteres neste corpus é, na
# esmagadora maioria, nome de letra soletrado (`pê`, `bê`, `dê`) ou fragmento de
# sílaba (`ba`, `ci`, `nu`) — não palavra que alguém digite numa busca. Nomes de
# letra com três caracteres ou mais escapam (`agá`, `ene`, `erre`) e continuam
# contados como chave; está declarado, não corrigido aqui, porque corrigir
# exigiria uma lista de nomes de letra, que é outra decisão.
#
# O preço do corte é real e vai declarado: ele derruba junto `vó`, `vô`, `zé`,
# `fé`, `sé` e `pá`, que são chaves genuínas. É aceito porque o conjunto todo é
# pequeno — 767 tokens, contra as 42.749 chaves retidas no corte do quartil, 1,8%
# — e porque o resultado com a guarda DESLIGADA sai no mesmo relatório, lado a
# lado: se a decisão movesse a conclusão, dava para ver na tabela.
MIN_CARACTERES = 3

FORA_POR_FREQUENCIA = "não-chave — frequência no corpus acima do limiar"
FORA_POR_CLASSE_FECHADA = "não-chave — forma de classe fechada (guarda declarada)"
FORA_POR_TAMANHO = "não-chave — token com menos de 3 caracteres (nome de letra, fragmento)"


def limiar_por_massa(frequencias: Counter[str], quantil: float) -> int:
    """Maior corte inteiro `f*` cuja massa acumulada não passa de `quantil`.

    "Não passa" e não "chega mais perto": o corte tem de ser o maior conjunto de
    tipos raros que ainda caiba no orçamento de massa pedido, para que a grade de
    quantis seja monótona e para que o número reportado ("este limiar cobre 24,99%
    do texto corrido") seja um teto honesto e não um arredondamento para cima.

    Determinístico: percorre os valores de frequência em ordem crescente, sem
    depender da ordem de iteração do contador.
    """
    if not 0.0 < quantil <= 1.0:
        raise ValueError(f"quantil deve estar em (0, 1]; recebido {quantil}.")
    total = sum(frequencias.values())
    if total == 0:
        raise ValueError("Distribuição de frequência vazia; limiar indefinido.")
    massa_por_frequencia: dict[int, int] = {}
    for f in frequencias.values():
        massa_por_frequencia[f] = massa_por_frequencia.get(f, 0) + f
    acumulado = 0
    melhor = 0
    for f in sorted(massa_por_frequencia):
        if (acumulado + massa_por_frequencia[f]) / total > quantil:
            break
        acumulado += massa_por_frequencia[f]
        melhor = f
    if melhor == 0:
        raise ValueError(
            f"Nenhum corte cabe no quantil {quantil}: a frequência mais baixa já "
            f"responde por mais de {100 * quantil:.1f}% da massa."
        )
    return melhor


def conjunto_de_chaves(
    frequencias: Counter[str], corte: int, *, com_guarda: bool
) -> tuple[frozenset[str], ExclusionLedger]:
    """Vocabulário de chaves no corte dado, com a trilha da própria construção.

    A trilha é no nível da PALAVRA DE REFERÊNCIA (token, não tipo) e documenta de
    onde saiu o denominador da taxa. Atenção ao que ela significa: as palavras
    contabilizadas como "descartadas" NÃO saem da análise — elas formam o grupo de
    comparação (as não-chaves). O que a trilha fecha é a conta do conjunto de
    chaves: todo token do corpus está ou nas chaves ou em exatamente um dos
    motivos de fora.
    """
    trilha = ExclusionLedger(unit="palavra de referência")
    chaves: set[str] = set()
    for palavra in sorted(frequencias):
        n = frequencias[palavra]
        trilha.total_in += n
        if frequencias[palavra] > corte:
            trilha.drop(FORA_POR_FREQUENCIA, n)
        elif com_guarda and palavra in PALAVRAS_FUNCIONAIS:
            trilha.drop(FORA_POR_CLASSE_FECHADA, n)
        elif com_guarda and len(palavra) < MIN_CARACTERES:
            trilha.drop(FORA_POR_TAMANHO, n)
        else:
            chaves.add(palavra)
            trilha.kept += n
    trilha.assert_balanced()
    return frozenset(chaves), trilha
