"""Recuperação de escolaridade a partir da narrativa de história de vida.

O campo `education` do CORAA-MUPE é `unknown` para 118 dos 165 falantes
elegíveis, e isso deixou de ser um detalhe: entre os 47 com registro, o
desequilíbrio de composição entre as regiões é, sozinho, suficiente para
explicar a lacuna regional de WER inteira. Sem a covariável não há como separar
efeito de variedade de efeito de escolaridade neste corpus.

**A informação está na narrativa; o obstáculo é a atribuição.** Dos 118 sem
registro, 109 mencionam escolaridade em algum nível. Mas 82 citam nível alto E
baixo no mesmo depoimento, porque num depoimento de história de vida a pessoa
fala da escola dela e também da do filho, do pai, do irmão. `"minha filha fez
faculdade"` é marcador de nível superior que não diz nada sobre quem fala.
Expressão regular reconhece o marcador e não resolve de quem ele é; daí este módulo
delegar a atribuição a um leitor, com o contexto ao redor.

Três decisões de desenho que governam tudo abaixo:

1. **A fonte é a transcrição de REFERÊNCIA, nunca a hipótese do ASR.** A
   referência é revisada por humano e independente do que o estudo avalia.
   Codificar da saída do ASR criaria circularidade: a variável de ajuste sairia
   do texto cuja qualidade varia justamente com ela.
2. **Cego para região.** `extract_passages` devolve só texto. Nada de
   `birth_state`, nada de `speaker_code`, nada regional chega ao leitor. Se
   chegasse, pista regional poderia ser usada para adivinhar escolaridade, e o
   confundidor entraria embutido na própria variável que deveria controlá-lo.
3. **O mapeamento de vocabulário para categoria é declarado em YAML**, não
   inferido na hora. `ginásio` é do sistema pré-1971 e vale fundamental;
   `normal`/`magistério` é formação de professor de nível MÉDIO; `supletivo`
   depende do nível suprido; `pós-graduação` cobre especialização *lato sensu* e
   não é mestrado. Cada um desses erraria um estrato inteiro se ficasse ao
   critério do leitor.

O que sai daqui é **variável construída com protocolo validado**, não metadado
do corpus, e entra na análise como sensibilidade. Erro de medição numa
covariável de ajuste atenua a correção na direção do nulo — ou seja,
sub-corrige e faz a lacuna parecer mais robusta do que é, que é a direção
favorável à hipótese e portanto a perigosa.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

# Categorias do próprio campo `education` do corpus, para que o recuperado seja
# comparável ao registrado. `INDETERMINADO` é nosso, e existe para que o leitor
# possa se recusar a decidir em vez de inventar.
NIVEIS: tuple[str, ...] = ("none", "elementary", "high", "college", "master", "phd")
INDETERMINADO = "indeterminado"

# Marcadores que selecionam os trechos a ler. Deliberadamente AMPLOS: o custo de
# um falso positivo é um trecho a mais no prompt, e o de um falso negativo é
# perder a única menção de escolaridade do depoimento.
_MARCADORES = re.compile(
    r"\b(faculdade|universidade|gradua\w+|me formei|formei em|mestrado|doutorado"
    r"|p[óo]s[- ]gradua\w+|bacharel\w*|licenciatura|segundo grau|colegial|cient[íi]fico"
    r"|cl[áa]ssico|magist[ée]rio|curso t[ée]cnico|ensino m[ée]dio|supletivo|primeiro grau"
    r"|gin[áa]sio|prim[áa]rio|\w+ s[ée]rie|mobral|ensino fundamental|n[ãa]o estudei"
    r"|sem estudo|analfabet\w*|n[ãa]o sei ler|nunca fui [àa] escola|n[ãa]o tive estudo"
    r"|escola normal|estudei|estudava)\b"
)

DROP_SEM_MARCADOR = "nenhum marcador de escolaridade no depoimento"


@dataclass(frozen=True)
class Codificacao:
    """O que o leitor devolveu sobre UM falante.

    `citacao` é obrigatória quando o nível não é indeterminado: ela amarra a
    decisão a um trecho literal e é o que permite auditar a codificação sem
    reler a entrevista. `frase_bruta` guarda o termo do sistema educacional que
    gerou a classificação (`ginásio`, `magistério`, `supletivo`), porque são
    justamente os ambíguos e um revisor vai querer vê-los.
    """

    nivel: str
    declarado: bool
    citacao: str
    frase_bruta: str
    confianca: str

    def __post_init__(self) -> None:
        if self.nivel not in (*NIVEIS, INDETERMINADO):
            raise ValueError(f"nível desconhecido: {self.nivel!r}")
        if self.confianca not in ("alta", "media", "baixa"):
            raise ValueError(f"confiança desconhecida: {self.confianca!r}")
        if self.nivel != INDETERMINADO and not self.citacao.strip():
            raise ValueError("nível atribuído sem citação de apoio")

    @property
    def e_baixa(self) -> bool | None:
        """Lado da binária que a padronização usa; `None` se indeterminado."""
        if self.nivel == INDETERMINADO:
            return None
        return self.nivel in ("none", "elementary")


def extract_passages(
    frame: pd.DataFrame,
    speaker_codes: Sequence[str],
    *,
    reference_field: str = "normalized_text",
    context_segments: int = 2,
    max_segments: int = 40,
) -> dict[str, list[str]]:
    """Trechos de cada falante que podem carregar escolaridade, com vizinhança.

    A ordenação é estável (`audio_name`, `start_time`) para que duas execuções
    produzam o mesmo prompt e, com isso, a mesma chave de cache. Devolve SÓ
    texto: é aqui que o cegamento para região é estrutural e não depende de
    disciplina do chamador.
    """
    needed = {"speaker_code", reference_field, "audio_name", "start_time"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"frame sem coluna(s) {sorted(missing)}")

    alvo = frame[frame["speaker_code"].isin(set(speaker_codes))]
    alvo = alvo.sort_values(["speaker_code", "audio_name", "start_time"], kind="stable")
    saida: dict[str, list[str]] = {}
    for codigo, grupo in alvo.groupby("speaker_code", sort=True):
        textos = [str(t) for t in grupo[reference_field]]
        casam = [i for i, t in enumerate(textos) if _MARCADORES.search(t)]
        if not casam:
            saida[str(codigo)] = []
            continue
        manter = sorted(
            {
                j
                for i in casam
                for j in range(
                    max(0, i - context_segments), min(len(textos), i + context_segments + 1)
                )
            }
        )
        # TRUNCAGEM UNIFORME, NÃO PELO COMEÇO. Alternativa descartada:
        # `manter[:max_segments]`, que fica com os PRIMEIROS trechos. História de
        # vida é contada em ordem cronológica — os primeiros trechos sobre escola
        # são a infância —, então a menção de faculdade cai fora do corte e o
        # leitor classifica para baixo quem tem nível superior. Amostrar
        # espaçado cobre infância e vida adulta e não favorece nenhum dos dois
        # lados.
        if len(manter) > max_segments:
            # O espaçamento cobre [primeiro, ÚLTIMO] inclusive. Um passo de
            # `len/cap` nunca alcança o fim — com 10 itens e teto 3 ele devolve
            # os índices 0, 3 e 6 —, e o fim da entrevista é exatamente onde o
            # nível mais alto aparece, pelo mesmo motivo cronológico que
            # descarta a truncagem pelo começo.
            ultimo = len(manter) - 1
            manter = [manter[round(k * ultimo / (max_segments - 1))] for k in range(max_segments)]
        saida[str(codigo)] = [textos[j] for j in manter]
    return saida


def render_prompt(passagens: Sequence[str], mapeamento: Mapping[str, Sequence[str]]) -> str:
    """Prompt de codificação. Puro: mesmo texto e mesmo mapa ⇒ mesma string.

    O enunciado gasta a maior parte do espaço no problema de ATRIBUIÇÃO, porque
    é onde a tarefa falha: 82 dos 118 depoimentos citam nível alto e baixo, e
    quase sempre um dos dois é de outra pessoa da família.
    """
    tabela = "\n".join(
        f"  {nivel}: {', '.join(termos)}" for nivel, termos in mapeamento.items() if termos
    )
    trechos = "\n".join(f"  [{i + 1}] {t}" for i, t in enumerate(passagens))
    # As duas linhas longas do prompt são montadas por concatenação implícita
    # para caber em 100 colunas SEM alterar um byte da string resultante: o
    # texto do prompt entra na chave de cache, e reflowá-lo invalidaria as
    # respostas já pagas.
    abertura = (
        "Você vai ler trechos de uma entrevista de história de vida em português "
        "brasileiro e determinar a ESCOLARIDADE DO PRÓPRIO ENTREVISTADO."
    )
    campo_frase = (
        ' "frase_bruta": "<o termo do sistema educacional que você usou, '
        'ex. ginásio, magistério; vazio se indeterminado>",'
    )
    return f"""{abertura}

O PROBLEMA CENTRAL É DE QUEM É A ESCOLARIDADE MENCIONADA.
Numa entrevista de história de vida a pessoa fala da escola dela, mas fala muito
mais da do filho, do pai, da mãe, do irmão, do cônjuge e dos netos. "Minha filha
fez faculdade" não diz nada sobre quem está falando. Atribua apenas o que for
claramente sobre o próprio entrevistado — primeira pessoa, ou contexto que não
deixe dúvida.

Se os trechos só falarem da escolaridade de outras pessoas, ou se não houver
como saber de quem é, responda `indeterminado`. Responder `indeterminado` é a
resposta CERTA nesses casos, não uma falha.

NÍVEL A ATRIBUIR: o MAIS ALTO que o próprio entrevistado cursou ou concluiu.
Se ele diz que fez o primário e depois a faculdade, o nível é `college`.

TABELA DE CATEGORIAS. Use exatamente estes rótulos e este vocabulário:
{tabela}

Três cuidados que mudam a categoria:
- `ginásio` é do sistema anterior a 1971 e corresponde à 5a–8a série: é `elementary`.
- `normal` e `magistério` são formação de professor de nível MÉDIO: é `high`, não `college`.
- `supletivo` e `pós-graduação` são ambíguos. `supletivo` só classifica se o
  trecho disser que nível supriu. `pós-graduação` no Brasil cobre especialização
  que não é mestrado: na dúvida, `college`.

TRECHOS:
{trechos}

Responda SÓ com um objeto JSON, sem texto antes ou depois:
{{"nivel": "<um rótulo da tabela, ou indeterminado>",
 "declarado": <true se o entrevistado afirma o nível; false se você inferiu>,
 "citacao": "<o trecho literal que sustenta a decisão; string vazia se indeterminado>",
{campo_frase}
 "confianca": "<alta, media ou baixa>"}}"""


def parse_resposta(raw: str) -> Codificacao:
    """Extrai a `Codificacao` do JSON devolvido pelo leitor.

    Levanta `ValueError` em qualquer desvio de contrato, em vez de imputar um
    default: codificação silenciosamente errada de escolaridade viraria ajuste
    silenciosamente errado da lacuna regional.
    """
    inicio, fim = raw.find("{"), raw.rfind("}")
    if inicio < 0 or fim <= inicio:
        raise ValueError(f"resposta sem objeto JSON: {raw[:200]!r}")
    try:
        obj = json.loads(raw[inicio : fim + 1])
    except json.JSONDecodeError as erro:
        raise ValueError(
            f"JSON inválido: {erro}; recebido {raw[inicio : fim + 1][:200]!r}"
        ) from erro
    faltando = {"nivel", "declarado", "citacao", "frase_bruta", "confianca"} - set(obj)
    if faltando:
        raise ValueError(f"resposta sem campo(s) {sorted(faltando)}")
    return Codificacao(
        nivel=str(obj["nivel"]).strip().lower(),
        declarado=bool(obj["declarado"]),
        citacao=str(obj["citacao"]).strip(),
        frase_bruta=str(obj["frase_bruta"]).strip(),
        confianca=str(obj["confianca"]).strip().lower(),
    )


@dataclass(frozen=True)
class Concordancia:
    """Resultado da validação contra os falantes que TÊM escolaridade registrada."""

    n: int
    n_indeterminado: int
    acerto_exato: float
    acerto_binario: float
    acerto_binario_por_regiao: dict[str, float]
    matriz: dict[str, dict[str, int]]

    @property
    def frac_indeterminado(self) -> float:
        return self.n_indeterminado / self.n if self.n else float("nan")

    @property
    def lacuna_regional(self) -> float:
        """Diferença entre as concordâncias binárias das duas regiões.

        É o critério fácil de esquecer e o mais importante: protocolo que acerta
        mais numa região produz variável diferencialmente ruidosa, e ajustar por
        ela ENVIESA a lacuna em vez de corrigi-la.
        """
        valores = [v for v in self.acerto_binario_por_regiao.values()]
        return max(valores) - min(valores) if len(valores) > 1 else 0.0


def avaliar(
    codificado: Mapping[str, Codificacao],
    registrado: Mapping[str, str],
    regiao: Mapping[str, str],
    *,
    low_levels: Sequence[str] = ("none", "elementary"),
) -> Concordancia:
    """Compara o recuperado contra o registrado, nas duas escalas e por região.

    Os indeterminados saem do numerador E do denominador das taxas de acerto: um
    "não sei" não é acerto nem erro, é ausência de medição, e contá-lo como erro
    puniria justamente a honestidade que o protocolo pede.
    """
    baixos = set(low_levels)
    matriz: dict[str, dict[str, int]] = {}
    exatos = binarios = total = 0
    por_regiao: dict[str, list[int]] = {}
    indeterminados = 0
    for codigo, cod in codificado.items():
        verdade = registrado.get(codigo)
        if verdade is None or verdade == "unknown":
            continue
        matriz.setdefault(verdade, {}).setdefault(cod.nivel, 0)
        matriz[verdade][cod.nivel] += 1
        if cod.nivel == INDETERMINADO:
            indeterminados += 1
            continue
        total += 1
        exatos += int(cod.nivel == verdade)
        acerto = int((cod.nivel in baixos) == (verdade in baixos))
        binarios += acerto
        por_regiao.setdefault(regiao.get(codigo, "?"), []).append(acerto)
    return Concordancia(
        n=total + indeterminados,
        n_indeterminado=indeterminados,
        acerto_exato=exatos / total if total else float("nan"),
        acerto_binario=binarios / total if total else float("nan"),
        acerto_binario_por_regiao={r: sum(v) / len(v) for r, v in sorted(por_regiao.items()) if v},
        matriz=matriz,
    )
