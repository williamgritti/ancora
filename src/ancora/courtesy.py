"""Separates what a sentence asserts from the courtesy wrapped around it.

A greeting has no support in a knowledge base and never should, so checking it
only produces noise. But bots routinely put a greeting and a fact in the same
sentence ("Olá, o prazo é de 3 dias, posso ajudar em algo mais?"). Courtesy
therefore only ever removes *itself* from checking. Anything not recognised as
courtesy stays in the claim: a needless handoff costs less than a wrong answer.

Patterns are matched against folded text: lowercase, without accents.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["claim_text", "is_bare_yes"]


# -- courtesy -----------------------------------------------------------------

# Complete on their own. Anything after them, bar a name, is content.
_GREETING_RE = re.compile(
    r"(?:ola|oi|bom dia|boa tarde|boa noite|hello|hi|hey|good (?:morning|afternoon|evening)"
    r"|ciao|buongiorno|de nada|you['’]re welcome|disponha)\b"
    r"(?: (?:novamente|de novo|again|there|all|everyone|pessoal|a todos"
    r"|(?:para|pra|a) (?:voce|vc))\b)?"
)

# Welcomes and introductions lead up to a name ("bem-vindo à Loja Sol", "sou a
# Bia"). Only these words are removed: "bem-vindo ao frete grátis" still claims.
_PLACE = (
    r"(?:loja|site|atendimento|equipe|time|chat|canal|suporte|central"
    r"|store|shop|website|(?:customer )?support)(?: virtual| online| oficial)?"
)
_ROLE = r"(?:assistente|atendente|(?:virtual )?assistant)(?: virtual| digital)?"
_LEAD_IN_RE = re.compile(
    r"(?:(?:e|and) )?(?:"
    r"(?:sejam? )?(?:muito )?bem[- ]vind[oa]s?(?:\([oa]s?\))?"
    rf"(?: (?:ao?|a\(o\))(?: noss[oa])?(?: {_PLACE})?(?: d[aeo])?(?: {_PLACE})?)?"
    rf"|welcome(?: back)?(?: to(?: our)?(?: {_PLACE})?)?"
    r"|(?:(?:eu )?sou|aqui (?:quem fala )?e|me chamo|meu nome e|my name is|i['’]m|i am|this is)"
    rf"(?: (?:a|o|your|the))?(?: (?:sua|seu))?(?: {_ROLE}| {_PLACE})?"
    rf"(?: (?:d[aeo]|from|at)(?: (?:noss[oa]|our))?(?: {_PLACE})?(?: d[aeo])?)?"
    rf"|(?:(?:a|o|sua|seu|your) )?{_ROLE}(?: d[aeo](?: noss[oa])?(?: {_PLACE})?(?: d[aeo])?)?"
    rf"|(?:from|d[aeo])(?: our)? {_PLACE}"
    r")(?!\w)"
)

# Take a complement ("obrigado pelo contato"), so they run to the end of the
# clause, or to a conjunction that starts a new statement.
_OPEN_COURTESY_RE = re.compile(
    r"(?:(?:muito )?obrigad[oa]s?(?:\([oa]s?\))?|agradec(?:o|emos)|thanks(?! to\b)|thank you|grazie"
    r"|vou (?:verificar|consultar|conferir|checar)|let me check)(?!\w)"
)
# "pelo contato", "por aguardar", "for reaching out".
_COMPLEMENT_RE = re.compile(r"(?: (?:pel[oa]s?|por|for) (?:(?:seu|sua|your) )?[^\W\d_]+(?: out)?)?")
# Matched against the original text: folding would turn "é" into "e".
_NEW_STATEMENT_RE = re.compile(
    r"\*\s|\s(?:e|mas|por[ée]m|and|but)\s(?!(?:pel[oa]s?|por|for|d[aeo]s?)\b)",
    re.IGNORECASE,
)

# "Vou verificar o pedido 4521" repeats a reference; it states no figure.
_REFERENCE_RE = re.compile(
    r"\b(?:pedido|protocolo|chamado|cep|cpf|cnpj|nota(?: fiscal)?|codigo|rastreio"
    r"|order|ticket|zip(?: code)?|tracking)\b(?:(?: de)? (?:numero|number|no|n[º°.]?|e|is))?"
    # "O prazo do pedido é 3 dias" is a deadline, not an order number.
    r"[\s:#]*\d[\d./-]*(?![\d./-])(?!\s*(?:%|(?:x|h|hs|min|minutos?|horas?|dias?|semanas?|mes"
    r"|meses|anos?|uteis|reais|por cento|minutes?|hours?|days?|business|weeks?|months?|years?"
    r"|percent|dollars?)\b))"
)
# "Vou verificar os 2 itens", but not "aceitamos até 8 itens".
_COUNT_RE = re.compile(
    r"(?<!ate )(?<!up to )\b\d{1,2} (?:itens|produtos|pedidos|items|products|orders)\b"
)

_TROUBLE = (
    r"(?:ocorrido|acontecido|transtornos?|demora|espera|atraso|inconvenientes?|incomodo"
    r"|problema|situacao|confusao)(?: com (?:o |a )?(?:seu |sua )?(?:pedido|compra|entrega))?"
)
_QUESTIONS = r"(?:duvidas?|perguntas?|coisa|ajuda|informacao)"

# Must fill a whole clause, so none of these can carry a fact along.
_SMALL_TALK_RE = re.compile(
    r"(?:(?:e|and) )?(?:"
    + "|".join(
        [
            # agreement and connectives
            r"claro(?: que sim)?|sem duvida|certamente|com certeza|certo|perfeito|otimo",
            r"maravilha|legal",
            r"entendi(?:do)?|entendo|combinado|beleza|ok|okay|sem problemas?|sure|of course",
            r"absolutely|certainly|great|perfect|got it|understood|no problem",
            r"alem disso|enquanto isso|no mais|so para confirmar|just to confirm",
            r"por favor|please|poxa|puxa|vamos la",
            r"(?:so )?um (?:momento|instante|minuto|minutinho)(?: por favor)?|deixa comigo",
            r"one moment(?: please)?",
            # how are you
            r"tudo (?:bem|bom|certo|otimo)(?: sim)?(?: por aqui)?(?: (?:com|por ai)(?: voce| vc)?)?",
            r"como (?:vai|esta)(?: voce)?",
            r"(?:e |para )?(?:voce|vc)(?: tambem)?|como voce esta|how are you(?: doing)?(?: today)?",
            r"espero que (?:sim|(?:voce |vc |tudo )?esteja (?:tudo )?(?:bem|otim[oa])(?: com voce)?)",
            r"(?:i )?hope (?:you['’]re|you are)(?: doing)? well",
            r"(?:i )?hope you['’]re having an? (?:great|good|nice|lovely) (?:day|week|weekend)",
            # pleasure and praise
            r"(?:e|foi|sera) um prazer(?: (?:te |lhe )?(?:ajudar|atender|falar com)(?: voce)?)?",
            r"prazer(?: em (?:te |lhe )?(?:ajudar|atender|conhecer|falar com)(?: voce)?)?",
            r"que bom (?:falar com|ter|ver|receber) (?:voce|vc)(?: (?:por )?aqui| de volta)?",
            r"que bom que (?:voce )?(?:gostou|entrou em contato|deu certo)",
            r"(?:otima|boa) pergunta|(?:great|good) question",
            r"(?:it['’]s )?(?:nice|good|great) to (?:hear from|meet|see) you",
            # empathy and apologies
            r"(?:fique|pode ficar) tranquil[oa]|nao se preocupe|don['’]t worry",
            r"entendo (?:a )?(?:sua )?(?:preocupacao|frustracao|situacao|duvida)",
            r"i (?:completely |totally )?understand(?: your (?:concern|frustration))?",
            r"we appreciate your (?:business|patience|interest|feedback)",
            r"(?:(?:me |nos )?desculp[ea]m?(?:-me|-nos)?|(?:peco |pedimos )?desculpas|perdao)"
            rf"(?: (?:o|a|pel[oa]s?|qualquer) {_TROUBLE})?",
            r"(?:eu )?(?:sinto|sentimos|lamento|lamentamos)(?: muito)?"
            rf"(?: (?:o|a|pel[oa]s?) {_TROUBLE}| por isso)?",
            r"(?:(?:i['’]m|we['’]re|i am|we are) )?(?:so |very |really )?sorry"
            r"(?: to hear (?:that|this)| about (?:that|this)"
            r"| for (?:the|any) (?:delay|wait|trouble|inconvenience|confusion|issue))?",
            r"(?:(?:we|i) (?:sincerely )?apologi[sz]e|(?:our |my )?(?:sincere )?apologies)"
            r"(?: for (?:the|any) (?:delay|wait|trouble|inconvenience|confusion|issue))?",
            # offers of help
            r"(?:(?:como|em que) )?posso (?:te |lhe )?ajudar(?: sim)?(?: (?:em|com))?"
            r"(?: (?:algo|mais|alguma|outra|coisa))*(?: hoje)?",
            r"(?:precisa de )?(?:algo mais|mais (?:algo|alguma coisa|ajuda))",
            r"(?:is there )?anything else(?: i can (?:help(?: you)? with|do for you))?",
            r"(?:vou|vamos|posso)(?: te| lhe)? (?:ajudar|explicar)"
            r"(?: (?:voce|vc|direitinho))?(?: com isso| nisso)?",
            r"(?:i['’]m |we['’]re |i['’]d be )?(?:happy|glad) to help(?: you)?(?: with that)?",
            r"let me help(?: you)?(?: with that)?|i can help(?: you)?(?: with that)?",
            r"(?:ja )?(?:te )?(?:retorno|volto|respondo)(?: ja| em breve| em instantes)?",
            r"(?:i['’]ll )?get back to you(?: soon| shortly)?",
            # closings
            r"espero ter (?:te )?ajudado|espero que (?:isso )?(?:ajude|tenha ajudado)",
            r"(?:i )?hope (?:this|that|it) helps",
            r"(?:(?:se|caso)(?: voce)? (?:tiver|tenha|precisar|precise)(?: de)? |para |em caso de )?"
            rf"(?:qualquer|alguma|outras?|mais(?: alguma)?)(?: outra)? {_QUESTIONS}"
            r"(?: (?:(?:e so|basta|pode)(?: me| nos)? (?:chamar|avisar|falar|perguntar)"
            r"|(?:estou|estamos) (?:a disposicao|(?:por )?aqui)))?",
            r"(?:e so|so|basta|pode)(?: me| nos)? (?:chamar|avisar|falar|perguntar"
            r"|mandar mensagem)(?: aqui| por aqui)?",
            r"qualquer coisa(?: e so chamar| me chama(?: aqui)?)?",
            r"atenciosamente|(?:kind|best) regards|happy shopping|no worries",
            r"(?:se|caso|sempre que) (?:precisar|precise)(?: e so chamar)?",
            r"(?:estou|estamos|fico|ficamos|sigo|seguimos|permaneco|permanecemos) (?:sempre )?"
            r"(?:a (?:sua )?disposicao|(?:por )?aqui(?: (?:para (?:te )?ajudar|se precisar))?)",
            r"(?:please )?(?:let me know|feel free to (?:ask|reach out|message us(?: anytime)?)"
            r"|just ask)"
            r"(?: if you (?:need|have) (?:anything(?: else)?|any(?: other| more)? questions"
            r"|(?:more|any) help))?",
            r"if you (?:need anything(?: else)?|have any(?: other| more)? questions)",
            r"tenha um dia (?:maravilhoso|otimo|lindo|abencoado)|bom descanso|boas compras",
            r"(?:(?:tenha|desejo|desejamos)(?: a voce| te)? )?(?:um |uma )?"
            r"(?:otim[oa]|bom|boa|excelente|lind[oa]) "
            r"(?:dia|tarde|noite|semana|(?:final|fim) de semana|feriado)(?: (?:para|pra|a) (?:voce|vc))?",
            r"have an? (?:great|nice|good|lovely|wonderful|amazing) "
            r"(?:day|one|evening|afternoon|week|weekend)",
            r"volte sempre|conte (?:sempre )?(?:conosco|comigo|com a gente)",
            r"ate (?:logo|mais|breve|a proxima)|take care",
            r"enjoy your (?:day|purchase|weekend)",
        ]
    )
    + ")"
)

# A name is only recognised right after courtesy. Unfolded: capitals matter.
_TITLE = (
    r"(?:(?:[Ss]ra?|[Dd]ra?|Mrs?|Ms)\.?|[Ss]enhora?|[Dd]ona|[Ss]eu|[Qq]uerid[oa]"
    r"|[Pp]rezad[oa]|[Dd]ear|[Dd]outora?|[Pp]rof(?:essora?|a?\.)|[Ff]am[ií]lia)"
)
_UPPER = r"[A-ZÀ-ÖØ-Þ]"
# "Olá, Aceitamos Bitcoin": a verb in the first person plural is no name.
_NAME_WORD = (
    r"(?!\w{2,}[aeiAEI](?:mos|MOS)\b)"
    rf"(?:{_UPPER}\.|{_UPPER}[^\W\d_]+(?:['’-][^\W\d_]+)*)"
)
_NAME_RE = re.compile(
    rf"(?:{_TITLE}\s+)?{_NAME_WORD}(?:\s+(?:(?:d[aeo]s?|e|and)\s+)?{_NAME_WORD}){{0,4}}(?!\w)"
)
_FIRST_NAME_RE = re.compile(rf"(?:{_TITLE}\s+)?{_NAME_WORD}(?!\w)")

# -- clauses ------------------------------------------------------------------

# Separators inside figures and domains ("1.500", "10:30", "loja.com") do not
# end a clause. An emoji does: on WhatsApp it often replaces the full stop.
_HARD = (
    r"[!?…|•\n\u2028\u2029\u2190-\u21ff\u2300-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]"
    r"|(?<!\b[SD]r)(?<!\b[SD]ra)\.(?!\w)|(?<=[a-zß-ÿ])\.(?=[A-ZÀ-ÖØ-Þ])"
)
# "bem-vindo(a)" is one word, and "2)" is a list marker.
_SOFT = r"[,;:](?!\d)|\((?![oa]s?\))|(?<!\([oa])(?<!\([oa]s)(?<!\d)\)|\s[-–]+(?=\s)|—|–(?!\d)"
_BREAK_RE = re.compile(rf"(?:(?:{_HARD}|{_SOFT})[\s*_\ufe0f\u200d]*)+")
_HARD_RE = re.compile(_HARD)
_SYMBOLS_RE = re.compile(r"(?:[^\w$€£]|_)*")

# -- questions ----------------------------------------------------------------

# Openings that make a question of what follows, not of a statement.
_ASKS_RE = re.compile(
    r"(?:(?:em|de|com|sobre|para|a|por) )?(?:qual|quais|quant[oa]s?(?! (?:a|ao|as|aos)\b))\b"
    r"|(?:em|de|com|por) que\b|que (?:tamanho|cor|dia|horas?|horario|produto|modelo)\b"
    r"|o que (?:voce|vc|aconteceu|houve)\b"
    r"|(?:(?:voce|vc) )?(?:quer(?! dizer)|prefere|deseja|gostaria"
    r"(?! de (?:(?:te|lhe) )?(?:informar|avisar|lembrar|dizer|contar|confirmar|esclarecer"
    r"|destacar|reforcar|ressaltar|comunicar)))\b"
    r"|(?:(?:voce|vc) )?(?:pode|poderia|consegue) (?:informar|confirmar"
    r"|(?:me|nos) (?:informar|dizer|passar|mandar|enviar|confirmar|contar|explicar|falar))\b"
    r"|(?:which|why|what (?:is|are|was|do|does|would|can you|size|colou?r|time|kind)|what['’]s)\b"
    r"|how (?:can|may|much|many|long|do|does|about|is|are|was)\b"
    r"|(?:would|could|do|does|did|are|is|shall|should|can|may) (?:you|your|we|i|it|that|there)\b"
)
# "Garantia Vitalícia, quer contratar?": an offer, so what precedes it names nobody.
_OFFERS_RE = re.compile(r"(?:(?:voce|vc) )?(?:quer|prefere|deseja|gostaria)\b|would\b|shall\b")
# "Se o pedido atrasou, quer que eu verifique?": a condition asserts nothing.
_CONDITION_RE = re.compile(
    r"(?:se|caso|quando|antes|depois|assim que|if|when|once|before|after)\b"
    r"|(?:para|pra) (?:eu |te |lhe )?(?!qualquer\b)[^\W\d_]+[aei]r\b"
)
# "Sobre a troca do produto, qual o número?": nor does naming the subject.
_TOPIC_RE = re.compile(
    r"(?:para|pra|sobre|quanto (?:a|ao|as|aos)|em relacao (?:a|ao|as|aos)|for|about|regarding)"
    r"(?: (?:o|a|os|as|seus?|suas?|ess[ea]|est[ea]|your|the|this)){0,2}"
    r" [^\W\d_]+(?: d[aeo]s?(?: (?:seu|sua))? [^\W\d_]+)*"
)

# A tag with no comma before it. Most assert what precedes them, unless they
# complete a verb ("está ok?"). The rest are plain questions ("chegou certo?")
# except after a figure ("3 dias certo?").
_TAG_RE = re.compile(
    r"\s(?:(?P<clear>ne|ta|viu|ta bom|ta certo|ok|okay|tudo bem|combinado|beleza"
    r"|is that (?:ok|okay|alright|right|correct))"
    r"|certo|correto|pode ser|sim|nao e|entendeu|right|correct|alright)$"
)
_INCOMPLETE_RE = re.compile(
    r"\b(?:voce|vc|ja|esta|estao|tudo|fica|ficou|ficaram|chegou|chegaram|veio|vieram|foi|foram|deu"
    r"|is|are|was|were|everything|arrived?)$"
)


# -- replies that only say yes ------------------------------------------------

_YES_RE = re.compile(
    r"(?:sim|claro|com certeza|certamente|sem duvidas?|sem problemas?"
    r"|yes|sure|of course|absolutely|certainly|definitely|no problem)(?: que sim)?"
    r"|(?:\w+ ){1,3}sim|sim(?: \w+){1,3}"
)
# "Claro! Um momento." and "Claro! Como posso ajudar?" have not answered yet.
_NOT_YET_RE = re.compile(
    r"(?:so )?um (?:momento|instante|minut)|one moment|deixa comigo|vou\b|let me\b"
    r"|como posso|em que posso|how (?:can|may) i"
)
_MORE_HELP_RE = re.compile(r"\b(?:algo mais|mais alguma|alguma duvida|anything else)\b")


def _fold(text: str) -> str:
    """Lowercase without accents, keeping every character at its offset."""
    return "".join(unicodedata.normalize("NFD", ch)[0].lower()[0] for ch in text)


def _has_figure(folded: str) -> bool:
    return any(ch.isdigit() for ch in _REFERENCE_RE.sub("", folded))


def claim_text(sentence: str) -> str:
    """The part of a sentence that asserts something, or an empty string.

    Always a slice of the (NFC-normalised) sentence: nothing is rewritten.
    """
    text = unicodedata.normalize("NFC", sentence or "")
    folded = _fold(text)
    # Each break: where a clause ends, where the next begins, and whether the
    # break also ends a sentence.
    breaks = [
        (m.start(), m.end(), bool(_HARD_RE.search(m.group()))) for m in _BREAK_RE.finditer(text)
    ]
    start = _skip_opening(text, folded, breaks)
    end = _drop_closing(text, folded, breaks, start)
    return text[start:end].strip()


def is_bare_yes(answer: str) -> bool:
    """Whether a reply says yes and nothing else ("Claro, sem problemas!").

    Alone, each of those phrases is courtesy. As the whole reply to "posso
    cancelar sem pagar?" they grant something, with no source behind it.
    """
    yes = False
    for part in _BREAK_RE.split(unicodedata.normalize("NFC", answer or "")):
        clause = _trimmed(_fold(part))
        if _NOT_YET_RE.match(clause):
            return False
        if _YES_RE.fullmatch(clause):
            yes = True
        elif not (
            len(clause.split()) <= 2
            or _SMALL_TALK_RE.fullmatch(clause)
            or _MORE_HELP_RE.search(clause)
        ):
            return False
    return yes


def _skip_opening(text: str, folded: str, breaks: list[tuple[int, int, bool]]) -> int:
    """Offset where the greeting, thanks and small talk are over."""
    size = len(text)
    clauses = iter([*breaks, (size, size, True)])
    clause_end, clause_next, hard = next(clauses)
    last = _trim(folded, 0, clause_end)
    start = 0
    while True:
        pos = _SYMBOLS_RE.match(text, start).end()
        if pos >= size:
            return size
        while clause_end <= pos:
            clause_end, clause_next, hard = next(clauses)
            last = _trim(folded, pos, clause_end)

        name_re: re.Pattern[str] | None = None if hard else _NAME_RE
        same_clause = False
        if match := _GREETING_RE.match(folded, pos):
            start = match.end()
            same_clause = start < last
        elif _SMALL_TALK_RE.fullmatch(folded, pos, last):
            start = clause_next
            # "Claro, Maria!" is a name, "Claro, Visa e Mastercard!" is a claim.
            name_re = None if hard else _FIRST_NAME_RE
        elif match := _OPEN_COURTESY_RE.match(folded, pos):
            more = _NEW_STATEMENT_RE.search(text, match.end(), clause_end)
            courtesy = folded[pos : more.start() if more else clause_end]
            if _has_figure(_COUNT_RE.sub("", courtesy)):
                # "Obrigado pelo contato o prazo é de 3 dias"
                return _COMPLEMENT_RE.match(folded, match.end()).end()
            start = more.end() if more else clause_next
            if more:
                continue
        elif match := _LEAD_IN_RE.match(folded, pos):
            start = match.end()
            same_clause = start < last
        else:
            return pos if start else 0

        # A name follows on ("Olá Maria", "Obrigado, Maria"), but not after a
        # full stop or an emoji: "Olá! 😊 Aceitamos Bitcoin" names nobody.
        if same_clause:
            name_re = _NAME_RE
        if name_re:
            name = name_re.match(text, _SYMBOLS_RE.match(text, start).end())
            # After a comma it must stand alone: "Olá, Frete grátis!"
            if name and (same_clause or _stands_alone(text, name.end())):
                start = name.end()


def _stands_alone(text: str, end: int) -> bool:
    # "Olá, Prazo: 3 dias" labels a fact; it greets nobody.
    following = _SYMBOLS_RE.match(text, end)
    return following.end() == len(text) or bool(following.group().strip(" *_:-–—"))


def _drop_closing(text: str, folded: str, breaks: list[tuple[int, int, bool]], start: int) -> int:
    """Offset where a closing question or courtesy begins."""
    end = len(folded)
    pending = [b for b in breaks if b[0] > start]
    while True:
        last = _trim(folded, start, end)
        while pending and pending[-1][0] >= last:
            pending.pop()
        if last <= start:
            return start
        clause_start = pending[-1][1] if pending else start
        clause_start = _SYMBOLS_RE.match(folded, clause_start).end()
        clause = folded[clause_start:last]

        if "?" in folded[last:end]:
            end = _statement_before_question(text, folded, pending, start, clause_start, last)
        elif pending and (
            _SMALL_TALK_RE.fullmatch(clause)
            or (
                _OPEN_COURTESY_RE.match(clause)
                and not _NEW_STATEMENT_RE.search(text, clause_start, last)
                and not _has_figure(clause)
            )
        ):
            end = pending[-1][0]
        else:
            return end


def _statement_before_question(
    text: str,
    folded: str,
    breaks: list[tuple[int, int, bool]],
    start: int,
    tail_start: int,
    last: int,
) -> int:
    """Offset where the statement made before a closing question ends."""
    hard = next((b for b in reversed(breaks) if b[2]), None)
    begin = _SYMBOLS_RE.match(folded, hard[1] if hard else start).end()
    # Keeps the previous "?", if any, in sight of the next pass.
    all_question = hard[1] if hard else start

    tag = _TAG_RE.search(folded, tail_start, last)
    if tag:
        said = folded[begin : tag.start()]
        if _has_figure(said) or (tag["clear"] and not _INCOMPLETE_RE.search(said)):
            return tag.start()
    if not breaks or breaks[-1] is hard:
        return all_question

    # Something precedes the question. It is a statement unless it is plainly
    # not one: when in doubt, it gets checked.
    lead_end = breaks[-1][0]
    lead, tail = folded[begin:lead_end], folded[tail_start:last]
    items = [_trimmed(_fold(item)) for item in _BREAK_RE.split(text[begin:lead_end])]
    asks = _ASKS_RE.match(lead)
    figure = _has_figure(lead)
    if re.search(r" (?:ou|or) ", tail) and (asks or not figure or _has_figure(tail)):
        # "Tamanho 38, 39 ou 40?", but not "Frete: R$ 19, pix ou cartão?"
        listed = items[1:] if asks else items
        if not _ASKS_RE.match(tail) and all(len(item.split()) <= 2 for item in listed):
            return all_question
    if asks and tail in ("por favor", "please"):
        return all_question
    if figure:
        return lead_end
    if asks:
        return all_question
    if len(items) > 1:
        return lead_end
    if tail in ("por favor", "please") or _FIRST_NAME_RE.fullmatch(text, tail_start, last):
        return all_question  # "Ficou alguma dúvida, Maria?"
    if _ASKS_RE.match(tail) and not _OFFERS_RE.match(tail):
        name = _NAME_RE.match(text, begin)
        if name and name.end() >= _trim(folded, begin, lead_end):
            return all_question  # "Maria Silva, qual o número do pedido?"
    # "Se cancelar no dia devolvemos tudo, tá?" asserts; the tag asks nothing.
    if _TAG_RE.fullmatch(f" {tail}") or _SMALL_TALK_RE.fullmatch(tail):
        return lead_end
    if _CONDITION_RE.match(lead) or _TOPIC_RE.fullmatch(items[0]):
        return all_question
    return lead_end


def _trimmed(text: str) -> str:
    return text.strip(" *_-")


def _trim(folded: str, start: int, end: int) -> int:
    """Offset just past the last letter or digit in a span."""
    while end > start and not folded[end - 1].isalnum():
        end -= 1
    return end
