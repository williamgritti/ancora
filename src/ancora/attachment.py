"""Tells which figure of a source belongs to what.

"Standard delivery takes 12 business days" passes a guard that only looks for the
number when the page says "Standard: 5 business days. North region: 12 business days".

So each figure is read with what it is said of: the words of its clause, the title or
the question above it, the sentence before ("The express option is faster. It takes 2
days.") or its row in a table. A figure of a reply is misplaced when the page gives
another one of the same kind that fits the words of the reply clearly better.

Nothing here knows that "bike" is "bicycle". When the words do not tell two figures
apart, the figure of the reply stands.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Collection, Iterator, Mapping, NamedTuple, Sequence

from .textutil import (
    EMOJI,
    STOPWORDS,
    canonical_number,
    normalize,
    plain_words,
    stem,
    tokenize,
)
from .types import Chunk

__all__ = ["Entry", "Misplaced", "misplaced_figures", "read_entries"]

# How surely a word belongs to a figure.
_SURE = 1.0
_NEAR = 0.5  # in its sentence, where it may be about another figure, or in the one before
_FAR = 0.25  # further up the paragraph

# How much better than its own line the line of another figure has to fit the reply. A
# word that only one line has counts 1, and less the more of them have it.
_MARGIN = 0.5 - 1e-9
_OTHER_UNIT = 1.0  # the same for "2 hours" against "3 days", which may be about two things
# Less will do if the reply has all that sets the other line apart: "long-haul flights:
# 60 minutes" against "European flights: 40 minutes".
_SHARE = 0.75

_MONEY, _PERCENT, _CLOCK = "money", "percent", "clock"
_TIME = {
    word: unit
    for unit, words in {
        "minute": "minuto minutos minute minutes min mins minuti",
        "hour": "hora horas hour hours h hs hrs ora ore",
        "day": "dia dias diaria diarias day days giorno giorni"
        " noite noites noche noches night nights",
        "week": "semana semanas week weeks settimana settimane",
        "month": "mes meses month months mese mesi",
        "year": "ano anos year years anno anni",
    }.items()
    for word in words.split()
}
_LENGTHS = {"minute": 1, "hour": 60, "day": 1440, "week": 10080, "month": 43200, "year": 518400}
_MEASURES = {
    word: words.split()[0]
    for words in (
        "kg kgs quilo quilos kilo kilos",
        "g grama gramas gram grams gramos grammi",
        "lb lbs",
        "km kms quilometro quilometros kilometro kilometros kilometers chilometri",
        "m metro metros meter meters metri",
        "l litro litros liter liters litre litres litri",
        "gb giga gigas gbps",
        "mb mega megas mbps",
        "degree degrees grau graus grado grados gradi oc °",
        *"mg oz cm mm mi ml tb kb kw kwh kva w v m2 m3".split(),
    )
    for word in words.split()
}
_UNITS = (
    _TIME
    | _MEASURES
    | dict.fromkeys(
        "real reais dollar dollars euro euros pesos usd eur brl gbp r$ us$ $ € £".split(), _MONEY
    )
)
# "por mês", "monthly": what a price is for.
_RATES = _TIME | {
    word: unit
    for unit, words in {
        "hour": "hourly",
        "day": "daily nightly diario",
        "week": "semanal weekly",
        "month": "mensal mensais mensalidade monthly mo mensual mensile",
        "year": "anual anuais anuidade yearly annual annually yr",
    }.items()
    for word in words.split()
}
_COLUMNS = (  # what the figures of a table are when only the title of the column says it
    (_MONEY, r"[$€£]|preco|price|valor|mensalidade|custo|cost|\bfee|precio|prezzo|taxa|tarifa"),
    (_PERCENT, "%"),
    ("day", r"\b(?:dias|days|giorni)\b"),
    ("hour", r"\b(?:horas|hours|ore)\b"),
    ("minute", r"\b(?:minutos|minutes|minuti|dura[ct]\w+)\b"),
    ("month", r"\b(?:meses|months|mesi)\b"),
)

# Words that do not tell one figure from another.
_PLAIN = frozenset(
    """
    cada todo toda todos todas pronta prontos prontas precos prazos
    muito muita ola claro durante during duracao duracion durata duration
    posso puedo puede puedes devo deve debo debe quero queria quiero vou voy ir
    could must need want going
    cobramos cobra cobram charge charges charged
    am pm each every one yes sim si ok prices much many how long what which if me my does did
    there then here please some any been being
    y en hay tambien muy su sus si cuanto cuanta cuantos cuantas
    hasta desde ya tiene tienen cuesta cuestan
    di sulla ed tra fra piu anche ci ha hai quanto quanta quanti
    quante quello quella questo questa costa costano fino entro dal dalla dall dai dagli
    alla alle allo agli ai all dell nei negli nell sull ne mi ti vi ogni lavorativi lavorativo
    """.split()
) | frozenset(_UNITS.keys() - {"giga", "gigas", "mega", "megas"})
# Generic elsewhere, but they tell one line of a price list from another.
_NAMES = frozenset("total media medio casa acima abaixo over under menos more".split())
_AVERAGE_RE = re.compile(
    r"\b(?:(?:em|en|in) media|(?:tempo|prazo|tiempo|tempi) medio|on average|at (?:least|most)"
    r"|(?:never|no|not)(?: \w+)? (?:more|less) than|(?:nunca|nao|no|non)(?: \w+)? menos)\b"
)
# One thing under several words, in any of the languages.
_SAME = {
    word: f"<{same}>"
    for same, words in {
        "before": "before antes prima",
        "without": "without sem sin senza",
        "after": "after depois apos despues dopo",
        "other": "demais outras outros restantes resto other others rest else otras otros"
        " altri altre",
        "free": "free gratis gratuito gratuita gratuitos gratuitas gratuiti gratuite",
        "closed": "closed fechado fechada fechados fechadas cerrado cerrada chiuso chiusa",
    }.items()
    for word in words.split()
}
# The days and the months, and how they are shortened: "Mon-Fri" has the Tuesday too.
_CYCLES = tuple(
    tuple(tuple(names.split("/")) for names in cycle.split())
    for cycle in (
        "monday/mon tuesday/tue/tues wednesday/wed/weds thursday/thu/thur/thurs friday/fri"
        " saturday/sat sunday/sun",
        "segunda/seg terca/ter quarta/qua quinta/qui sexta/sex sabado/sab domingo/dom",
        "lunes/lun martes/mar miercoles/mie/mier jueves/jue viernes/vie sabado/sab domingo/dom",
        "lunedi/lun martedi/mar mercoledi/mer giovedi/gio venerdi/ven sabato/sab domenica/dom",
        "january/jan february/feb march/mar april/apr may june/jun july/jul august/aug"
        " september/sep/sept october/oct november/nov december/dec",
        "janeiro/jan fevereiro/fev marco/mar abril/abr maio/mai junho/jun julho/jul agosto/ago"
        " setembro/set outubro/out novembro/nov dezembro/dez",
        "enero/ene febrero/feb marzo/mar abril/abr mayo/may junio/jun julio/jul agosto/ago"
        " septiembre/sep/sept octubre/oct noviembre/nov diciembre/dic",
        "gennaio/gen febbraio/feb marzo/mar aprile/apr maggio/mag giugno/giu luglio/lug"
        " agosto/ago settembre/set ottobre/ott novembre/nov dicembre/dic",
    )
)
_IN_FULL = {  # not "mar", which is the sea too
    short: names[0]
    for cycle in reversed(_CYCLES[:4])
    for names in cycle
    for short in names[1:]
    if short != "mar"
} | {"lunedi": "lunes", "sabato": "sabado", "domenica": "domingo"}
_DAY_OR_MONTH = "|".join(sorted({x for c in _CYCLES for y in c for x in y}, key=len, reverse=True))
_SPAN_RE = re.compile(
    rf"\b({_DAY_OR_MONTH})(?:s|-feiras?)?\.?\s*(?:[-–—]|\b(?:a|to|through|thru|till?|until|al|ao|ate"
    rf"|as|hasta|fino a)\b)\s*({_DAY_OR_MONTH})(?:s|-feiras?)?\b"
)
_ALL_WEEK_RE = re.compile(
    r"\b(?:(daily|every ?day|7 days a week)|(todos os dias|diariamente|7 dias por semana)"
    r"|(todos los dias|7 dias a la semana)|(tutti i giorni|ogni giorno|7 giorni su 7))\b"
)
_OTHER = "<other>"  # "the other regions" says which only by the lines around it
_LETTER_RE = re.compile(  # not the "A" of "A taxa"
    r"(?<![\w'’&.-])(?:[B-DF-HJ-NP-Z]|(?<=[a-zà-ÿ] )[AEO]|AM|PM)(?![\w'’&.$-])"
)
_SHORT_WEEK_RE = re.compile(r"\bL\s?(?:[-–]|a)\s?V\b")
# One word in "check-in" and "check in", and in "e-bike".
_JOINED_RE = re.compile(
    r"\b(check|drop|pick|sign|log)[- ](in|out|off|up)\b|\b([a-z])-(?=[a-z]{3})"
)
_CODE_RE = re.compile(r"\b(?![mk]\d\b|\d+[hx])(?:[a-z]{1,3}\d{1,3}|\d{1,2}[a-z])\b")  # "A4", "B2"
_PLURALS = (
    *(("oes", "ao"), ("aes", "ao"), ("ais", "al"), ("eis", "el"), ("ois", "ol"), ("uis", "ul")),
    *(("ies", "y"), ("ens", "em")),
)

_FIGURE_RE = re.compile(
    r"(?:(?P<currency>R\$|US\$|[$€£]|\b(?:USD|EUR|GBP|BRL|CHF|SGD|AUD|CAD|MXN|ARS|CLP|COP)\b)\s*)?"
    r"(?<![^\W_])(?P<number>\d{1,3}(?:[ \xa0\u202f]\d{3})+(?![\d.])(?:,\d+)?|\d+(?:[.,]\d+)*)"
    r"(?:\s*(?:(?P<money>[€£])|(?P<percent>%|por\s*cento\b|percent\b|per\s*cento\b)))?",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(
    r"(?P<hour>\d{1,2})(?:(?::|h|\.(?=\d\d\s?[ap]\.?\s?m\b))(?P<minute>\d\d)(?:\s?h\b)?(?!\d)|(?P<h>\s?h\b))?"
    r"(?P<half>\s?[ap]\.?\s?m\b\.?)?",
    re.IGNORECASE,
)
_LASTS_RE = re.compile(  # "2 h 20 min"
    r"(\d{1,2})\s?h(?:oras?|ours?)?\s?(?:(?:e|and|y)\s)?(\d\d?)\s?min(?:utos?|utes?)?\b"
    r"|(\d{1,2})h(\d\d)(?=\s+(?:de|of)\s+"
    r"(?!segunda|ter[cç]a|quarta|quinta|sexta|s[aá]bado|domingo|hoje|amanh|lunes|martes|mi[eé]r"
    r"|jueves|viernes|todos))",
    re.IGNORECASE,
)
_LASTING_RE = re.compile(  # "leva 2h40" is not a time of the day
    r"\b(?:dura|duram|duracao|duracion|durata|duration|leva|levam|demora|demoram|tarda|tardan"
    r"|takes?|lasts?|em|por)[:\s]+(?:(?:cerca de|about|around)\s+)?$"
)
# "às 8 horas" is a time of the day, "8 horas" is not.
_AT_RE = re.compile(r"\b(?:as|das|las|alle|dalle|at|from|until|till)\s+$")
# "aberto até 18h", "abre 9h", but not "em até 24h" nor "até 12h antes"
_OPEN_RE = re.compile(
    r"(?<!em )(?<!en )(?<!de )(?<!in )\b(?:ate|hasta|a partir d[eao]s?|desde|abr\w+|fech\w+"
    r"|cierr\w+|encerr\w+)\s+$"
)
# After a colon, "até 12h" is a deadline ("Boleto: até 12h"), but for "Sábado: até 12h".
_COLON_RE = re.compile(r": (?:ate|hasta|fino alle) +$")
_HOURS_RE = re.compile(rf"\b(?:{_DAY_OR_MONTH}|horario|atend\w+|aten[dc]\w+|abert[oa]|abiert[oa])")
_BEFORE_RE = re.compile(r"\s*(?:antes|depois|ap[oó]s|despu[eé]s|d[eo]\b|por\b|/)", re.IGNORECASE)
_ALWAYS_RE = re.compile(r"(?<![\d/])24\s?[/x]\s?7(?![\d/])")
_UNIT_RE = re.compile(  # "one (1) hour", "10 (dez) dias"
    r"(?:\)|\s*\([^()\d]{2,25}\))?[ \t-]*(?:(?:business|working)\s+)?([^\W\d_]+[23]?|°)",
    re.IGNORECASE,
)
_CALLED_RE = re.compile(r"([^\W\d_]{3,})\s+(?:n[ºo°]\.?\s*|(?:of|de|di)\s+)?$")  # "Zona 2"
# "Até 10 kg" is not "acima de 10 kg".
_UP_TO_RE = re.compile(
    r"\b(?:ate|up to|under|below|less than|menos de|hasta|fino a|no more than|max\.?)\s+"
    r"(?:(?:os?|as?|the|[lu]?os|i)\s+)?$"
)
_NAMED_RE = re.compile(r"[^\W\d_]\W? [A-ZÀ-ÖØ-Þ][^\W\d_]{2,} $")  # "in Zone 2"

_AT = r"(?:(?:o|as|às|a\s+las|the|at)\s+)?"
_TO_RE = re.compile(
    rf"\s*(?:a|à|às|até|to|e|ou|or|and|y|o|alle|hasta|-|–|—|/)\s*{_AT}", re.IGNORECASE
)
_AND_RE = re.compile(rf"\s*(?:,|,?\s*(?:e|ou|or|and|y|o)\b)\s*{_AT}", re.IGNORECASE)
_BETWEEN_RE = re.compile(rf"\b(?:entre|between|tra|fra|from|das?|de|dalle)\s*{_AT}$", re.IGNORECASE)

# What ends a clause, best first.
_BUT_RE = re.compile(
    r";|•|\s/\s|(?:,\s*)?\b(?:enquanto|mas|já|contra|while|whereas|but|against|versus|vs"
    r"|instead of|rather than|em vez de|en vez de|en lugar de|al posto di"
    r"|mientras|pero|ma|mentre|invece)\b",
    re.IGNORECASE,
)
_ALSO_RE = re.compile(
    r"(?:,\s*)?\b(?:e|and|y|ou|or|o|ed)\b\s*(?!(?:mais|more|más|più|less|menos|meno)\b)",
    re.IGNORECASE,
)
_COMMA_RE = re.compile(r",(?!\s*(?:que|which|that|che)\b)|[–—]", re.IGNORECASE)
_ASIDE_RE = re.compile(r"\([^()]*\)")
# "$300 for Economy and Compact cars, $500 for SUVs"
_FIRST_WORD_RE = re.compile(r"\W*(for|para)\b")
_AFTER_RE = re.compile(r"(?!\W*(?:e|and|y|ed|ou|or|o)\b)\s?[^,;.:()\d]{3,60}", re.IGNORECASE)
_LAST_COMMA_RE = re.compile(
    r",\s*(?:(?:e|and|y|ed)\s+)?(?:(?:de|from|das|dalle|at|às|de las|a las)\s+)?$"
)
# Nothing that names a figure: what stands between "e" and "R$ 30" in "e custa R$ 30".
# Each word once, or the time to match grows exponentially.
_LINKS = """
    about around at circa cerca for from in of to up within the a an only is are cost costs take
    takes um uma o os as da das de do dos em na nas no nos à às ao aos com por para pagam apenas só
    até é são custa sai fica leva levam cobramos un una unos unas el la en es son hasta cuesta
    cuestan il di alle dalle sono fino entro costa costano
""".split()
_LINK_RE = re.compile(rf"(?:[\s*_(:–—-]|\b(?:{'|'.join(_LINKS)})\b)*", re.IGNORECASE)
# "It does not take 12 days": what a figure is not. Not so "no more than 12 days", "no fee if
# you cancel 12 days before" and "a box that is not returned costs $55".
_BOUNDS = """
    more less than over above under longer later earlier beyond only just mais menos mas piu meno
    que passa passam excede exceed exceeds acima abaixo supera superan oltre so solo apenas until up
    ate hasta fino entro within if se si when quando cuando unless before antes prima after apos
    depois despues dopo
""".split()
_VERBS = "is are costs takes e sao custa custam leva levam es cuesta cuestan costa costano".split()
_DENIED_RE = re.compile(
    r"(?:(?:\b(?:not|cannot|never|nao|nunca|non)|n['’]t)\b|\bno(?=\s+(?:es|son|cuestan?|valen?"
    r"|tardan?|duran?|abren?|abrimos|cierran?|cobramos|incluyen?)\b))"
    rf"(?:\s+(?!(?:{'|'.join(_BOUNDS)})\b)[a-z-]+"
    rf"(?:\s+(?!(?:{'|'.join(_BOUNDS + _VERBS)})\b)[a-z-]+){{0,4}})?$"
    r"|\b(?:instead of|rather than|(?:em vez|ao inves) d[aeo]s?|en (?:vez|lugar) de|al posto d\w+"
    r"|invece d\w+|anziche)(?:\s+(?:the|o|os|as|el|los|i|gli))?$"
)
# What a reply names only to leave it out, or to compare: up to the end of the sentence if no
# other figure follows, or else up to the next comma.
_BUT_FOR = """
    except excepting exceto excepto salvo tranne eccetto excluding excluindo excluyendo exclusive
    excluído excluídos excluido excluidos escluso esclusa esclusi escluse outside fuori unless
    unlike without sem sin senza not cannot não nao non than compared besides
""".split()
_BUT_FOR_RE = re.compile(
    rf"(?:\b(?:{'|'.join(_BUT_FOR)}|fora d[aeo]s?|fuera de|(?:apart|aside) from|other than"
    r"|além d[aeo]s?|además de|oltre a\w*|do que|(?:com|con|à|a|ad) (?:exceção|excepción|eccezione)"
    r"|menos (?:para|a|o|as|os|em|n[ao]s?|el|la|los|las|en)|ao contrário|a diferen[cz]\w+"
    r"|diferente\w*|compara\w+|(?:longer|shorter|higher|lower|more|less|cheaper|maior|menor|mais"
    r"|menos|más|mayor|più) (?:in|on|for|para|n[ao]s?|en|per|que|di|del\w*))\b|n['’]t\b"
    r"|\b(?:but|mas|pero|ma|while|enquanto|mientras|mentre|(?<=, )(?:or|ou|o|oppure))\b"
    r"(?=[^.;!?\n\d()]{0,300}(?:[).;!?\n]|$)))"
    r"(?:[^.;!?\n\d()]{0,300}(?=[).;!?\n]|$)|[^,.:;!?\n\d()]*)",
    re.IGNORECASE,
)
# "It is not true that it takes 12 days", "12 days is not", "12 dias úteis não valem para".
_UNTRUE_RE = re.compile(
    r"(?:\b(?:not|nao e|no es|non e)|n['’]t) (?:true|correct|verdade|certo|correto|cierto|verdad"
    r"|correcto|vero|corretto) (?:that|que|che)\b"
)
_NOT_THAT_RE = re.compile(
    r"(?:business |working )?\w* ?(?:uteis |habiles |laborables |lavorativi )?"
    r"(?:(?:is|are|does|do)(?: not|n['’]t)|nao (?:e|sao|valem?|esta|estao)|no (?:es|son|valen?)"
    r"|non (?:e|sono|valgono|vale))\b(?=\W*$|\s*[.,;:!?)]| (?:for|the|what|true|correct|right|our"
    r"|possible|accepted|allowed|available|enough|possive\w+|aceit\w+|permitid\w+|disponive\w+"
    r"|suficiente|posible\w*|aceptad\w+|disponible\w*|possibil\w+|accettat\w+|consentit\w+"
    r"|para|o|a|no|na|certo|correto|verdade|el|la|cierto|correcto|per|il|lo|vero|corretto)\b)"
)
# "Yes, it takes 12 days": an answer, even when the customer had said 12. Not so "Yes, you
# can cancel 60 days before".
_MEASURED_RE = re.compile(
    r"^\W*(?:(?:yes|sim|s[iíì])\W*)?$"
    r"|\b(?:is|are|costs?|takes?|lasts?|has|have|get|é|são|custam?|levam?|duram?|demoram?|tem|têm"
    r"|es|son|cuestan?|tardan?|dura|tiene|tienes|è|sono|costa|costano|durano|richiede|ha|hai"
    r"|prazo|plazo|limite|límite|limit|garant[iíy]a|garanzia|warranty"
    r"|pays?|pagam?|pagan?|pagano|arrives?|chegam?|llegan?|arriva|arrivano|sai|saem|levar|demorar"
    r"|allows?|includes?|supports?|permite|inclui|comporta|incluye|include|consente"
    r"|custar|tardar|costar|within|up to|until|from|by|até|hasta|dentro de|entro|fino a|em|en|in"
    r")\s+"
    r"(?:(?:de|of|di|up to|até|hasta|fino a|about|cerca de|only|só|solo|apenas|in|em|en)\s+)*$",
    re.IGNORECASE,
)
# "$20 if you registered online and $35 if you did not": the "not" is not about the $20.
_ELIDED_RE = re.compile(
    r"(?:\b(?:not|cannot|não|si no|se no|non)|n['’]t)\s*(?=[.,;!?)]|$)"
    r"|\bwithout (?:one|it|them)\b",
    re.IGNORECASE,
)
# "€121 including VAT", "€100 plus VAT", "breakfast not included", and ", half an hour before the
# museum" at the end of a sentence: things that may have a price or a time of their own.
_EXTRA_RE = re.compile(
    r"(?<!\s),?\s{0,9}\(?\b"
    r"(?:(?<!not )(?<!no )(?<!não )(?<!non )(?:including|incl\.?|plus|incluindo|incluyendo|mais"
    r"|más|più)\s+"
    r"(?:(?:the|[oa]s?|el|la|il)\s+)?[^\W\d_]+(?:\s+(?:and|or|e|y|ou|o)\s+[^\W\d_]+)?"
    r"(?=\s*(?:[.,;)\n]|$))"
    r"|(?:with|com|con)\s+(?:o\s+|el\s+|l['’])?"
    r"(?:vat|tax(?:es)?|iva|impostos?|taxas?|impuestos?|imposte)\b"
    r"|[^\W\d_]+(?:\s+(?:and|or|e|y|ou|da|de|di|del)\s+[^\W\d_]+){0,2}\s+"
    r"(?:(?:not|não|no|non)\s+)?"
    r"(?:included|incluíd[oa]s?|incluid[oa]s?|inclus[oaie]s?|compres[oaie]|à parte|aparte)\b)\)?"
    r"|,\s*[^.,;:!?\n\d()]{0,200}\b(?:before|after|(?:earlier|later) than|antes d[aeo]s?"
    r"|depois d[aeo]s?|después de|prima d\w+|dopo)\s[^.,;:!?\n\d()]{0,200}(?=[.!?\n]|$)",
    re.IGNORECASE,
)
_OVER_RE = re.compile(  # "After the trial period, it costs $49"
    r"\b(?:depois|ap[oó]s|passad[oa]s|after|despu[eé]s|dopo)\b([^,.;:]{3,60})(?:,|[.;]?(?:\s|$))",
    re.IGNORECASE,
)
_NEGATED_RE = re.compile(r"\b(?:not|não|no|non)\b", re.IGNORECASE)
_EVERY_RE = re.compile(
    r"\b(?:qualquer|any|all|cualquier|qualsiasi|qualunque|tod[oa]s (?:[oa]s|l[oa]s)"
    r"|tutt[ie] (?:i|gli|le))\s+(?!dias?\b|d[ií]as\b|days?\b|giorni\b|time\b)([^\W\d_]+)",
    re.IGNORECASE,
)
_FROM_RE = re.compile(r"\b(?:de|da|from)\s+$", re.IGNORECASE)
_INTO_RE = re.compile(r"^[^,.;\d]*\s(?:para|a|to)\s+$", re.IGNORECASE)
_CHANGE_RE = re.compile(  # "It brings the excess down from $3,000 to $800"
    r"\b(?:reduz\w*|cai|caem|baix\w+|diminu\w*|sobe\w*|aument\w*|passa\w*|desce\w*|reduc\w+"
    r"|drop\w*|falls?|go(?:es)?|bring\w*|cuts?|lower\w*|rais\w+|ris\w+|baja\w*|sube\w*|pasa\w*"
    r"|riduc\w+|scend\w+|sale)\b",
    re.IGNORECASE,
)
_AT_LEAST_RE = re.compile(
    r"\b(?:at least|minimum|m[ií]nim[oai]s?|pelo menos|no menos|(?:al|por lo) menos|almeno)\b",
    re.IGNORECASE,
)
_MAY_RE = re.compile(
    r"\b(?:can|may|accept\w*|allow\w*|pode[ms]?|aceit\w+|permit\w+|puede[ns]?|acept\w+|puo[i]?|può"
    r"|possono|accett\w+)\b",
    re.IGNORECASE,
)
_SCALE_RE = re.compile(
    r"\b(?:between|(?:more|less|fewer) than|over|under|entre|(?:mais|menos|más|acima|abaixo) de"
    r"|tra|fra|(?:più|meno) di)\s+\d",
    re.IGNORECASE,
)
_LEAST_RE = re.compile(
    r"\b(?:cheapest|lowest|(?:starts?|starting|prices?|from) (?:at|from)"
    r"|(?:a partir de|desde|a partire da)(?=\s+(?:R\$|US\$|[$€£]|\d))"
    r"|(?:mais|más) (?:barat[oa]|econ[oô]mic[oa])|più economic[oa])\b",
    re.IGNORECASE,
)
_DURING_RE = re.compile(r"\b(?:for|por|per|durante|during)$")

_SPACES: dict[int, str | None] = dict.fromkeys(map(ord, "\xa0\u2007\u2009\u202f"), " ")
_SPACES |= dict.fromkeys(  # characters of no width, which a copied page may have anywhere
    [0xAD, *range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2065), 0xFEFF]
)
_SPELLED_RE = re.compile(  # "24 (vinte e quatro) meses"
    r"(?<=[\d%])\s*\((?:\b(?:um|uma|dois|duas|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|onze"
    r"|doze|quinze|vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa|cem|cento|mil"
    r"|(?:duz|trez|quinh)entos|e|por|reais|uno|dos|cuatro|siete|diez|doce|veinte|treinta|y|one|two"
    r"|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty"
    r"|ninety|hundred|percent|due|tre|quattro|cinque|sette|dieci|venti)\b[\s-]*)+\)",
    re.IGNORECASE,
)
_ARROW_RE = re.compile(r"(?<=\w) *(?:👉|➡|→|►|▶|=>|->)\ufe0f? *(?=[\d$€£R])")
_LEAD_RE = re.compile(r"[^:;!?|]{2,60}:\s")  # "Classic: ..."
_HEADING_RE = re.compile(r"\s*(#{1,6})\s+(.*)")
_BULLET_RE = re.compile(
    r"\s*(?:\*\*)?(?:[-•–](?!\d)|\*(?=\s|[^*]*$)(?!\d)|\d{1,2}[.)](?=[\s*])|\d{1,2}\s?[-–]\s(?!\d)|\d\ufe0f?\u20e3)"
    r"(?:\*\*)?\s*"
)
_ITEM_RE = re.compile(rf"{_BULLET_RE.pattern}|[^:\d|]{{2,40}}:\s")
_NAME_RE = re.compile(r"(\*\*?|__)[^*_]{2,60}\1")
_CUT_NAME_RE = re.compile(r"[^*_\n]{2,60}\*\*(?!\w)")
_BOLD_LINE_RE = re.compile(r"(?:\*\*?|__)[^*]+(?:\*\*?|__)\s*:?")
_PRICE_RE = re.compile(r"\s*(?:(?:R\$|US\$|[$€£])\s*[\d.,]+|[\d.,]+\s*[€£])(?:\s*/\s*\w+)?\s*")
# Between the cells of a row that has no "|", and "3.1." instead of a first cell.
_WORD_RE = re.compile(r"[^\W\d_]")
_GAP_RE = re.compile(r"\t+| {2,}|\s*(?:\.{4,}|…{2,}|(?:\. ){4,})\s*")
_OUTLINE_RE = re.compile(r"\W*[\d.]*\W*")
_TABLE_RULE_RE = re.compile(r"[\s:|-]+")
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])[\s*_\"”)]{1,9}(?=[\"“*_(¿¡]{0,9}[A-ZÀ-ÖØ-Þ0-9¿¡])"
    r"|(?<=[a-zà-ÿ]{3}[.!?])(?=[A-ZÀ-ÖØ-Þ][a-zà-ÿ]*\s)"  # "24 hours.On the Pro plan"
    rf"|(?:{EMOJI}[\ufe0f\u200d]*\s*)+"
)
_SHORT_FORM_RE = re.compile(
    r"\b(?:sra?|dra?|art|n|no|av|etc|ex|mrs?|st|vs|p|tel|(?<!\d)(?<!\d )min|max|aprox|approx"
    r"|obs)\.$",
    re.IGNORECASE,
)
# "9 a.m. to 5 p.m. Monday to Friday"
_HALF_RE = re.compile(r"\b[ap]\.\s?m\.$", re.IGNORECASE)
_DAY_OR_ZONE_RE = re.compile(
    r"(?:mon|tues|wednes|thurs|fri|satur|sun|week)(?:days?|ends?)\b|daily\b"
    r"|(?:eastern|central|mountain|pacific|local)\b|[ECMP][SD]?T\b|GMT\b|UTC\b|BST\b",
    re.IGNORECASE,
)
_ENDS_RE = re.compile(r"[.!?][*_\"”)\s]*$")
_GOES_ON_RE = re.compile(
    rf"(?:,|\b(?:{'|'.join(sorted(word for word in STOPWORDS if word.isalpha()))}))\s*$"
)
# Beyond these a text is no longer about one thing, and takes long to read.
_SENTENCES = 6  # back to the subject of a figure
_LONGEST = 1000  # characters of a sentence or of a row
_PARAGRAPH = 5 * _LONGEST
_FIGURES = 40  # in a sentence, and cells in a row
_DIGITS = 15  # longer ones are codes
_JOINT = 40  # characters of "to the" and "and at" between two figures
_CLAIMS = 200  # in a reply
_WRAPPED = 50  # a line that is shorter than this was not cut by an editor
_TITLE_WORDS = 7
_LINE_TITLE, _BLOCK_TITLE, _TEXT_TITLE = 9, 8, 7  # below the levels of Markdown
_ITEM_TITLE = 10  # and more, for the items of a list that have a list of their own


class Figure(NamedTuple):
    """A number of a text with what it measures."""

    value: str  # as compared: "7:30" for "7h30", "19:00" for "7 pm"
    number: str
    kind: str  # "money", "day", "#user" for "5 users", "" if unknown
    start: int
    end: int

    @property
    def family(self) -> str:
        return "time" if self.kind in _TIME.values() else self.kind


class Entry(NamedTuple):
    """What a text gives one figure, or one range, for."""

    values: frozenset[str]
    numbers: tuple[str, ...]
    written: str  # as they stand in the text: "7h30", "3 a 5"
    kind: str
    label: frozenset[str]  # the words that can only go with this figure
    heads: frozenset[str]  # those of the titles above
    words: Mapping[str, float]  # all that may go with it, and how surely
    text: str
    titled: bool  # in a title, as in "Fibra 500 Mega"
    named: bool  # part of a name, as in "Sala 2"
    denied: bool  # what it is not
    doc: str = ""

    def sure(self, word: str) -> float:
        return self.words.get(word) or self.words.get("~" + word, 0.0)


class Misplaced(NamedTuple):
    """A figure of a reply that the source gives for something else."""

    claim: Entry
    source: Entry  # where the source has the figure
    expected: Entry  # the line that fits the reply better


def misplaced_figures(
    answer: str, evidence: Sequence[Chunk], question: str = ""
) -> list[Misplaced]:
    """The figures of a reply that the evidence gives for something else."""
    lines = [entry for doc, page in _pages(evidence) for entry in _read_page(doc, page)]
    question = question[-_LONGEST:].translate(_SPACES)
    theirs = [(figure.value, figure.kind) for figure in _figures(question)]
    wrong = _accuse(_claims(answer), lines, _asked(question), theirs)
    if not wrong:
        return wrong
    extras = [found[0] for text in (question, answer) for found in _EXTRA_RE.finditer(text)]
    extra = _names(" . ".join(said for said in extras if not _NEGATED_RE.search(said)))
    left = [_BUT_FOR_RE.sub(" ", _EXTRA_RE.sub(" ", text)) for text in (question, answer)]
    if left != [question, answer]:
        # "5 days, except in the North region" is not about the North region, unless the page
        # has such words too: "Drinks package without alcohol: $20".
        question, answer = left
        rest = _accuse(_claims(answer), lines, _asked(question), theirs)
        still = {(misplaced.claim.kind, misplaced.claim.values) for misplaced in rest}
        wrong = [
            found
            for found in wrong
            if (found.claim.kind, found.claim.values) in still
            or "<without>" in found.expected.label | found.expected.heads
            or _EXTRA_RE.search(found.expected.text)
            or _with_extra(found, extra)
            or _BUT_FOR_RE.search(found.expected.text)
            and not _ELIDED_RE.search(found.source.text)
        ]
    return wrong


def _with_extra(found: Misplaced, extra: frozenset[str]) -> bool:
    """"Room and breakfast: $65" is about both, and "Breakfast: $12" is not."""
    claim, line = found.claim, found.expected
    room = line.label - extra
    return bool(line.label & extra) and _tells(room) and room <= claim.label | claim.heads


def _asked(question: str) -> frozenset[str]:
    return frozenset(word for word in _names(question) if word[0] != "~") | _rates(question)


def _claims(answer: str) -> list[Entry]:
    """The figures of a reply, each with the words that it has, and no others."""
    return [
        entry._replace(words={word: sure for word, sure in entry.words.items() if word[0] != "~"})
        for entry in read_entries(answer)[:_CLAIMS]
    ]


def _accuse(
    claims: Sequence[Entry],
    lines: Sequence[Entry],
    asked: frozenset[str],
    theirs: Sequence[tuple[str, str]],
) -> list[Misplaced]:
    found = []
    hours = {line.values for line in lines if line.kind == _CLOCK and len(line.values) == 2}
    for claim in claims:
        claim = _opens_and_closes(claim, claims, hours)
        same = {value for value, kind in theirs if kind in ("", claim.kind)}
        if claim.values <= same and not _MEASURED_RE.search(_before(claim)):
            found.append(None)  # "Yes, you can cancel 60 days ahead", as they asked
            continue
        parts = [claim]
        if claim.kind == _CLOCK and not any(line.values >= claim.values for line in lines):
            parts = [claim._replace(values=frozenset([value])) for value in sorted(claim.values)]
        wrong = (_misplaced(part, claims, lines, asked) for part in parts)
        wrong = next(filter(None, wrong), None)
        if wrong and claim.values <= same and _within_limit(claim, wrong.expected):
            wrong = None
        found.append(wrong)
    wrong = [misplaced for misplaced in found if misplaced and not misplaced.claim.denied]
    right = [claim for claim, other in zip(claims, found) if not other and not claim.denied]
    # "£36 for Dogs and £45 for Cats": with the £45 in its place, the £36 is not it.
    return [misplaced for misplaced in wrong if not _given(misplaced, right)]


def _within_limit(claim: Entry, limit: Entry) -> bool:
    """"Yes, you can return it within 10 days", if the page gives 30."""
    if not _MAY_RE.search(claim.text) or "<before>" in claim.label or claim.kind == _CLOCK:
        return False
    if _AT_LEAST_RE.search(limit.text):
        return False
    mine, most = (
        max(float(value) for value in entry.values) * _LENGTHS.get(entry.kind, 1)
        for entry in (claim, limit)
    )
    return mine < most


def _opens_and_closes(
    claim: Entry, claims: Sequence[Entry], hours: Collection[frozenset[str]]
) -> Entry:
    """"We open at 8:00 and close at 18:00" as the "8:00 to 18:00" that the page has."""
    if claim.kind != _CLOCK or len(claim.values) > 1:
        return claim
    for other in claims:
        both = claim.values | other.values
        if other.kind == _CLOCK and other.text == claim.text and both in hours:
            label, words = claim.label | other.label, claim.words | other.words
            return claim._replace(values=both, label=label, words=words)
    return claim


def _given(misplaced: Misplaced, claims: Sequence[Entry]) -> bool:
    """Whether the reply has the expected figure too, and for what the source gives it for."""
    mine, line = misplaced.claim, misplaced.expected
    said = mine.label | mine.heads
    for claim in claims:
        if claim.kind != line.kind or not line.values <= claim.values:
            continue
        if _tells((claim.label & (line.label | line.heads)) - said):
            return True
        if _tells(line.label) and line.label <= claim.label | claim.heads:
            return True
        if claim.text != mine.text:
            continue
        # "The £6 fee is waived if you pay in £1,500": the page has "if you pay in £1,500".
        lead = tokenize(_before(claim))[-3:]
        if not said or lead and lead == tokenize(_before(line))[-3:]:
            return True
        # "It brings the excess down from $3,000 to $800."
        between = claim.text.partition(mine.written)[2].partition(claim.written)[0]
        if _CHANGE_RE.search(claim.text) and _FROM_RE.search(_before(mine)):
            if len(between) < _JOINT and _INTO_RE.search(between):
                return True
    return False


def _misplaced(
    claim: Entry, claims: Sequence[Entry], lines: Sequence[Entry], asked: frozenset[str]
) -> Misplaced | None:
    lines = [line for line in lines if _comparable(claim, line)]
    own = [line for line in lines if line.values >= claim.values and line.kind in ("", claim.kind)]
    others = [
        line
        for line in lines
        if not _as_long(claim, line)
        and (
            line.kind not in ("", claim.kind)
            or not (line.values <= claim.values or line.values >= claim.values)
        )
    ]
    if not own or not others or any(line.titled and line.kind != _MONEY for line in own):
        return None

    elsewhere = _elsewhere(claim, claims)
    said = frozenset(word for word, sure in claim.words.items() if sure == _SURE)
    context = frozenset(word for word, sure in claim.words.items() if sure > _FAR)
    # "How much is it for a bike and a golf bag?": "golf" is about the other figure.
    context |= asked - elsewhere
    rarity = {}
    for word in context:
        having = sum(line.sure(word) > _FAR for line in lines)
        rarity[word] = 1 - math.log(having, len(lines) + 1) if having else 0.0

    def fit(line: Entry) -> float:
        subject = claim.label or claim.heads
        return math.fsum(
            rarity[word]
            * line.sure(word)
            * (_SURE if word in subject else _NEAR if word in asked else _FAR)
            for word in context
        )

    source = max(own, key=fit)
    own_fit = fit(source)
    others_of = _OTHER in source.heads or source.sure(_OTHER) == _SURE
    labels = [mine.label for mine in own if _tells(mine.label)]
    labels = [label for label in labels if label <= context - elsewhere]
    given = frozenset().union(*(other.values for other in claims))
    beside = frozenset().union(*(other.values for other in _others(claim, claims, same=True)))
    subject = [word for word in claim.label or claim.heads if word[0] != "/"]
    found: list[tuple[float, Entry]] = []
    for line in others:
        if not line.values.isdisjoint(beside) or line.values <= source.values:
            continue
        # The reply has the whole label of its own line, and not that of the other one.
        whole = [x for x in labels if _tells(x - line.label) or not line.label <= context]
        if whole and not (line.label <= context and all(line.label > label for label in whole)):
            continue
        better = {
            word
            for word in context
            if line.sure(word) > max(_FAR, source.sure(word))
        }
        # "€14.90 if you pay monthly" may well have "/month" further up its line.
        better -= {word for word in better if word[0] == "/" and source.sure(word)}
        if not better and not line.label < source.label:
            continue
        # Only the question speaks for this line. It may be about the other figure of the
        # reply, or a remark: "I paid by bank transfer. When does my order arrive?"
        if better and better.isdisjoint(said):
            common = set(tokenize(claim.text)).intersection(tokenize(source.text))
            if line.values & given or common - set(source.numbers) - set(tokenize(line.text)):
                continue
        # "Panda: 39 € al giorno, 230 € a settimana": "Panda" is as good for the 230.
        shared = line.text == source.text and any(
            rarity[word] and source.sure(word) > line.sure(word) for word in said
        )
        score, same_unit = fit(line), line.kind == source.kind
        # Another line that has one verb of the reply is about something else.
        covers = 2 * sum(line.sure(word) >= _NEAR for word in subject) >= len(subject)
        fits_better = (
            score >= own_fit + (_MARGIN if same_unit else _OTHER_UNIT)
            and covers
            and not shared
            and not others_of
        )
        apart = line.label - source.label
        if line.text == source.text and not apart:  # two cells of a row
            apart = line.heads - source.heads
        fits_what_differs = (
            same_unit
            and score >= own_fit * _SHARE
            and apart <= context - elsewhere
            and not apart.isdisjoint(said)
        )
        # "The limit is $200", with "Limit: $500" and "Limit abroad: $200" on the page. In
        # another document, "From May 1, the limit is $200" may be the one that counts.
        fits_without_more = (
            score >= own_fit - 1e-9
            and line.doc == source.doc
            and line.label < source.label
            and line.heads == source.heads
            and _tells(line.label)
            and claim.label <= line.label | line.heads
            and _tells(source.label - line.label - context)
        )
        if not (fits_better or fits_what_differs or fits_without_more):
            continue
        if source.titled and not claim.label <= line.label | line.heads:
            continue  # what the heading is about may be below it
        if not _explained(claim, source, line, said, context):
            found.append((score, line))
    if not found:
        return None
    return Misplaced(claim, source, max(found, key=lambda pair: pair[0])[1])


def _explained(
    claim: Entry, source: Entry, line: Entry, said: frozenset[str], context: frozenset[str]
) -> bool:
    """Whether the reply may have its figure and still name what another line is about."""
    # "Rooms start at $90", with "Extra bed in the room: $25" on the page.
    if claim.kind != _CLOCK and _LEAST_RE.search(claim.text) and not line.label <= context:
        return True
    if _OTHER in claim.label and not line.sure(_OTHER):  # "the other regions"
        return True
    # "The booking fee of the barbecue area is $80", with "Fee: $80" below "Barbecue area" and
    # "Booking fee: $200" below "Ballroom".
    if _tells((source.heads - line.heads) & context):
        if _tells(line.heads - source.heads - context):
            return True
    # "In the first month, the Premium costs $9.90", with "any plan" on the page.
    every = _EVERY_RE.search(source.text)
    if every:
        label = source.label - _every()
        if label - _words(every[1]) <= context and _tells(
            frozenset(word for word in label & said if line.sure(word) <= _FAR)
        ):
            return True
    # "After the trial period, it costs $49": $19 is what the page gives for that period.
    if "<after>" in claim.label and not line.sure("<after>"):
        over = _names(" . ".join(_OVER_RE.findall(claim.text)))
        apart = {word for word in line.label if word[0] not in "/<" and source.sure(word) <= _FAR}
        if apart and apart <= over:
            return True
    # "On the monthly plan, enrolment costs $60": only the line of the $60 is about
    # enrolment. The monthly plan, with a price of its own, is the customer's.
    topic = _topic(source)
    theirs = topic & said - line.words.keys()
    apart = not any(word[0] != "/" for word in source.label & line.label)
    if theirs and 2 * len(theirs) >= len(topic) and apart:
        return True
    # "Between 30 and 90 days before, we refund 50%", after "More than 90 days before, 80%".
    when, otherwise = _conditions(source), _conditions(line)
    if when and when <= context and not when <= line.words.keys():
        return True
    return bool(
        when & otherwise
        and not (when | otherwise) & context
        and line.text != source.text
        and _SCALE_RE.search(line.text)
        and _SCALE_RE.search(source.text)
    )


@lru_cache(maxsize=1)
def _every() -> frozenset[str]:
    return _words("qualquer todos todas any all every cualquier qualsiasi qualunque tutti tutte")


def _conditions(line: Entry) -> set[str]:
    return {word for word, sure in line.words.items() if word[0] == "=" and sure > _FAR}


def _before(line: Entry) -> str:
    found = re.search(rf"(?<!\d){re.escape(line.written)}(?!\d)", line.text)
    return line.text[: found.start()] if found else ""


def _topic(line: Entry) -> frozenset[str]:
    """What a sentence is about: its words before the figure, if there are any."""
    label = frozenset(word for word in line.label if word[0] not in "/<=≤")
    return label & _words(_before(line)) or label


def _comparable(claim: Entry, line: Entry) -> bool:
    """"5 users" may also be the 5 of "Users: 5" or of a column, but not that of "User 5"."""
    if claim.kind[:1] == "#" and not line.kind:
        return not line.named and claim.kind[1:] in line.label | line.heads
    if claim.kind in _LENGTHS and line.kind in _LENGTHS:
        return True
    return bool(claim.kind) and claim.kind == line.kind


def _as_long(claim: Entry, line: Entry) -> bool:
    """"24 hours" is as long as "1 day", and "12 months" as "1 year"."""
    if line.kind not in _LENGTHS or len(claim.values) != len(line.values):
        return False
    mine, other = (
        sorted(float(value) * _LENGTHS[entry.kind] for value in entry.values)
        for entry in (claim, line)
    )
    return all(math.isclose(a, b, rel_tol=0.03) for a, b in zip(mine, other))


def _others(claim: Entry, claims: Sequence[Entry], *, same: bool) -> Iterator[Entry]:
    """The other figures of this kind in a reply, if they are said of the same thing or not.

    In "It takes 3 to 5 days, or 2 with express" nothing sets the first apart.
    """
    for other in claims:
        if other.kind == claim.kind and other.values.isdisjoint(claim.values):
            if same == (other.label | other.heads == claim.label | claim.heads):
                yield other


def _elsewhere(claim: Entry, claims: Sequence[Entry]) -> frozenset[str]:
    """Words of the reply that are about its other figures.

    In "Large boxes are $14 and wardrobe boxes $4.50", "wardrobe" is not about the $14.
    """
    said = claim.label | claim.heads
    labels = (other.label for other in _others(claim, claims, same=False))
    return frozenset().union(*labels) - said if said else frozenset()


def _tells(label: frozenset[str]) -> bool:
    """Whether a label has a word of its own, not just "per month" or "after"."""
    return any(word[0] not in "/<" for word in label)


def _pages(evidence: Sequence[Chunk]) -> Iterator[tuple[str, str]]:
    """The passages of the evidence, with the chunks that follow each other in one.

    A title is not about what comes after a part that was not retrieved.
    """
    documents: dict[str, list[Chunk]] = {}
    for chunk in evidence:
        documents.setdefault(chunk.doc_id, []).append(chunk)
    for doc, chunks in documents.items():
        text, start, end = "", 0, 0
        for chunk in sorted(chunks, key=_offset):
            begin = _offset(chunk)
            shared = end - begin
            if text and text.startswith(chunk.text, begin - start):
                continue
            if text and shared > 0 and text.endswith(chunk.text[:shared]):
                text += chunk.text[shared:]
            elif text and -_JOINT < shared <= 0:
                text += "\n\n" + chunk.text
            else:
                if text:
                    yield doc, text
                text, start = chunk.text, begin
            end = begin + len(chunk.text)
        yield doc, text


def _offset(chunk: Chunk) -> int:
    """Where a chunk starts. A retriever of one's own may not know it, or give "45"."""
    try:
        return int(chunk.start)
    except (TypeError, ValueError, OverflowError):
        return 0


# -- reading a text ------------------------------------------------------


@lru_cache(maxsize=32)
def _read_page(doc: str, text: str) -> tuple[Entry, ...]:
    if _CUT_NAME_RE.match(text):  # a chunk does not start with the "**" of its first line
        text = "**" + text
    return tuple(entry._replace(doc=doc) for entry in read_entries(text))


class _Part(NamedTuple):
    """A figure, or a range, with the words of its sentence."""

    figures: list[Figure]
    written: str
    label: frozenset[str]
    near: frozenset[str]
    named: bool
    denied: bool
    lead: frozenset[str] = frozenset()  # what opens a list of figures, or the title of a column

    def entry(
        self,
        text: str,
        heads: frozenset[str],
        before: frozenset[str] = frozenset(),
        above: frozenset[str] = frozenset(),
        *,
        titled: bool = False,
    ) -> Entry:
        # Without a word of its own ("It takes 5 days."), it is about what comes before.
        heads |= self.lead
        label = frozenset(word for word in self.label if word[0] != "~")
        alone = not label
        words = dict.fromkeys(above, _FAR if label or before else _NEAR)
        words.update(dict.fromkeys(self.near, _SURE if alone else _NEAR))
        words.update(dict.fromkeys(before, _SURE if alone and not self.lead else _NEAR))
        words.update(dict.fromkeys(self.label | heads, _SURE))
        return Entry(
            values=frozenset(figure.value for figure in self.figures),
            numbers=tuple(dict.fromkeys(figure.number for figure in self.figures)),
            written=self.written,
            kind=self.figures[0].kind,
            label=label,
            heads=frozenset(word for word in heads if word[0] != "~"),
            words=words,
            text=text,
            titled=titled,
            named=titled or self.named,
            denied=self.denied,
        )


def read_entries(text: str) -> tuple[Entry, ...]:
    """What each figure of a text is given for."""
    text = _SPELLED_RE.sub("", _ARROW_RE.sub(": ", text.translate(_SPACES)))
    found: list[Entry] = []
    titles: list[tuple[int, str]] = []
    header: list[str] | None = None  # of the table
    group = ""  # the last first cell that is not blank
    paragraph: list[str] = []
    read: dict[str, tuple[int, Entry]] = {}  # the last figure of each family in the paragraph
    filled = False  # whether there is text below the last title
    lines = _unwrap(text)
    heads: frozenset[str] = frozenset()
    for n, line in enumerate(lines):
        if line.strip() and titles and titles[-1][0] >= _ITEM_TITLE + _indent(line):
            titles = [title for title in titles if title[0] < _ITEM_TITLE + _indent(line)]
            heads = _heads(titles)
        line = line.strip()
        if "|" not in line:
            header = None
        if not line:
            paragraph, read = [], {}
            below = lines[n + 1].strip() if n + 1 < len(lines) else ""
            ended = filled and below and not _BULLET_RE.match(below)
            if ended and titles and titles[-1][0] >= _BLOCK_TITLE:
                titles = [title for title in titles if title[0] < _BLOCK_TITLE]
                heads = _heads(titles)
            continue
        if line.startswith("|") or line.count("|") > 1:
            cells = line.removeprefix("|").removesuffix("|").split("|")
            cells = [cell.strip() for cell in cells]
            if _TABLE_RULE_RE.fullmatch(line):
                header = header or [""]
            elif len(line) <= _LONGEST and len(cells) <= _FIGURES:
                if header is None:
                    group = ""
                elif not group and not cells[0] and _second_header(header, cells):
                    header = [" ".join(pair) for pair in zip(_filled(header), cells)]
                    continue
                elif header != [""] and len(cells) > 2 and not _WORD_RE.search(cells[0]):
                    cells[0] = cells[0] if re.search(r"\d", cells[0]) else group
                ruled = n + 1 < len(lines) and _TABLE_RULE_RE.fullmatch(lines[n + 1].strip())
                # "1 kg", "5 kg": the title of a column has no figure to compare. The first
                # row of a table that was cut in two is not one.
                if header is None and not ruled and re.search(r"\d", "".join(cells[1:])):
                    header = [""]
                found += _read_row(cells, header, line, heads)
                group = cells[0] if header else ""
                header = header or cells
            continue
        level, title = _title(lines, n)
        if level == _LINE_TITLE and not _BULLET_RE.match(line):
            *opening, title = _sentences(title)
            for sentence in opening:
                found += [part.entry(sentence, heads) for part in _read_sentence(sentence)]
        if level:
            titles = [other for other in titles if other[0] < level]
            above = _heads(titles)
            shown = title if level == _LINE_TITLE else line
            found += [part.entry(shown, above, titled=True) for part in _read_sentence(title)]
            titles.append((level, title))
            heads = _heads(titles)
            paragraph, read, filled = [], {}, False
            continue
        filled = True
        bullet = _BULLET_RE.match(line)
        if bullet or (n and not _ENDS_RE.search(lines[n - 1])) or _LEAD_RE.match(line):
            paragraph, read = [], {}
        named = _NAME_RE.match(line, bullet.end() if bullet else 0)
        about = heads | _names(named[0]) if named else heads
        for sentence in _sentences(line[bullet.end() if bullet else 0 :]):
            last: dict[str, Entry] = {}
            for part in _read_sentence(sentence):
                family = part.figures[0].family
                start, previous = read.get(family, (0, None))
                before = _names(" . ".join(paragraph[start:][-_SENTENCES:]))
                above = frozenset(
                    word
                    for word, sure in (previous.words.items() if previous else ())
                    if sure > _FAR and word not in previous.heads
                )
                last[family] = part.entry(sentence, about, before, above)
                found.append(last[family])
            paragraph.append(sentence[-_LONGEST:])
            read.update({family: (len(paragraph), entry) for family, entry in last.items()})
    return tuple(found)


def _heads(titles: Sequence[tuple[int, str]]) -> frozenset[str]:
    return _names(" . ".join(title for _, title in titles))


def _read_row(
    cells: list[str],
    header: list[str] | None,
    line: str,
    heads: frozenset[str],
) -> Iterator[Entry]:
    """The figures of a table, each with its row and the title of its column."""
    for n, cell in enumerate(cells):
        column = header[n] if header and n < len(header) else ""
        for part in _read_sentence(cell, column):
            row = " . ".join([*(header or [])[:1], *cells[:n], *cells[n + 1 :]])
            part = part._replace(
                label=part.label | _names(cells[0]) if n else part.label,
                near=part.near | _names(row, without=part.figures[0].family),
                lead=part.lead | _names(column) | _rates(column),
            )
            yield part.entry(line, heads, titled=header is None)


def _second_header(header: Sequence[str], cells: Sequence[str]) -> bool:
    """Whether a row goes on with the titles: "Price | Breakfast" under "Weekend |"."""
    named = [cell for cell in cells if _WORD_RE.search(cell)]
    return len(header) == len(cells) and len(named) > 1 and not re.search(r"\d", "".join(cells))


def _filled(header: Sequence[str]) -> Iterator[str]:
    """The titles of the columns, where a merged one is only written in the first."""
    last = ""
    for title in header:
        last = title or last
        yield last


def _cells(line: str) -> list[str]:
    """The cells of a row that has no "|", as in text from a PDF or in a CSV."""
    if "|" in line or len(line) > _LONGEST or _HEADING_RE.match(line) or _BULLET_RE.match(line):
        return []
    fields = len(re.findall(r";(?=\S)", line)) > 1
    cells = line.split(";") if fields else _GAP_RE.split(line.rstrip())
    cells = [cell.strip() for cell in cells]
    prose = any(re.search(r"[.!?,]$", cell) for cell in cells[:-1])
    numbered = cells[0] and _OUTLINE_RE.fullmatch(cells[0])
    return [] if prose or numbered else cells


def _tabulate(lines: Sequence[str]) -> list[str]:
    """Write the tables that are only aligned with spaces, tabs or dots like the others."""
    found: list[str] = []
    rows: list[list[str]] = []
    for n, line in enumerate([*lines, ""]):
        cells = _cells(line)
        if cells and len([cell for cell in cells if cell]) > 1:
            rows.append(cells)
            continue
        if rows:
            found += _table(rows) if len(rows) > 1 else lines[n - 1 : n]
            rows = []
        found.append(line)
    return found[:-1]


def _table(rows: list[list[str]]) -> Iterator[str]:
    if not any(row[0] for row in rows):
        rows = [row[1:] for row in rows]
    first, second = rows[:2]
    if len(first) == len(second) - 1 and first[0]:
        first = rows[0] = ["", *first]
    bands = not first[0] or len(first) > 2 and not _kinds(first[1:]) & _kinds(second[1:])
    even = len({len(row) for row in rows}) == 1
    if not even or not (bands or not re.search(r"\d", " ".join(first[1:]))):
        yield "|-|"
        bands = False
    for row in rows:
        yield f"| {' | '.join(row)} |"
        if bands:
            yield "|-|"
            bands = False


def _kinds(cells: Sequence[str]) -> set[str]:
    return {figure.kind for cell in cells for figure in _figures(cell)}


def _unwrap(text: str) -> list[str]:
    """The lines of a text, without the breaks that an editor puts in a paragraph."""
    lines: list[str] = []
    for line in _tabulate(text.splitlines()):
        before = lines[-1].rstrip() if lines else ""
        named = "|" not in before and re.search(r"[^\W\d_]\W{0,2}$", before)
        if named and _PRICE_RE.fullmatch(line):
            lines[-1] = f"{before}: {line.strip()}"  # "Até 10 km" above "R$ 45,00"
        elif (
            _WRAPPED <= len(before) < _PARAGRAPH
            and line.strip()
            and before[-1] not in ".!?:;"
            and "|" not in before + line
            and not before.lstrip().startswith("#")
            and not _HEADING_RE.match(line)
            and not _BULLET_RE.match(line)
            and (line.lstrip()[0].islower() or _GOES_ON_RE.search(normalize(before[-20:])))
        ):
            lines[-1] = f"{before} {line.strip()}"
        else:
            lines.append(line)
    return lines


def _title(lines: Sequence[str], n: int) -> tuple[int, str]:
    """The level and the text of a title, or 0 for any other line."""
    heading = _HEADING_RE.fullmatch(lines[n])
    if heading:
        return len(heading[1]), heading[2]
    line = lines[n].strip()
    if len(line) > _LONGEST:
        return 0, ""
    bullet = _BULLET_RE.match(line)
    text = line[bullet.end() :] if bullet else line
    below = lines[n + 1] if n + 1 < len(lines) else ""
    if below.strip() and _indent(below) > _indent(lines[n]) + 1 and not _ENDS_RE.search(line):
        return _ITEM_TITLE + _indent(lines[n]), text
    if _BOLD_LINE_RE.fullmatch(text) or line.rstrip("*_ ").endswith((":", "?")):
        return _LINE_TITLE, text
    # "STATION GARAGE", "Refunds", "3. Mudanças" above the lines that they name
    above = lines[n - 1].strip() if n else ""
    below = below.strip()
    if bullet:
        if not below or _BULLET_RE.match(below):
            return 0, ""
        line = text
    name = _ASIDE_RE.sub("", line).strip()
    if len(name.split()) > _TITLE_WORDS or not re.search(r"[^\W\d_][^.!?;,:]*$", name):
        return 0, ""
    # "Betoneira 400 litros" above "Diária: R$ 70,00"
    if re.search(r"\d", name) and (":" in name or not _ITEM_RE.match(below)):
        return 0, ""
    if not above:
        return (_BLOCK_TITLE if below else _TEXT_TITLE), line
    return (_BLOCK_TITLE, line) if below and line.isupper() else (0, "")


def _indent(line: str) -> int:
    line = line.expandtabs(4)
    return len(line) - len(line.lstrip())


def _sentences(line: str) -> Iterator[str]:
    start = 0
    for gap in _SENTENCE_RE.finditer(line):
        end = gap.start()
        half = _HALF_RE.search(line, max(start, end - 6), end)
        if half and _DAY_OR_ZONE_RE.match(line, gap.end()):
            continue
        if not _SHORT_FORM_RE.search(line, max(start, end - 10), end):
            if line[start:end].strip():
                yield line[start:end].strip()
            start = gap.end()
    if line[start:].strip():
        yield line[start:].strip()


def _read_sentence(sentence: str, column: str = "") -> list[_Part]:
    """Give each figure of a sentence, or of a cell, the words that go with it.

    In "Dogs pay £48 and cats £44 a year", "dogs" can only go with 48 and "cats" with
    44. A word between two figures where nothing ends the clause may go with either.
    """
    figures = _figures(sentence, _column_kind(column)) if len(sentence) <= _LONGEST else []
    groups = _groups(sentence, figures) if len(figures) <= _FIGURES else []
    opening = _LEAD_RE.match(sentence)
    opened = opening.end() if opening else 0
    parts = []
    for group in groups:
        family = group[0].family

        def names(start: int, end: int, family: str = family) -> frozenset[str]:
            found = _names(sentence, start, end, figures=figures, without=family)
            return found | _rates(sentence[start:end]) if family == _MONEY else found

        same = [other for other in groups if other[0].family == family]
        place = next(n for n, other in enumerate(same) if other is group)
        start = first = 0  # of the words that may go with it, and of those that must
        end = last = len(sentence)
        for a, b in zip(same[place - 1 :: -1], same[place:0:-1]):
            cut = _clause_end(sentence, a, b)
            if cut:
                start, first = min(cut), max(cut)
                break
        for a, b in zip(same[place:], same[place + 1 :]):
            cut = _clause_end(sentence, a, b)
            if cut:
                last, end = min(cut), max(cut)
                break
        # "Classic: changes cost $35, refunds $90" says twice what "Classic" costs, and
        # "Extra kilos cost £2 in Zone 1 and £3 in Zone 2" what extra kilos do.
        led = 0
        if sum(other[0].start >= opened for other in same) > 1:
            led = opened if group[0].start >= opened else 0
        lead = names(0, led)
        if first and _bare(sentence, first, group[0].start) and ";" not in sentence[start:first]:
            if names(same[place - 1][-1].end, start) or not names(first, last):
                lead |= names(0, same[0][0].start)
        # "A taxa é R$ 90, e a guia vence em 30 dias": "guia" is about the 30 days, and
        # "taxa" about the money.
        first = max(first, led)
        others = [other for other in groups if other[0].family != family]
        after = [other for other in others if group[-1].end <= other[0].start < last]
        for other in after:
            cut = _cut(sentence[group[-1].end : other[0].start])
            if cut and not _bare(sentence, group[-1].end + max(cut), other[0].start):
                last = group[-1].end + min(cut)
                break
        label = names(first, last)
        before = [other for other in others if first <= other[0].start < group[0].start]
        if before and before[-1][0].kind:
            done = before[-1][-1].end
            cut = _cut(sentence[done : group[0].start])
            if cut and not _bare(sentence, done + max(cut), group[0].start):
                label = names(first, before[0][0].start) | names(done + max(cut), last)
        # What opens or closes the sentence may be about all of them.
        near = names(start, end) | names(0, same[0][0].start)
        near |= names(same[-1][-1].end, len(sentence))
        written = sentence[group[0].start : group[-1].end].strip()
        named = bool(_CALLED_RE.search(sentence[max(0, group[0].start - 30) : group[0].start]))
        denied = _denied(sentence[: group[0].start], group[0], sentence[group[-1].end :])
        parts.append(_Part(group, written, label, near, named, denied, lead))
    return parts


def _denied(before: str, figure: Figure, after: str) -> bool:
    before, after = normalize(before[-80:]), normalize(after[:40])
    if _UNTRUE_RE.search(before) or _NOT_THAT_RE.match(after):
        return True
    if figure.family == "time" and _DURING_RE.search(before):
        return False  # "do not rinse for 48 hours"
    return bool(_DENIED_RE.search(before))


def _bare(text: str, start: int = 0, end: int = _LONGEST) -> bool:
    """Whether nothing there names a figure, as between "e" and "R$ 30" in "e custa R$ 30"."""
    return bool(_LINK_RE.fullmatch(text, start, end))


def _groups(text: str, figures: Sequence[Figure]) -> list[list[Figure]]:
    """Figures that are given together: "3 a 5 dias", "às 7h, 12h e 19h"."""
    groups: list[list[Figure]] = []
    for figure in figures:
        before = groups[-1][-1] if groups else None
        if before and before.kind == figure.kind and figure.kind:
            gap = _between(text, before, figure)
            listed = _AND_RE.fullmatch(gap)
            # Not "R$ 10 e R$ 20", which may be the prices of two things.
            if listed and (figure.kind == _CLOCK or "," in gap or len(groups[-1]) > 1):
                groups[-1].append(figure)
                continue
            between = _BETWEEN_RE.search(text[: before.start])
            if _TO_RE.fullmatch(gap) and (between or not re.fullmatch(r"\s*(?:e|and|y)\b.*", gap)):
                groups[-1].append(figure)
                continue
        groups.append([figure])
    return groups


def _clause_end(text: str, a: Sequence[Figure], b: Sequence[Figure]) -> tuple[int, int] | None:
    """Where the words of one figure end and those of the next begin, in the text.

    None if nothing tells them apart: "24 hours 7 days a week".
    """
    start, end = a[-1].end, b[0].start
    comma = _LAST_COMMA_RE.search(text, start, end)
    if comma and not _BUT_RE.search(text, start, end):
        after, other = (_FIRST_WORD_RE.match(text, group[-1].end) for group in (a, b))
        alone = "," not in text[start : comma.start()].lstrip(", ")
        if after and other and after[1] == other[1] or alone and _followed(text, a, b):
            return comma.span()
    named = not _bare(text, text.rfind(",", 0, a[0].start) + 1, a[0].start)
    cut = _cut(text[start:end], named=named)
    if cut:
        return start + cut[0], start + cut[1]
    return None if a[0].kind != b[0].kind else (end, start)


def _followed(text: str, *groups: Sequence[Figure]) -> bool:
    """Whether the names come after the figures: "$12 a night for cars and motorbikes"."""
    found = ((group[-1], _AFTER_RE.match(text, group[-1].end)) for group in groups)
    return all(after and _words(after[0]) - {figure.kind[1:]} for figure, after in found)


def _cut(gap: str, *, named: bool = False) -> tuple[int, int] | None:
    """The same in what stands between two figures. None if nothing ends the clause.

    ``named`` is for a first figure that comes after its name: then a comma ends its
    clause in "Monday to Friday 5:30 to 23:00, Saturday and Sunday 7:00 to 20:00".
    """
    if gap.lstrip().startswith(")"):  # "Vitamin C ($29), vitamin D ($35)"
        return gap.index(")") + 1, gap.index(")") + 1
    gap = _ASIDE_RE.sub(lambda aside: "x" * len(aside.group()), gap)
    aside = gap.rfind("(")  # "from 7:30 to 10:30 (weekends and holidays, until 11:00)"
    if aside >= 0 and not _LINK_RE.fullmatch(gap, aside + 1):
        return aside, aside
    breaks = list(_BUT_RE.finditer(gap))
    if breaks:
        return breaks[0].start(), breaks[-1].end()
    links, commas = list(_ALSO_RE.finditer(gap)), list(_COMMA_RE.finditer(gap))
    if named and commas and not (links and links[0].start() <= commas[0].start()):
        if not _LINK_RE.fullmatch(gap, commas[0].end()):
            return commas[0].span()
    if links and _LINK_RE.fullmatch(gap, links[-1].end()):
        return links[-1].span()
    commas = [
        comma
        for comma in commas
        if not _LINK_RE.fullmatch(gap, comma.end()) and gap[: comma.start()].strip()
    ]
    breaks = sorted(links + commas, key=lambda found: found.span())
    if not breaks:  # "3 dias – capital, 7 dias – interior"
        breaks = list(_COMMA_RE.finditer(gap))
        breaks = [found for found in breaks if gap[: found.start()].strip()] or breaks
    if breaks:
        return breaks[0].start(), breaks[-1].end()
    return (aside, aside) if aside >= 0 else None


def _figures(text: str, column: str = "") -> list[Figure]:
    found: list[Figure] = []
    for match in _FIGURE_RE.finditer(text):
        number = canonical_number(match["number"]) if len(match["number"]) <= _DIGITS else None
        if number is not None and match.start("number") >= (found[-1].end if found else 0):
            found.append(_figure(text, match, number, column))
    for n in range(len(found) - 2, -1, -1):  # "de 3 a 5 dias", "das 8 às 12 horas"
        found[n] = _like_next(text, found[n], found[n + 1])
    for n in range(1, len(found)):  # "às 7h, 12h e 19h", "2 dias no Sul e 4 no Norte"
        found[n] = _like_previous(text, found[n - 1], found[n])
        if _opening_hours(text, found[n - 1], found[n]):
            found[n - 1 : n + 1] = map(_as_clock, found[n - 1 : n + 1])
    return found


def _between(text: str, a: Figure, b: Figure) -> str:
    """What stands between two figures, if it can be read as "to" or "and"."""
    return text[a.end : b.start] if b.start - a.end < _JOINT else "."


def _like_next(text: str, a: Figure, b: Figure) -> Figure:
    gap = _between(text, a, b)
    span = _TO_RE.fullmatch(gap)
    if b.kind == _CLOCK and a.kind != _CLOCK:
        hour = a.kind == "hour" and span and not _hours(text, a)
        unnamed = a.kind[:1] in ("", "#") and (span or _AND_RE.fullmatch(gap))
        a = _as_clock(a) if hour or unnamed else a
    if b.kind == a.kind == _CLOCK:
        return _same_half(text, a, b) if span else a
    if a.kind and a.kind[0] != "#" or b.kind[:1] in ("", "#") and a.kind:
        return a
    # Not "in Zone 1 and 8 to 14 days", and not "2, £6.50 in Zone 3"
    if _NAMED_RE.search(text[max(0, a.start - 30) : a.start]):
        return a
    listed = text[b.start].isdigit() and _AND_RE.fullmatch(gap)
    return a._replace(kind=b.kind) if span or listed else a


def _like_previous(text: str, a: Figure, b: Figure) -> Figure:
    gap = _between(text, a, b)
    if a.kind == _CLOCK:
        listed = _TO_RE.fullmatch(gap) or _AND_RE.fullmatch(gap)
        return _as_clock(b) if b.kind == "hour" and listed and not _hours(text, b) else b
    if a.kind == _MONEY and re.fullmatch(r"\s?[-–—]\s?|\s(?:a|to|até|hasta)\s", gap):
        joined = not b.kind or b.kind[0] == "#" and not gap.startswith(" ")
        return b._replace(kind=_MONEY) if joined and float(b.value) > float(a.value) else b
    if b.kind or a.kind[:1] in ("", "#") or a.kind == _MONEY or len(b.number) > 3:
        return b
    # Not "5 days, Zone 2"
    gap = text[a.end : b.start]
    called = _CALLED_RE.search(gap[-30:])
    if called and not _bare(called[1]) and normalize(called[1]) not in STOPWORDS:
        return b
    return b._replace(kind=a.kind) if re.search(r",|\b(?:e|y|and)\b", gap) else b


def _opening_hours(text: str, a: Figure, b: Figure) -> bool:
    """Whether "8h-18h" and "de 9 a 18 h" are times of the day, unlike "em 24h a 48h"."""
    if not a.kind == b.kind == "hour" or _hours(text, a) or _hours(text, b):
        return False
    if "." in a.number + b.number or not _TO_RE.fullmatch(_between(text, a, b)):
        return False
    lasting = _LASTING_RE.search(normalize(text[max(0, a.start - 30) : a.start].strip()) + " ")
    first, last = int(a.number), int(b.number)
    return not lasting and 5 <= first <= 14 and first + 3 <= last <= 24


def _hours(text: str, figure: Figure) -> bool:
    """Whether the unit is spelled out: "24 hours" is never a time of the day."""
    unit = text[figure.start : figure.start + 12].lstrip("0123456789.,( ").lower()
    return unit.startswith(("hour", "hora", "ore"))


def _as_clock(figure: Figure) -> Figure:
    if "." in figure.number or int(figure.number) > 24:
        return figure
    return figure._replace(kind=_CLOCK, value=_o_clock(figure.number))


def _figure(text: str, match: re.Match[str], number: str, column: str) -> Figure:
    start, end = match.start("number"), match.end()
    before = normalize(text[max(0, start - 30) : start].strip()) + " "
    at, lasting = _AT_RE.search(before), _LASTING_RE.search(before)
    lasts, clock = _LASTS_RE.match(text, start), _CLOCK_RE.match(text, start)
    unit = _UNIT_RE.match(text, end)
    figure = Figure(number, number, column, match.start(), end)
    if match["currency"] or match["money"]:
        return figure._replace(kind=_MONEY)
    if match["percent"]:
        return figure._replace(kind=_PERCENT)
    if _ALWAYS_RE.match(text, start):  # "24/7"
        return figure._replace(kind="hour")
    if number == "7" and _ALWAYS_RE.fullmatch(text, max(0, start - 5), end) or (
        number == "7" and _ALWAYS_RE.fullmatch(text, max(0, start - 3), end)
    ):
        return figure._replace(kind="day")
    lasting = lasting or column == "minute"
    if clock["minute"] and lasting and not clock["half"]:
        lasts = clock
    if lasts and not at:
        hours, minutes = filter(None, lasts.groups())
        value = str(60 * int(hours) + int(minutes))
        return figure._replace(value=value, kind="minute", end=lasts.end())
    if int(clock["hour"]) <= 24:
        opens = 6 <= int(clock["hour"]) < 24 and _OPEN_RE.search(before)
        opens = opens and not _BEFORE_RE.match(text, clock.end())
        opens = opens and (not _COLON_RE.search(before) or _HOURS_RE.search(before))
        if clock["minute"] or clock["half"] or (clock["h"] and (at or opens)):
            value = _o_clock(clock["hour"], clock["minute"], clock["half"])
            end = (lasts or clock).end()  # "das 8h30min"
            return figure._replace(value=value, kind=_CLOCK, end=end)
    if clock["h"]:
        figure = figure._replace(end=clock.end())
    if unit:
        word = normalize(unit[1])
        kind = _UNITS.get(word) or column or ("" if word in STOPWORDS else "#" + _key(word))
        figure = figure._replace(kind=kind)
        if word in ("hora", "horas", "ora", "ore") and at:
            return _as_clock(figure)
    return figure


def _o_clock(hour: str, minute: str | None = None, half: str | None = None) -> str:
    """"7 pm" and "19h" are the same, but 7h and 19h are not."""
    hours = int(hour)
    if half:
        hours = hours % 12 + (12 if "p" in half.lower() else 0)
    return f"{hours % 24}:{minute or '00'}"


def _same_half(text: str, a: Figure, b: Figure) -> Figure:
    """The 7 of "7 to 9 pm" is 7 pm, and the 9 of "9 to 5 pm" is 9 am."""
    halves = [re.search(r"[ap]\.?\s?m", text[x.start : x.end], re.IGNORECASE) for x in (a, b)]
    hours, last = int(a.value.split(":")[0]) + 12, int(b.value.split(":")[0])
    if halves[0] or not halves[1] or not hours < last:
        return a
    return a._replace(value=f"{hours}:{a.value.split(':')[1]}")


def _column_kind(column: str) -> str:
    title = normalize(column)
    for unit in re.findall(r"\(([^()]+)\)", title):
        if unit in _UNITS or unit == "%":
            return _UNITS.get(unit, _PERCENT)
    return next((kind for kind, words in _COLUMNS if re.search(words, title)), "")


# -- words ---------------------------------------------------------------


def _key(word: str) -> str:
    """One form for "plan", "plano" and "planos"; "região" and "regiões"."""
    for plural, singular in _PLURALS:
        if word.endswith(plural) and len(word) > len(plural) + 2:
            word = word[: -len(plural)] + singular
            break
    word = stem(word if word.endswith("ss") else word.removesuffix("s"))
    if word.endswith("m"):  # "viagem" and "viagens"
        word = word[:-1] + "n"
    short = word.rstrip("aeioy")
    return short if len(short) > 2 else word


def _words(text: str) -> frozenset[str]:
    """The words that may tell what a figure is about.

    "Monday to Wednesday" gives "~tuesday" too, which it has without saying it.
    """
    text = normalize(_SHORT_WEEK_RE.sub("lunes a viernes", text))
    within = _within(text)
    text = _JOINED_RE.sub(r"\1\2\3", _AVERAGE_RE.sub(" ", text))
    return within | frozenset(
        _SAME.get(word) or _key(_IN_FULL.get(word, word))
        for word in plain_words(text, names=_NAMES)
        if word not in _PLAIN
    ) | frozenset(_CODE_RE.findall(text))


def _within(text: str) -> frozenset[str]:
    """The days of "Monday to Friday", and the months of "June to September"."""
    found: set[str] = set()
    for first, last in _SPAN_RE.findall(text):
        for cycle in _CYCLES:
            places = [n for name in (first, last) for n, x in enumerate(cycle) if name in x]
            if len(places) == 2:
                steps = range(1, (places[1] - places[0]) % len(cycle))
                found.update(cycle[(places[0] + step) % len(cycle)][0] for step in steps)
    for groups in _ALL_WEEK_RE.findall(text):
        week = next(cycle for cycle, phrase in zip(_CYCLES, groups) if phrase)
        found.update(names[0] for names in week)
    return frozenset("~" + _key(_IN_FULL.get(name, name)) for name in found)


def _rates(text: str) -> frozenset[str]:
    """"/month" for "por mês" and "monthly"."""
    found = re.findall(r"[a-z]+", normalize(text))
    return frozenset("/" + _RATES[word] for word in found if word in _RATES)


def _letters(text: str) -> frozenset[str]:
    """"C" and "AM" name things: "Permiso C", "Bloco A"."""
    shouted = text.isupper() and len(text) > 5
    return frozenset("=" + letter.lower() for letter in _LETTER_RE.findall(text) if not shouted)


def _names(
    text: str,
    start: int = 0,
    end: int | None = None,
    *,
    figures: Sequence[Figure] | None = None,
    without: str | None = None,
) -> frozenset[str]:
    """The words of a part of a text, and its figures that are not of a family.

    "1.000 unidades" may be what sets one price apart from another. So may "Zona 2".
    """
    end = len(text) if end is None else end
    names = set(_words(text[start:end]) | _letters(text[start:end]))
    for figure in _figures(text) if figures is None else figures:
        if not start <= figure.start < end or figure.family == without:
            continue
        few = len(figure.number) < 2 and figure.kind not in ("", _CLOCK)
        names.add(f"={figure.value}{figure.kind if few else ''}")
        before = normalize(text[max(0, figure.start - 20) : figure.start])
        if _UP_TO_RE.search(before.strip() + " "):
            names.add(f"≤{figure.value}")
        called = _CALLED_RE.search(text[max(0, figure.start - 30) : figure.start])
        if called and figure.kind[:1] in ("", "#"):
            names.update(name + figure.value for name in _words(called[1]))
    return frozenset(names)
