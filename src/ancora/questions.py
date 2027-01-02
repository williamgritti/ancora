"""How much of what a question in English is about an answer talks about.

"How long does delivery take?" has one word about its topic and four that only
ask, which answers rarely repeat. Counting them all, "Standard delivery takes 5
business days" looks off topic. So the topic is also compared on its own.

Only for questions with a word that shows that they are in English, such as
"how" or "what". Patterns are matched against folded text: lowercase, without
accents.
"""

from __future__ import annotations

import re

from .textutil import STOPWORDS, normalize, stem, tokenize

__all__ = ["topic_share", "topic_words"]


# "Know-how" and "Doctor Who" are at home in other languages.
_ENGLISH_RE = re.compile(
    r"\b(?:(?<!know[- ])how|know how (?:long|soon|much|many|often|far|late|early|to|i|the|my)"
    r"|what|when|where|which|(?<!doctor )who|whom|whose|why|does|did)\b"
)

_UNIT = r"(?:second|minute|hour|day|week|month|year)"
_HOW_LONG_RE = re.compile(
    rf"\bhow (?:long|soon|much time|many (?:(?:business|working) )?{_UNIT}s)\b"
)
_HOW_MUCH_RE = re.compile(
    r"\bhow much (?:do|does|did|is|are|was|were|will|would|for|to)\b|\b(?:costs?|price)\b"
)
# "Days" is in "Mondays" and "weekdays" too. Not "the second item" or "min. order".
_TIME_RE = re.compile(
    rf"\b(?:seconds|(?!second\b){_UNIT}s?|\w*days?|instant(?:ly)?|immediate(?:ly)?|overnight)\b"
    r"|\d ?(?:h|hrs?|mins?|secs?|wks?|yrs?|[ap]\.?m)\b|\d:\d\d"
)
# "5 dollars per month", "$5 a month" and "twice a day" say nothing of how long.
_RATE_RE = re.compile(
    r"(?:\b(?:per|each|every) |/ ?"
    rf"|(?:dollars?|euros?|pounds?|usd|eur|gbp|brl|once|twice|times|\d) an? ){_UNIT}\b"
)
_PRICE_RE = re.compile(
    r"[$€£¥₹%]|\d[.,]\d\d\b|\b(?:dollars?|euros?|pounds?|reais|percent|usd|eur|gbp|brl"
    r"|costs?|charges?|complimentary|(?<!-)free|(?<!not )included)\b"
)

# These are about nothing, but some of their words can be: "How long does a good
# mattress last?" is about a good mattress.
_ASIDE_RE = re.compile(
    _HOW_LONG_RE.pattern
    + r"|\bhow (?:much|many|often|late|early|far|old|big|large)\b|\bwhat time\b"
    r"|\bto (?:arrive|get here)\b|\bgoing to\b|\blast(?:s|ed)?\W*$"
    r"|\bon average\b|\bright now\b|\bmay (?=(?:i|we|it|you|the|my)\b)"
    r"|\bgood (?:morning|afternoon|evening|day)\b|\bexcuse me\b|\bquick question\b"
    r"|(?<=\w)['’`](?:s|re|ve|ll|d|m|t)\b"
)
_ASKING = frozenset(
    """
    how what when where which who whom whose why about
    does did can could might would shall should must am been being
    don doesn didn isn aren wasn weren won couldn wouldn shouldn
    any there if me my mine so now until till before
    hi hello hey ok okay sorry please pls plz thank thanks
    usually normally typically actually exactly roughly approximately
    get got getting receive need want like know tell wait expect
    take takes took taking cost costs price
    """.split()
)
# Words of other languages there. In English: a card, a child, a phone's system.
_DROPPED = STOPWORDS - {"sim", "son", "os"}
# "In" is dropped as well, and then check-in would be check-out.
_ONE_WORD_RE = re.compile(r"\b(check|log|sign)[- ](?=in\b)")


def topic_share(question: str, answer: str) -> float:
    """The part of a question's topic that an answer mentions, from 0.0 to 1.0.

    0.0 unless it is more than half: an answer about standard delivery has one
    of the two words in a question about express delivery. Also 0.0 if the
    answer cannot be what was asked for: it is about the B1 course and not the
    A2, or has no time for "how long" or no price for "how much is".
    """
    topic = topic_words(question)
    said = set(_words(answer))
    if any(_has_digit(word) and word not in said for word in topic):
        return 0.0
    topic = [word for word in topic if not _has_digit(word)]
    if not topic or not _has_what_was_asked(question, answer):
        return 0.0
    forms = set().union(*map(_forms, said)) | {stem(word) for word in said}
    found = sum(bool({word, stem(word)} & forms or _forms(word) & said) for word in topic)
    share = found / len(topic)
    return share if share > 0.5 else 0.0


def topic_words(question: str) -> list[str]:
    """What a question is about: "delivery" in "How long does delivery take?".

    Empty if nothing shows that the question is in English, or if it is about
    nothing in particular ("How much is it?").
    """
    folded = normalize(question)
    if not _ENGLISH_RE.search(folded):
        return []
    return [word for word in _words(_ASIDE_RE.sub(" ", folded)) if word not in _ASKING]


def _words(text: str) -> list[str]:
    # "10kg" is "10 kg", and "A2" stays.
    spaced = re.sub(r"(?<=\d)(?=[a-z]{2})", " ", _ONE_WORD_RE.sub(r"\1", normalize(text)))
    words = tokenize(spaced, drop_stopwords=False, stemming=False)
    return [word for word in words if word not in _DROPPED]


def _forms(noun: str) -> set[str]:
    """A noun and its plural in "s".

    :func:`~ancora.textutil.stem` finds "boxes", but it is made for several
    languages and keeps "repair" and "repairs" apart. Cutting endings instead
    would join "car" and "care".
    """
    return {noun, noun[:-1] + "ies" if re.search(r"[^aeiou]y$", noun) else noun + "s"}


def _has_what_was_asked(question: str, answer: str) -> bool:
    asked, said = normalize(question), normalize(answer)
    if _HOW_LONG_RE.search(asked):
        return bool(_TIME_RE.search(_RATE_RE.sub(" ", said)))
    return not _HOW_MUCH_RE.search(asked) or bool(_PRICE_RE.search(said))


def _has_digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word)
