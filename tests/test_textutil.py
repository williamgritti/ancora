import re
import time

import pytest

from ancora.textutil import (
    canonical_number,
    condition_words,
    extract_numbers,
    measures,
    normalize,
    split_sentences,
    split_statements,
    subject_words,
    tokenize,
)


class TestNormalize:
    def test_strips_accents_and_case(self):
        assert normalize("PRAZO de Entrega É Ótimo") == "prazo de entrega e otimo"

    def test_collapses_whitespace(self):
        assert normalize("  a\n\tb   c  ") == "a b c"

    def test_empty(self):
        assert normalize("") == ""
        assert normalize(None) == ""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("São Paulo", "sao paulo"),
            ("Città", "citta"),
            ("naïve café", "naive cafe"),
            ("ÀÉÎÕÜ", "aeiou"),
        ],
    )
    def test_multilingual(self, text, expected):
        assert normalize(text) == expected


class TestTokenize:
    def test_drops_stopwords_by_default(self):
        assert tokenize("o prazo de entrega") == ["prazo", "entrega"]

    def test_keeps_stopwords_when_asked(self):
        assert "de" in tokenize("o prazo de entrega", drop_stopwords=False)

    def test_keeps_formatted_numbers_intact(self):
        # The critical case: a price must not shatter into 1/500/00
        assert "1.500,00" in tokenize("custa R$ 1.500,00")

    def test_empty(self):
        assert tokenize("") == []


class TestCanonicalNumber:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("1.500,00", "1500"),   # pt-BR / it-IT
            ("1,500.00", "1500"),   # en-US
            ("1500", "1500"),
            ("1500.0", "1500"),
            ("1.5", "1.5"),
            ("3,5", "3.5"),
            ("R$ 24,90", "24.9"),
            ("$1,234,567.89", "1234567.89"),
            ("0.75", "0.75"),
            ("1.000.000", "1000000"),
        ],
    )
    def test_canonicalisation(self, raw, expected):
        assert canonical_number(raw) == expected

    def test_cross_locale_equality(self):
        """The property the numeric guard depends on."""
        assert canonical_number("R$ 1.500,00") == canonical_number("$1,500.00")
        assert canonical_number("1.500,00") == canonical_number("1500")

    @pytest.mark.parametrize("raw", ["", "abc", None, "R$"])
    def test_non_numbers(self, raw):
        assert canonical_number(raw) is None


class TestExtractNumbers:
    def test_currency_and_percent(self):
        assert extract_numbers("Custa R$ 1.500,00 com 30% de desconto") == ["1500", "30%"]

    def test_english_equivalent_matches(self):
        assert extract_numbers("It costs $1,500.00 with 30 percent off") == ["1500", "30%"]

    def test_percent_distinct_from_bare_number(self):
        assert extract_numbers("30%") != extract_numbers("30")

    def test_order_preserved(self):
        assert extract_numbers("5 dias, 7 dias, 12 dias") == ["5", "7", "12"]

    def test_none_present(self):
        assert extract_numbers("sem numeros aqui") == []
        assert extract_numbers("") == []


class TestSplitSentences:
    def test_basic(self):
        out = split_sentences("Prazo e 5 dias. Frete e gratis. Trocas em 7 dias.")
        assert len(out) == 3

    def test_does_not_split_decimals(self):
        out = split_sentences("Custa R$ 1.500,00 no total.")
        assert len(out) == 1

    def test_does_not_split_abbreviations(self):
        out = split_sentences("Conforme o art. 5 da lei aplicavel.")
        assert len(out) == 1

    def test_bullets_become_sentences(self):
        out = split_sentences("Regras:\n- prazo de 5 dias\n- frete gratis")
        assert len(out) == 3

    def test_empty(self):
        assert split_sentences("") == []
        assert split_sentences("   ") == []


FALSE = "A troca é sempre grátis"
TRUE = "O prazo de entrega é de 5 dias úteis"


class TestSplitStatements:
    """What stands between two statements in a chat reply is rarely ". "."""

    @pytest.mark.parametrize(
        "between",
        ["! 😊 ", " 😊 ", "!😊", "😊", " 🎉🎉 ", " ❤️ ", " 👨\u200d👩\u200d👧 "]
        + [" • ", " | ", " :) ", ":) ", "! :D ", "… ", "... ", "‼️ ", " ℹ️ "],
    )
    @pytest.mark.parametrize("second", [TRUE, TRUE[0].lower() + TRUE[1:]])
    def test_emoji_and_marks_end_a_statement(self, between, second):
        first, last = split_statements(f"{FALSE}{between}{second}")
        assert first.rstrip("!….") == FALSE
        assert last == second

    @pytest.mark.parametrize(
        "text",
        [
            f"*{FALSE}!* {TRUE}",
            f"**{FALSE}.** {TRUE}",
            f"{FALSE}! **{TRUE}**",
            f"“{FALSE}.” {TRUE}",
            f"({FALSE}.) {TRUE}",
            f"{FALSE}!{TRUE}",
            f"{FALSE}!{TRUE.lower()}",
            f"{FALSE}.{TRUE}",
            f"{FALSE}?{TRUE}",
            f"{FALSE}; {TRUE.lower()}",
            "Troca grátis! 😊 com entrega em 5 dias úteis",
            "A troca de produtos é sempre grátis 😊 com entrega em 5 dias úteis",
            "Frete R$ 10 😊 com entrega em 5 dias úteis",
            f"O frete custa R$ 7. {TRUE.lower()}",
            f"{FALSE}. {TRUE.lower()}",
            f"✅ {FALSE} ✅ {TRUE}",
        ],
    )
    def test_bold_quotes_and_lowercase_do_not_join_statements(self, text):
        assert len(split_statements(text)) == 2

    @pytest.mark.parametrize(
        "text",
        [
            # The figure needs the words before it, wherever the emoji falls.
            "A entrega é rápida! 😊 São apenas 3 dias úteis",
            "Prazo de entrega 📦 3 dias úteis",
            "Taxa de matrícula 👉 R$ 99 à vista",
            "3 dias úteis 😊 é o prazo de entrega",
            "A entrega é rápida! 😊 Seu pedido chega em até 5 dias úteis",
            "A entrega é rápida! 😊 São só 5 dias após a confirmação do pagamento",
            "A entrega é rápida! 😊 Leva no máximo 5 dias úteis",
            "Standard shipping is fast! 😊 You get it within 5 business days",
            "Standard shipping is fast! 😊 It's just 5 business days",
            # The phrase goes on after the emoji.
            "A clínica abre 🏥 de segunda a sexta, das 7h às 19h",
            "Our support team 👩‍💻 is open Monday to Friday",
            "Olá, 😊 seguem os dados do pedido",
            f"{TRUE} 😊 rapidinho",
            "Só 3 dias úteis 😊 no seu pedido 😊 a entrega é rápida",
            "Formas de pagamento: 💳 cartão de crédito",
            "Olá! 😊 Às 16h",
            # Not the end of anything.
            "O prazo é de aprox. cinco dias úteis",
            "Procure o atendente J. da Silva na loja",
            "Observação importante:Prazo de entrega sujeito a alteração",
            "O atendimento vai até as 6 p.m. de segunda a sexta",
            "O pedido custa R$ 1.500,00 no total",
            "Fale com a loja.com.br pelo site",
            "Prazo de entrega → cinco dias úteis",
            "Entrega (grátis) em todo o Brasil",
            TRUE,
            "",
        ],
    )
    def test_one_statement_stays_whole(self, text):
        assert split_statements(text) == [text]

    def test_a_fragment_in_the_middle_joins_what_precedes_it(self):
        text = f"A entrega é rápida 😊 só 5 dias 🎉 {FALSE}"
        assert split_statements(text) == ["A entrega é rápida 😊 só 5 dias", FALSE]

    def test_no_word_or_figure_is_lost(self):
        text = f"1️⃣ {TRUE} 2️⃣ ({FALSE}) :) 24h ✅ “Pix” com 5% 🙏"
        kept = " ".join(split_statements(text))
        assert re.findall(r"\w+", kept) == re.findall(r"\w+", text)

    @pytest.mark.parametrize(
        "item", ["Entrega em 3 dias úteis", "Garantia: 6 meses", "Shipping is $5"]
    )
    def test_one_word_is_enough_to_say_what_a_figure_is_about(self, item):
        assert split_statements(f"{TRUE} 😊 {item}") == [TRUE, item]
        assert split_statements(f"{item} 😊 {TRUE}") == [item, TRUE]

    @pytest.mark.parametrize("unit", ["3 dias 😊 ", "a! ", ". ", "ab. ", "😊", "Troca grátis 😊 "])
    def test_repetition_takes_linear_time(self, unit):
        started = time.perf_counter()
        split_statements(unit * (40_000 // len(unit)))
        assert time.perf_counter() - started < 2

    def test_minimum_tokens(self):
        text = "Frete grátis 😊 Troca sem custo"
        assert len(split_statements(text)) == 2
        assert split_statements(text, min_tokens=5) == [text]
        assert split_statements("Oi 😊 Frete", min_tokens=0) == ["Oi", "Frete"]

    def test_abbreviation_before_an_emoji_still_ends_the_statement(self):
        assert len(split_statements(f"Loja Sol Ltda. 😊 {TRUE}")) == 2


@pytest.mark.parametrize(
    "text, words",
    [
        ("São 5 dias úteis após a confirmação do pagamento", []),
        ("O valor é de aproximadamente R$ 15", []),
        ("It should take no more than 5 business days", []),
        ("Após 10 dias sem pagar o plano é cancelado", ["sem", "pagar", "plano", "cancelado"]),
        ("After 10 days without payment, it is locked", ["without", "payment", "locked"]),
    ],
)
def test_subject_words(text, words):
    assert subject_words(text) == tokenize(" ".join(words))


@pytest.mark.parametrize(
    "text, kinds",
    [
        ("R$ 24,90", {"real"}),
        ("15 reais", {"real"}),
        ("It costs $15", {"dollar"}),
        ("US$ 15 ou 15 dólares", {"dollar"}),
        ("€15 or £15", {"euro", "pound"}),
        ("R$ 99 mensais, na mensalidade", {"real", "month"}),
        ("a weekly fee, billed annually", {"week", "year"}),
        ("5%", {"percentage"}),
        ("10 por cento", {"percentage"}),
        ("5 dias úteis", {"day", "working"}),
        ("14 months", {"month"}),
        ("das 9h às 19h30", {"hour"}),
        ("às 8:30", {"hour"}),
        ("2 pm", {"hour"}),
        ("3 unidades", set()),
    ],
)
def test_measures(text, kinds):
    assert measures(text) == kinds


@pytest.mark.parametrize(
    "text, words",
    [
        ("São 5 dias úteis após a confirmação do pagamento", ["confirmacao", "pagamento"]),
        ("5% after the signature", ["signature"]),
        ("É a partir das 14h", []),
        ("After 3 business days", []),
        ("São no máximo 5 dias úteis", []),
    ],
)
def test_condition_words(text, words):
    assert condition_words(text) == tokenize(" ".join(words))


def test_a_plan_named_business_is_a_subject():
    assert subject_words("The Business plan") == tokenize("Business plan")
    assert subject_words("It takes 5 business days") == []
