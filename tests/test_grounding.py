"""Tests for the grounding gate — the heart of the library."""

from pathlib import Path

import pytest

from ancora.chunking import chunk_documents
from ancora.grounding import GroundingChecker, is_checkable_claim
from ancora.types import Document

KB_TEXT = (
    "O prazo de entrega padrao e de 5 dias uteis para todo o Brasil. "
    "Para a regiao Norte o prazo e de 12 dias uteis. "
    "O frete custa R$ 24,90 e e gratis acima de R$ 199,00. "
    "Trocas podem ser solicitadas em ate 7 dias corridos apos o recebimento."
)


@pytest.fixture
def evidence():
    return chunk_documents(
        [Document(id="faq", text=KB_TEXT, metadata={"source": "FAQ"})],
        target_chars=500,
    )


@pytest.fixture
def checker():
    return GroundingChecker()


class TestNumericGuard:
    """The commercially important behaviour."""

    def test_correct_number_passes(self, checker, evidence):
        check = checker.check_claim("O prazo de entrega e de 5 dias uteis.", evidence)
        assert check.supported
        assert not check.unsupported_numbers

    def test_wrong_number_is_rejected_despite_high_lexical_support(self, checker, evidence):
        """The motivating case: every word matches, wrong figure, must fail."""
        check = checker.check_claim("O prazo de entrega e de 3 dias uteis.", evidence)
        assert not check.supported
        assert "3" in check.unsupported_numbers
        # High lexical similarity is precisely why a similarity checker fails here.
        assert check.support_score > 0.6

    def test_invented_price_rejected(self, checker, evidence):
        check = checker.check_claim("O frete custa R$ 19,90.", evidence)
        assert not check.supported
        assert "19.9" in check.unsupported_numbers

    def test_multiple_invented_numbers_all_reported(self, checker, evidence):
        check = checker.check_claim(
            "O frete custa R$ 19,90 e parcelamos em 10x.", evidence
        )
        assert set(check.unsupported_numbers) == {"19.9", "10"}

    def test_number_present_elsewhere_in_kb_is_not_flagged(self, checker, evidence):
        """12 appears in the KB (Norte). Only the invented figure is flagged."""
        check = checker.check_claim(
            "O frete custa R$ 19,90 e o prazo Norte e de 12 dias.", evidence
        )
        assert set(check.unsupported_numbers) == {"19.9"}

    def test_number_from_a_different_chunk_still_counts(self, checker):
        """A correct figure quoted from a neighbouring chunk is not punished."""
        chunks = chunk_documents(
            [Document(id="d", text=KB_TEXT, metadata={})], target_chars=80
        )
        check = checker.check_claim("O prazo para o Norte e de 12 dias uteis.", chunks)
        assert not check.unsupported_numbers

    def test_guard_can_be_disabled(self, evidence):
        lenient = GroundingChecker(require_numeric_support=False)
        check = lenient.check_claim("O prazo de entrega e de 3 dias uteis.", evidence)
        assert check.unsupported_numbers == ()
        assert check.supported  # now passes on lexical support alone

    def test_currency_format_does_not_matter(self, checker):
        chunks = chunk_documents(
            [Document(id="d", text="The fee is $1,500.00 per year.", metadata={})]
        )
        check = checker.check_claim("A taxa e de R$ 1.500,00 por ano.", chunks)
        assert not check.unsupported_numbers


class TestLexicalSupport:
    def test_fabricated_policy_rejected(self, checker, evidence):
        check = checker.check_claim(
            "Oferecemos garantia estendida vitalicia para eletronicos.", evidence
        )
        assert not check.supported
        assert check.support_score < 0.5

    def test_paraphrase_accepted(self, checker, evidence):
        check = checker.check_claim("Trocas sao solicitadas em ate 7 dias corridos.", evidence)
        assert check.supported

    def test_hedged_claim_uses_lower_bar(self, evidence):
        """A hedged sentence asserts less, so it clears a lower bar.

        Both claims sit in the 0.50-0.57 coverage band; only the thresholds
        differ, which isolates the hedge mechanism itself.
        """
        strict = GroundingChecker(support_threshold=0.6, hedged_threshold=0.45)
        plain = strict.check_claim(
            "A entrega ocorre em dias uteis conforme a regiao contratada.", evidence
        )
        hedged = strict.check_claim(
            "Geralmente a entrega ocorre em dias uteis conforme a regiao contratada.",
            evidence,
        )
        assert not plain.supported, "plain claim should miss the strict bar"
        assert hedged.supported, "hedged claim should clear the relaxed bar"

    def test_supporting_chunk_ids_recorded(self, checker, evidence):
        check = checker.check_claim("O frete custa R$ 24,90.", evidence)
        assert check.supporting_chunk_ids


class TestClaimFiltering:
    @pytest.mark.parametrize(
        "text",
        [
            "Ola!", "Bom dia", "Obrigado!", "Posso ajudar com mais alguma coisa?",
            "Qual o seu CEP?", "Claro.", "Hello", "Thanks!",
        ],
    )
    def test_non_claims_skipped(self, text):
        assert not is_checkable_claim(text)

    @pytest.mark.parametrize(
        "text",
        ["O prazo e de 5 dias uteis.", "O frete custa R$ 24,90.", "Trocas em 7 dias."],
    )
    def test_real_claims_checked(self, text):
        assert is_checkable_claim(text)

    def test_empty_is_not_a_claim(self):
        assert not is_checkable_claim("")
        assert not is_checkable_claim("   ")


class TestReadmeExample:
    def test_motivating_case_matches_the_readme(self, checker):
        source = chunk_documents(
            [Document(id="faq", text="O prazo de entrega padrão é de 5 dias úteis.")]
        )
        (check,) = checker.check_answer("O prazo de entrega é de 3 dias úteis.", source)
        readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
        assert f"claim:         {check.claim}\n" in readme
        assert f"support_score: {check.support_score:.2f}\n" in readme
        assert f"reason:        {check.reason}\n" in readme


class TestCheckAnswer:
    def test_greeting_plus_fact_checks_only_the_fact(self, checker, evidence):
        checks = checker.check_answer(
            "Ola! O prazo de entrega e de 5 dias uteis. Posso ajudar em algo mais?",
            evidence,
        )
        assert len(checks) == 1
        assert checks[0].supported

    def test_mixed_answer_flags_only_the_bad_sentence(self, checker, evidence):
        checks = checker.check_answer(
            "O frete custa R$ 24,90. O prazo e de 3 dias uteis.", evidence
        )
        assert len(checks) == 2
        assert checks[0].supported
        assert not checks[1].supported

    def test_empty_answer(self, checker, evidence):
        assert checker.check_answer("", evidence) == ()

    def test_no_evidence_rejects_everything(self, checker):
        checks = checker.check_answer("O prazo e de 5 dias uteis.", [])
        assert all(not c.supported for c in checks)


class TestValidation:
    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_invalid_thresholds_rejected(self, bad):
        with pytest.raises(ValueError):
            GroundingChecker(support_threshold=bad)


class TestStatementsSharingASentence:
    """A true statement used to vouch for the false one an emoji away."""

    RIGHT = "O prazo de entrega padrão é de 5 dias úteis para todo o Brasil"

    @pytest.fixture
    def shop(self):
        return chunk_documents(
            [
                Document(id="entregas", text=f"{self.RIGHT}."),
                Document(
                    id="pagamento",
                    text="Aceitamos Pix e cartão. Pix tem 5% de desconto. "
                    "O boleto vence em 3 dias úteis.",
                ),
                Document(id="cupom", text="O cupom da primeira compra dá 10% de desconto."),
                Document(id="trocas", text="Trocas podem ser solicitadas em até 7 dias corridos."),
            ]
        )

    @pytest.mark.parametrize("between", ["! 😊 ", " 😊 ", "!😊", " :) ", "!** ", ".” ", "! 🎉🎉 "])
    @pytest.mark.parametrize("wrong", ["A troca é sempre grátis", "O frete custa R$ 7"])
    def test_a_false_statement_is_caught_on_either_side(self, checker, shop, between, wrong):
        checks = checker.check_answer(f"{wrong}{between}{self.RIGHT}.", shop)
        assert [c.supported for c in checks] == [False, True]
        checks = checker.check_answer(f"{self.RIGHT}{between}{wrong}.", shop)
        assert [c.supported for c in checks] == [True, False]

    def test_two_true_statements_from_different_pages_pass(self, checker, shop):
        answer = f"{self.RIGHT} 😊 Trocas podem ser solicitadas em até 7 dias corridos!"
        assert [c.supported for c in checker.check_answer(answer, shop)] == [True, True]

    def test_a_figure_is_checked_with_the_subject_before_the_emoji(self, checker, shop):
        """The payment page has "3 dias úteis", but this is about delivery."""
        for days, supported in (("5", True), ("3", False)):
            answer = f"O prazo de entrega é ótimo! 🚚 São {days} dias úteis!"
            assert [c.supported for c in checker.check_answer(answer, shop)] == [supported]

    @pytest.mark.parametrize(
        "follow_up", ["O produto chega em {}", "São só {} após a confirmação do pagamento"]
    )
    def test_generic_words_do_not_make_a_subject(self, checker, shop, follow_up):
        for days, supported in (("5 dias úteis", True), ("3 dias úteis", False)):
            answer = f"O prazo de entrega é ótimo! 😊 {follow_up.format(days)}!"
            checks = checker.check_answer(answer, shop)
            assert all(c.supported for c in checks) is supported, answer

    def test_a_short_item_is_not_hidden_by_the_one_before(self, checker, shop):
        checks = checker.check_answer("O boleto vence em 3 dias úteis 😊 Entrega em 3 dias úteis", shop)
        assert [c.supported for c in checks] == [True, False]

    def test_a_vague_figure_must_come_from_the_page_the_reply_is_about(self, checker, shop):
        """Both pages speak of "o prazo", but the reply is about delivery."""
        refund = Document(id="reembolso", text="O prazo de reembolso é de 10 dias úteis.")
        pages = [*shop, *chunk_documents([refund])]
        for days, supported in (("5", True), ("10", False)):
            answer = f"O prazo de entrega é ótimo! 😊 O prazo é de {days} dias úteis!"
            assert all(c.supported for c in checker.check_answer(answer, pages)) is supported
        answer = f"{self.RIGHT} 😊 O prazo de reembolso é de 10 dias úteis"
        assert [c.supported for c in checker.check_answer(answer, pages)] == [True, True]

    @pytest.mark.parametrize(
        "extra, discount",
        [
            ("", "Pagando com Pix à vista, o desconto na compra é de 8%"),
            (" O frete custa R$ 20.", "Pix à vista no Brasil tem desconto na compra de 8%"),
        ],
        ids=["page without figures", "another page fits better"],
    )
    def test_an_overview_page_does_not_block_a_right_figure(self, checker, extra, discount):
        """It shares the most words with the reply, but not the figure."""
        overview = "Ajuda: prazo de entrega padrão, pagando com Pix, desconto na compra à vista."
        delivery = "O prazo de entrega padrão no Brasil é de 5 dias"
        pages = chunk_documents(
            [
                Document(id="ajuda", text=overview + extra),
                Document(id="entregas", text=f"{delivery}."),
                Document(id="pagamento", text=f"{discount}."),
            ]
        )
        checks = checker.check_answer(f"{delivery} 😊 {discount}", pages)
        assert [c.supported for c in checks] == [True, True]

    def test_an_emoji_without_figures_in_the_sources(self, checker):
        pages = chunk_documents([Document(id="trocas", text="A troca é grátis. O frete é fixo.")])
        checks = checker.check_answer("A troca é grátis 😊 Frete fixo de R$ 5", pages)
        assert [c.supported for c in checks] == [True, False]

    def test_the_minimum_length_of_a_claim_applies_to_statements(self, shop):
        checks = GroundingChecker(min_content_tokens=4).check_answer(
            f"Troca sempre grátis! 😊 {self.RIGHT}", shop
        )
        assert checks[0].claim.startswith("Troca")

    def test_a_checker_that_overrides_check_claim_still_works(self, shop):
        class Custom(GroundingChecker):
            def check_claim(self, claim, evidence, idf=None):
                return super().check_claim(claim, evidence, idf)

        assert all(c.supported for c in Custom().check_answer(f"{self.RIGHT}.", shop))

    def test_a_figure_from_another_page_does_not_pass_for_this_one(self, checker, shop):
        listed = "✅ Aceitamos Pix e cartão ✅ Pix tem {} de desconto"
        assert all(c.supported for c in checker.check_answer(listed.format("5%"), shop))
        checks = checker.check_answer(listed.format("10%"), shop)
        assert [c.unsupported_numbers for c in checks] == [(), ("10%",)]

    def test_an_emoji_inside_a_statement_changes_nothing(self, checker, shop):
        words = self.RIGHT.split()
        for i in range(1, len(words)):
            answer = " ".join([*words[:i], "🚚", *words[i:]])
            assert all(c.supported for c in checker.check_answer(answer, shop)), answer
