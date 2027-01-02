"""Tests for the grounding gate — the heart of the library."""

import time
from pathlib import Path

import pytest

from ancora.chunking import chunk_documents
from ancora.grounding import GroundingChecker, is_checkable_claim
from ancora.textutil import tokenize
from ancora.types import Chunk, ClaimCheck, Document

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


class TestRelevance:
    def test_words_that_only_ask_do_not_hide_the_topic(self, checker):
        reply = "Standard delivery takes 5 business days."
        evidence = [Chunk(id="a#0", doc_id="a", text=reply, start=0, end=len(reply))]
        assert checker.relevance("How long does delivery take?", reply, evidence) == 0.5
        for topic in ("express delivery", "delivery to Norway", "a refund"):
            assert checker.relevance(f"How long does {topic} take?", reply, evidence) < 0.25

    def test_the_topic_never_lowers_the_score(self, checker):
        assert checker.relevance("What is the delivery time?", "Delivery time: 5 days.", []) > 0.6

    @pytest.mark.parametrize("question", ["A entrega leva quanto tempo?", "Inclui know-how?"])
    def test_other_languages_are_scored_by_every_word(self, checker, evidence, question):
        reply = "A entrega inclui seguro."
        words, said = tokenize(question), set(tokenize(reply))
        score = checker.relevance(question, reply, evidence)
        assert score == checker._coverage(words, said, checker._idf(evidence))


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


class TestFigureWithoutASubject:
    """"São 3 dias úteis." is true of any page that mentions three days."""

    @pytest.fixture
    def shop(self):
        return chunk_documents(
            [
                Document(
                    id="entrega",
                    text="O prazo de entrega é de 5 dias úteis. O frete custa R$ 24,90.",
                ),
                Document(
                    id="pagamento",
                    text="O Pix tem 5% de desconto. O boleto vence em 3 dias úteis.",
                ),
                Document(id="cupom", text="O cupom da primeira compra dá 10% de desconto."),
                Document(
                    id="contato",
                    text="Entre em contato pelo chat: é tudo bem fácil. Resposta em 2 dias úteis.",
                ),
            ]
        )

    @staticmethod
    def passes(checker, answer, evidence, question=""):
        checks = checker.check_answer(answer, evidence, question=question)
        assert checks
        return all(c.supported for c in checks)

    @pytest.mark.parametrize(
        "answer",
        [
            "O prazo de entrega é ótimo. São {} dias úteis.",
            "O prazo de entrega é ótimo! Leva só {} dias úteis!",
            "O prazo de entrega é ótimo. Ele é de {} dias úteis.",
            "O prazo de entrega é ótimo. Você recebe em até {} dias úteis.",
            "Olá! O prazo de entrega é ótimo. Tudo bem? São {} dias úteis.",
            "Prazo de entrega:\n{} dias úteis",
            "Entrega:\n{} dias úteis",
            "Quer saber o prazo de entrega? São {} dias úteis.",
            "O frete custa R$ 24,90. O prazo de entrega é ótimo. São {} dias úteis.",
            "O prazo de entrega é ótimo. O frete custa R$ 24,90. São {} dias úteis.",
            "O prazo de entrega é ótimo. Obrigado pelo contato! São {} dias úteis.",
        ],
    )
    def test_it_is_checked_with_the_sentence_that_has_one(self, checker, shop, answer):
        assert self.passes(checker, answer.format(5), shop)
        assert not self.passes(checker, answer.format(3), shop)

    def test_a_figure_of_one_word_is_not_skipped(self, checker, shop):
        assert self.passes(checker, "O Pix tem desconto. São 5%.", shop)
        assert not self.passes(checker, "O Pix tem desconto. São 10%.", shop)
        assert not self.passes(checker, "O Pix tem desconto. 10%.", shop)
        assert self.passes(checker, "E o desconto do Pix? 5%.", shop)
        assert not self.passes(checker, "E o desconto do Pix? 10%.", shop)

    @pytest.mark.parametrize(
        "answer, right, wrong",
        [
            ("O frete é simples. O valor é R$ {}.", "24,90", "15"),
            ("O frete é simples. Ele custa R$ {}.", "24,90", "15"),
            ("O frete é simples. O custo é de aproximadamente R$ {}.", "24,90", "15"),
            ("Shipping is simple. The price is ${}.", "8", "15"),
            ("Shipping is simple. It should cost around ${}.", "8", "15"),
        ],
    )
    def test_price_and_time_do_not_name_a_subject(self, checker, answer, right, wrong):
        pages = chunk_documents(
            [
                Document(id="frete", text="O frete custa R$ 24,90."),
                Document(id="vaga", text="A vaga de garagem custa R$ 15."),
                Document(id="shipping", text="Shipping costs $8."),
                Document(id="parking", text="Parking costs $15."),
            ]
        )
        assert self.passes(checker, answer.format(right), pages)
        assert not self.passes(checker, answer.format(wrong), pages)

    def test_the_report_shows_what_the_figure_was_read_with(self, checker, shop):
        checks = checker.check_answer("O prazo de entrega é ótimo. São 3 dias úteis.", shop)
        assert [c.supported for c in checks] == [True, False]
        assert checks[1].claim == "São 3 dias úteis."
        assert checks[1].unsupported_numbers == ("3",) and not checks[1].supporting_chunk_ids
        assert 'read with "O prazo de entrega é ótimo."' in checks[1].reason
        checks = checker.check_answer("O prazo de entrega é ótimo. São 5 dias úteis.", shop)
        assert [c.claim for c in checks] == ["O prazo de entrega é ótimo.", "São 5 dias úteis."]
        assert checks[1].reason == "" and checks[1].context == "O prazo de entrega é ótimo."

    @pytest.mark.parametrize(
        "answer",
        [
            "São {} dias úteis.",
            "Seu pedido chega em {} dias úteis.",
            "Obrigado pelo contato! São {} dias úteis.",
            "São {} dias úteis. O frete custa R$ 24,90.",
            "São {} dias úteis. O prazo de entrega é ótimo.",
            "O frete custa R$ 24,90. Seu pedido chega em {} dias úteis.",
            "Pagamento:\nO Pix tem 5% de desconto.\nEnvio:\n{} dias úteis",
        ],
    )
    def test_the_question_can_be_the_subject(self, checker, shop, answer):
        for question in ("Qual o prazo de entrega?", "Oi, tudo bem? Aceita Pix e qual a entrega?"):
            assert self.passes(checker, answer.format(5), shop, question)
            assert not self.passes(checker, answer.format(7), shop, question)
        assert not self.passes(checker, answer.format(2), shop, "Qual o prazo de entrega?")

    def test_the_words_of_the_question_need_no_source(self, checker, shop):
        question = "Gostaria muito de saber quanto economizo de desconto pagando hoje com Pix"
        assert self.passes(checker, "São 5%.", shop, question)
        assert not self.passes(checker, "São 10%.", shop, question)

    def test_what_the_reply_says_beats_the_question(self, checker, shop):
        answer = "O boleto tem vencimento. São {} dias úteis."
        assert self.passes(checker, answer.format(3), shop, "E o boleto?")
        assert not self.passes(checker, answer.format(2), shop, "E o boleto?")

    def test_small_talk_is_not_a_subject(self, checker, shop):
        """The contact page says "tudo bem" as well."""
        answer = "O prazo de entrega é ótimo. Tudo bem? São {} dias úteis."
        assert self.passes(checker, answer.format(5), shop)
        assert not self.passes(checker, answer.format(2), shop)

    def test_the_unit_has_to_match_too(self, checker):
        pages = chunk_documents([Document(id="trial", text="The free trial lasts 14 days.")])
        assert self.passes(checker, "The free trial is free. It lasts 14 days.", pages)
        assert not self.passes(checker, "The free trial is free. It lasts 14 months.", pages)

    def test_a_similar_unit_or_a_made_up_condition_is_caught(self, checker, shop):
        lead = "O prazo de entrega é ótimo. São 5 dias"
        assert self.passes(checker, f"{lead} úteis.", shop)
        checks = checker.check_answer(f"{lead} corridos.", shop)
        assert not checks[1].supported and "another unit" in checks[1].reason
        checks = checker.check_answer("O Pix tem desconto. São 5% após a assinatura.", shop)
        assert not checks[1].supported and "condition" in checks[1].reason
        assert self.passes(checker, "O Pix tem desconto. São no máximo 5%.", shop)
        answer = "O boleto tem vencimento. São 3 dias úteis após o desconto do Pix."
        assert self.passes(checker, answer, shop)

    @pytest.mark.parametrize("condition", ["após a aprovação", "depois que", "após confirmado"])
    def test_a_condition_may_be_paraphrased(self, checker, condition):
        page = "A entrega leva 5 dias úteis após a confirmação do pagamento."
        pages = chunk_documents([Document(id="entrega", text=page)])
        answer = f"A entrega é feita após o pagamento. São 5 dias úteis {condition} do pagamento."
        assert self.passes(checker, answer, pages)

    @pytest.mark.parametrize(
        "page, right, wrong",
        [
            ("O plano Pro custa US$ 99 e inclui suporte.", "US$ 99", "R$ 99"),
            ("O plano Pro custa US$ 99 e inclui suporte.", "99 dólares", "99 reais"),
            ("O plano Pro custa € 99 e inclui suporte.", "99 euros", "99 dólares"),
            ("O plano Pro custa R$ 99 mensais, com suporte.", "R$ 99 por mês", "R$ 99 por ano"),
            ("A mensalidade do plano Pro é R$ 99.", "R$ 99 por mês", "R$ 99 por semana"),
        ],
    )
    def test_the_currency_and_the_period_have_to_match(self, checker, page, right, wrong):
        pages = chunk_documents([Document(id="planos", text=page)])
        assert self.passes(checker, f"Quer o plano Pro? O valor é {right}.", pages)
        assert not self.passes(checker, f"Quer o plano Pro? O valor é {wrong}.", pages)

    def test_a_phone_number_is_a_figure_too(self, checker):
        pages = chunk_documents([Document(id="contato", text="O telefone é (11) 4002-8922.")])
        assert self.passes(checker, "Qual o telefone? (11) 4002-8922.", pages)
        assert not self.passes(checker, "Qual o telefone? (11) 4002-8900.", pages)
        pages += chunk_documents([Document(id="loja", text="A loja abre das 9h às 18h.")])
        answer = "Qual o telefone da loja?\nA loja abre das 9h às 18h.\n(11) 4002-8922"
        assert self.passes(checker, answer, pages, "Qual o telefone?")

    def test_a_percentage_may_be_spelled_out_in_the_source(self, checker):
        for text in ("O Pix tem 5 por cento de desconto.", "Desconto do Pix (em %): 5"):
            pages = chunk_documents([Document(id="pix", text=text)])
            assert self.passes(checker, "E o Pix? 5%.", pages)
            assert self.passes(checker, "O Pix tem 5% de desconto.", pages)
            assert not self.passes(checker, "E o Pix? 6%.", pages)

    def test_a_figure_without_a_unit(self, checker):
        pages = chunk_documents(
            [
                Document(id="kit", text="O kit completo tem 4 peças."),
                Document(id="cabo", text="O cabo tem 3 pontas."),
            ]
        )
        assert self.passes(checker, "O kit é completo. São 4 no total.", pages)
        assert not self.passes(checker, "O kit é completo. São 3 no total.", pages)

    def test_the_figure_decides_nothing_when_figures_are_not_checked(self, shop):
        checker = GroundingChecker(require_numeric_support=False)
        assert self.passes(checker, "O prazo de entrega é ótimo. São 9 dias úteis.", shop)
        assert self.passes(checker, "O cupom é da primeira compra. São 3 dias úteis.", shop)

    def test_the_page_about_the_question_needs_figures_of_that_kind(self, checker):
        """A page with the class hours does not decide what the course costs."""
        pages = chunk_documents(
            [
                Document(id="classes", text="The intensive course has classes of 3 hours."),
                Document(id="prices", text="The intensive course costs $690."),
            ]
        )
        answer = "The intensive course has classes of 3 hours. It costs $690."
        assert self.passes(checker, answer, pages, "How long are the intensive course classes?")

    def test_a_subject_whose_page_has_no_such_figure_is_not_enough(self, checker):
        pages = chunk_documents(
            [
                Document(id="entrega", text="A entrega é feita pelos Correios em 1 tentativa."),
                Document(id="pagamento", text="O boleto vence em 3 dias úteis."),
            ]
        )
        answer = "A entrega é feita pelos Correios. São 3 dias úteis."
        assert not self.passes(checker, answer, pages)

    def test_a_reply_may_answer_a_question_no_page_is_about(self, checker, shop):
        question = "Qual o prazo de entrega e o desconto do Pix?"
        assert self.passes(checker, "São 5%.", shop, question)
        assert self.passes(checker, "São 3 dias úteis.", shop, "Vocês abrem no feriado?")

    def test_the_nearest_subject_with_such_figures_decides(self, checker, shop):
        answer = "O boleto tem vencimento. A entrega é rápida. São {} dias úteis."
        assert self.passes(checker, answer.format(5), shop)
        assert not self.passes(checker, answer.format(3), shop)
        answer = "O boleto tem vencimento. O cupom é da primeira compra. São {} dias úteis."
        assert self.passes(checker, answer.format(3), shop)
        assert not self.passes(checker, answer.format(5), shop)

    @pytest.mark.parametrize("name", ["Envio:", "**Envio**:"])
    def test_a_heading_no_page_mentions_ends_the_section(self, checker, shop, name):
        answer = f"Pagamento:\nO boleto tem vencimento.\n{name}\n5 dias úteis"
        assert self.passes(checker, answer, shop)

    def test_the_page_about_the_subject_wins_over_a_similar_one(self, checker):
        """In the example, delivery, payment and return pages all share "dias úteis"."""
        folder = Path(__file__).parents[1] / "examples" / "knowledge-base"
        pages = chunk_documents(
            [Document(id=f.stem, text=f.read_text("utf-8")) for f in sorted(folder.iterdir())]
        )
        for lead in ("A entrega é rápida", "O prazo de entrega é ótimo"):
            assert self.passes(checker, f"{lead}. Você recebe em até 5 dias úteis!", pages)
            assert not self.passes(checker, f"{lead}. Você recebe em até 3 dias úteis!", pages)
        answer = "O prazo de entrega é ótimo. O prazo é de 10 dias úteis!"
        assert not self.passes(checker, answer, pages)

    def test_a_sentence_with_its_own_subject_is_left_alone(self, checker, shop):
        answer = "O prazo de entrega é de 5 dias úteis. O boleto vence em 3 dias úteis."
        checks = checker.check_answer(answer, shop)
        assert [c.claim for c in checks] == answer.replace(". ", ".|").split("|")
        assert all(c.supported for c in checks)
        assert self.passes(checker, "O prazo de entrega é ótimo. O boleto vence em 3 dias.", shop)

    @pytest.mark.parametrize("opening", ["Maria!", "Olá, Maria!", "Olá, tudo bem?", "Claro!"])
    def test_a_name_or_a_greeting_is_not_a_subject(self, checker, shop, opening):
        checks = checker.check_answer(f"{opening} São 5 dias úteis.", shop)
        assert [(c.claim, c.supported) for c in checks] == [("São 5 dias úteis.", True)]

    def test_list_numbers_are_not_figures(self, checker, shop):
        for lead in ("O frete custa R$ 24,90", "O prazo de entrega é ótimo"):
            answer = f"{lead}:\n1. O Pix tem 5% de desconto.\n2. O boleto vence em 3 dias úteis."
            checks = checker.check_answer(answer, shop)
            assert len(checks) == 3 and all(c.supported for c in checks)

    def test_a_count_that_opens_a_list_is_not_a_figure_of_the_page(self, checker):
        pages = chunk_documents(
            [
                Document(
                    id="pagamento",
                    text="Aceitamos Pix, boleto e cartão. O Pix dá 5% de desconto.",
                )
            ]
        )
        answer = "Aceitamos Pix, boleto e cartão. São 3:\n- Pix\n- Boleto\n- Cartão"
        assert self.passes(checker, answer, pages)

    def test_the_question_does_not_excuse_what_the_reply_got_wrong(self, checker, shop):
        answer = "O prazo de entrega é ótimo. São {} dias úteis."
        question = "Paguei no boleto, qual o prazo de entrega?"
        assert self.passes(checker, answer.format(5), shop, question)
        assert not self.passes(checker, answer.format(3), shop, question)

    def test_the_unit_in_the_question_is_not_its_subject(self, checker):
        pages = chunk_documents(
            [
                Document(id="pagamento", text="O boleto vence em 3 dias úteis, e só dias úteis."),
                Document(id="entrega", text="A entrega leva 5 dias."),
            ]
        )
        question = "Em quantos dias úteis? E a entrega?"
        assert self.passes(checker, "São 5 dias.", pages, question)
        assert not self.passes(checker, "São 3 dias.", pages, question)

    @pytest.mark.parametrize("order", [1, -1])
    def test_a_page_that_only_mentions_the_subject_does_not_decide(self, checker, order):
        docs = [
            Document(id="returns", text="Returns take 30 days from delivery. Refunds take 7 days."),
            Document(id="delivery", text="Delivery takes 5 days. Shipping costs $8."),
        ]
        pages = chunk_documents(docs[::order])
        assert self.passes(checker, "And delivery? It takes 5 days.", pages)
        assert not self.passes(checker, "And delivery? It takes 7 days.", pages)

    @pytest.mark.parametrize("size", [40, 700])
    def test_the_sentence_about_the_subject_decides_within_a_page(self, checker, size):
        text = (
            "O boleto vence em 3 dias. A entrega leva 5 dias.\n\n"
            "Trocas\nAceitamos por 30 dias.\n\nO reembolso cai em 7 dias."
        )
        pages = chunk_documents([Document(id="faq", text=text)], target_chars=size)
        for lead, right in (("A entrega é ótima", 5), ("Sobre as trocas", 30), ("Reembolso", 7)):
            for days in (3, 5, 30, 7):
                answer = f"{lead}: veja. São {days} dias."
                check = checker.check_answer(answer, pages[::-1])[-1]  # as retrieved
                assert check.supported is (days == right), answer
                assert check.unsupported_numbers == (() if days == right else (str(days),))

    def test_a_figure_further_down_the_page_counts_if_none_is_closer(self, checker):
        filler = "Embalamos cada produto com cuidado, em caixas de papelão reforçado. " * 12
        pages = chunk_documents(
            [
                Document(id="boleto", text="O boleto vence em 3 dias úteis."),
                Document(
                    id="entrega",
                    text=f"Para capitais, são 5 dias úteis. {filler}Usamos os Correios.",
                ),
            ]
        )
        assert len(pages) > 2
        assert self.passes(checker, "Usamos os Correios. São 5 dias úteis.", pages)
        assert not self.passes(checker, "Usamos os Correios. São 3 dias úteis.", pages)

    def test_the_source_of_the_figure_is_cited(self, checker):
        text = "A entrega é feita pelos Correios. " * 12 + "Para capitais, são 5 dias úteis."
        pages = chunk_documents([Document(id="entrega", text=text)], target_chars=200)
        checks = checker.check_answer("Usamos os Correios na entrega. São 5 dias úteis.", pages)
        assert checks[-1].supporting_chunk_ids == (pages[-1].id,)
        text = "A entrega leva 5 dias. A entrega leva 12 dias na região Norte."
        pages = chunk_documents(
            [Document(id="entrega", text=text)], target_chars=20, overlap_sentences=0
        )
        checks = checker.check_answer("E a entrega? 12 dias.", pages)
        assert len(pages) == 2 and checks[-1].supporting_chunk_ids == (pages[-1].id,)

    def test_the_sentence_that_fits_best_decides(self, checker):
        text = "O frete normal custa R$ 20. O frete expresso custa R$ 45."
        pages = chunk_documents([Document(id="frete", text=text)])
        assert self.passes(checker, "Quer frete expresso? Custa R$ 45.", pages)
        assert not self.passes(checker, "Quer frete expresso? Custa R$ 20.", pages)

    def test_the_unit_may_be_in_the_same_passage_but_not_further(self, checker):
        text = "O plano Pro custa R$ 99. A cobrança é mensal.\n\nO plano Max tem desconto anual."
        pages = chunk_documents(
            [Document(id="planos", text=text)], target_chars=50, overlap_sentences=0
        )
        assert len(pages) == 2
        assert self.passes(checker, "Quer o plano Pro? Custa R$ 99 por mês.", pages)
        assert not self.passes(checker, "Quer o plano Pro? Custa R$ 99 por ano.", pages)

    def test_the_statement_before_may_have_a_figure_of_its_own(self, checker, shop):
        """It is the subject if its source gives both figures together."""
        pages = [
            *shop,
            *chunk_documents(
                [
                    Document(id="consulta", text="A consulta dura 50 minutos e custa R$ 200."),
                    Document(id="convenio", text="A coparticipação do convênio é de R$ 30."),
                ]
            ),
        ]
        answer = "Atendemos por convênio. A consulta dura 50 minutos. Custa R$ {}."
        assert checker.check_answer(answer.format(200), pages)[-1].supported
        assert not checker.check_answer(answer.format(30), pages)[-1].supported
        answer = "A entrega é rápida. O Pix tem 5% de desconto. São {} dias úteis."
        assert self.passes(checker, answer.format(5), pages)
        assert not self.passes(checker, answer.format(3), pages)

    def test_a_long_subject_is_cut(self, checker, shop):
        opening = "É ótimo e muito bom " * 2000 + "o prazo de entrega"
        checks = checker.check_answer(f"{opening}. São 3 dias úteis.", shop)
        assert not checks[-1].supported and len(checks[-1].reason) < 500

    @staticmethod
    def documents(*texts):
        return chunk_documents([Document(id=str(n), text=t) for n, t in enumerate(texts)])

    @pytest.mark.parametrize(
        "question",
        [
            "Paguei no boleto, qual o prazo de entrega?",
            "Comprei no Pix ontem, paguei o boleto, moro em Recife, qual o prazo de entrega?",
            "O boleto já foi pago. Qto tempo de entrega?",
            "Paguei no boleto e quero saber o prazo de entrega",
            "Paguei no boleto. O prazo de entrega é longo?",
            "Paguei no boleto. Quero saber o prazo de entrega",
        ],
    )
    def test_a_remark_is_not_what_the_customer_asks(self, checker, shop, question):
        for reply in ("São {} dias úteis.", "O prazo é de {} dias úteis."):
            assert self.passes(checker, reply.format(5), shop, question)
            assert not self.passes(checker, reply.format(3), shop, question)

    def test_a_request_without_a_question_counts_as_one(self, checker, shop):
        for question in (
            "Oi, tudo bem? Prazo de entrega, por favor.",
            "prazo de entrega",
            "Prazo de entrega, por favor, obrigado, valeu?",
        ):
            assert self.passes(checker, "São 5 dias úteis.", shop, question)
            assert not self.passes(checker, "São 3 dias úteis.", shop, question)

    def test_the_last_thing_asked_counts_most(self, checker, shop):
        question = "Comprei um sofá, moro em Recife, uso cadeira de rodas, prazo de entrega?"
        assert self.passes(checker, "São 5 dias úteis.", shop, question)
        assert not self.passes(checker, "São 3 dias úteis.", shop, question)

    @pytest.mark.parametrize("days", [3, 5])
    def test_the_figure_may_answer_either_question(self, checker, shop, days):
        question = "Qual o prazo de entrega e o do boleto?"
        assert self.passes(checker, f"São {days} dias úteis.", shop, question)
        assert not self.passes(checker, "São 2 dias úteis.", shop, question)

    def test_a_remark_does_not_answer_for_a_question_without_a_subject(self, checker):
        pages = self.documents(
            "Your order arrives within 5 business days.",
            "We accept bank transfer. A bank transfer clears in 3 business days.",
        )
        question = "I paid by bank transfer, how many days until my order arrives?"
        reply = "Your order arrives within {} business days."
        assert self.passes(checker, reply.format(5), pages, question)
        assert not self.passes(checker, reply.format(3), pages, question)

    @pytest.mark.parametrize("plan, price, other", [("Pro", 29, 9), ("Business", 99, 9)])
    def test_a_price_list_is_read_line_by_line(self, checker, plan, price, other):
        """The heading, or a plan named again on another page, must not decide."""
        pages = self.documents(
            "Plans and pricing\nBasic: $9 per month\nPro: $29 per month\nBusiness: $99 per month",
            "Support\nPro customers get priority support by chat, within 24 hours.",
        )
        question = f"How much is the {plan} plan?"
        assert self.passes(checker, f"It costs ${price} per month.", pages, question)
        assert not self.passes(checker, f"It costs ${other} per month.", pages, question)

    def test_the_page_that_gives_the_figure_wins_a_tie(self, checker):
        pages = self.documents(
            "Hóspedes do Luxo têm café da manhã. O estacionamento custa R$ 35.",
            "Quartos\nO Standard custa R$ 220 por noite. O Luxo custa R$ 380 por noite.",
        )
        question = "Quanto custa o quarto Luxo?"
        assert self.passes(checker, "Custa R$ 380.", pages, question)
        assert not self.passes(checker, "Custa R$ 35.", pages, question)

    def test_the_next_sentence_may_have_the_unit_that_the_first_has_not(self, checker):
        pages = self.documents(
            "O cancelamento é grátis até 7 dias após a compra. O dinheiro volta em 10 dias úteis.",
            "O boleto vence em 3 dias úteis.",
        )
        question = "Quando recebo o dinheiro do cancelamento?"
        for detail in ("", " até 7 dias após a compra"):
            reply = f"O cancelamento é grátis{detail}." + " Você recebe em até {} dias úteis."
            assert self.passes(checker, reply.format(10), pages, question)
            assert not self.passes(checker, reply.format(3), pages, question)
            assert not self.passes(checker, reply.format(7), pages, question)

    def test_a_price_and_a_time_may_come_from_two_sentences(self, checker):
        pages = self.documents(
            "A avaliação física é completa e custa R$ 70. Ela dura 50 minutos.",
            "O personal custa R$ 90. A sessão dura 60 minutos.",
        )
        reply = "A avaliação física é completa. Custa R$ {} e dura {} minutos."
        assert self.passes(checker, reply.format(70, 50), pages)
        assert not self.passes(checker, reply.format(90, 50), pages)
        assert not self.passes(checker, reply.format(70, 60), pages)

    def test_a_price_per_month_is_one_figure(self, checker):
        pages = self.documents("O plano Pro custa R$ 99. O contrato é de 12 meses.")
        assert not self.passes(checker, "O plano Pro é ótimo. Custa R$ 12 por mês.", pages)

    def test_the_period_may_be_in_the_heading(self, checker):
        pages = self.documents("Mensalidades\nPro: R$ 99", "O curso Pro sai por R$ 50.")
        check = checker.check_answer("R$ 99 por mês.", pages, question="Mensalidade do Pro?")[0]
        assert check.supported and check.context == "Mensalidade do Pro"

    def test_another_figure_beside_leaves_it_to_the_question(self, checker):
        pages = self.documents(
            "O cancelamento é grátis até 7 dias após a compra.",
            "O reembolso cai na conta em 10 dias úteis.",
            "O boleto vence em 3 dias úteis.",
        )
        reply = "O cancelamento é grátis até 7 dias após a compra. Você recebe em {} dias úteis."
        assert self.passes(checker, reply.format(10), pages, "E o reembolso?")
        assert not self.passes(checker, reply.format(3), pages, "E o reembolso?")

    def test_a_figure_no_page_is_about_goes_to_check_claim(self, shop):
        class Known(GroundingChecker):
            def check_claim(self, claim, evidence, idf=None, **kwargs):
                return ClaimCheck(claim, supported=True, support_score=1.0)

        assert self.passes(Known(), "São 99 dias úteis.", shop, "Abrem no feriado?")

    def test_a_one_word_figure_has_to_be_on_some_page(self, checker):
        pages = self.documents("Our plan has a price of $15 per month.")
        assert checker.check_answer("$15.", pages, question="What's the price?") == ()
        check = checker.check_answer("$99.", pages, question="What's the price?")[0]
        assert check.unsupported_numbers == ("99",) and not check.supported

    def test_a_figure_away_from_its_subject_has_no_context(self, checker):
        pages = self.documents(
            "The Pro plan includes support. The Basic plan costs $15 per month.",
            "The Team plan costs $29 per month.",
        )
        near, far = (
            checker.check_answer("It costs ${} per month.".format(n), pages, question=q)[0]
            for n, q in ((29, "How much is the Team plan?"), (15, "And the support?"))
        )
        assert near.supported and near.context == "How much is the Team plan"
        assert far.supported and far.context == ""

    def test_long_pages_take_linear_time(self, checker):
        pages = self.documents("A entrega é boa. " * 20_000)
        start = time.perf_counter()
        checker.check_answer("A entrega é ótima. " + "São 5 dias úteis. " * 3, pages)
        assert time.perf_counter() - start < 20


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
        checks = Custom().check_answer("O prazo de entrega é ótimo. São 5 dias úteis.", shop)
        assert all(c.supported for c in checks)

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
