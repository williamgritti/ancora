import functools
import json

import pytest

from ancora import Ancora, EchoProvider, Policy, ScriptedProvider
from ancora.grounding import GroundingChecker
from ancora.types import Action, Verdict

KB = {
    "faq": (
        "O prazo de entrega padrao e de 5 dias uteis para todo o Brasil. "
        "O frete custa R$ 24,90 e e gratis acima de R$ 199,00. "
        "Trocas podem ser solicitadas em ate 7 dias corridos."
    )
}


@pytest.fixture
def kb():
    return Ancora.from_texts(KB)


class TestHappyPath:
    def test_echo_provider_is_grounded_by_construction(self, kb):
        answer = kb.ask("quanto custa o frete?", provider=EchoProvider())
        assert answer.action is Action.ANSWER
        assert answer.verdict is Verdict.GROUNDED
        assert answer.citations

    def test_correct_answer_passes(self, kb):
        provider = ScriptedProvider(["O prazo de entrega e de 5 dias uteis."])
        answer = kb.ask("qual o prazo?", provider=provider)
        assert answer.is_answerable
        assert answer.confidence > 0

    def test_sources_are_reported(self, kb):
        answer = kb.ask("qual o prazo?", provider=EchoProvider())
        assert answer.sources() == ["faq"]


class TestRejection:
    def test_a_figure_alone_must_answer_the_question(self):
        shop = Ancora.from_texts(
            {
                "entrega": "A entrega do pedido leva 5 dias úteis.",
                "pagamento": "O boleto do pedido vence em 3 dias úteis.",
            }
        )
        question = "Em quantos dias úteis é a entrega do pedido?"
        for days, delivered in ((5, True), (3, False)):
            provider = ScriptedProvider([f"São {days} dias úteis."])
            assert shop.ask(question, provider=provider).is_answerable is delivered

    @pytest.mark.parametrize("reply", ["{}.", "Sim, {}.", "Tem sim! São {}."])
    def test_a_short_answer_with_the_right_figure_is_on_topic(self, reply):
        shop = Ancora.from_texts(
            {"pix": "O Pix tem 5% de desconto.", "cupom": "O cupom dá 10% de desconto."}
        )
        for figure, delivered in (("5%", True), ("10%", False)):
            answer = shop.ask("Tem Pix?", provider=ScriptedProvider([reply.format(figure)]))
            assert answer.is_answerable is delivered
            assert answer.to_dict()["claim_checks"][0]["context"] == "Tem Pix"

    def test_a_figure_from_elsewhere_on_the_page_is_not_on_topic(self):
        kb = Ancora.from_texts(
            {"plans": "The Pro plan includes support.\nShipping costs $15.", "faq": "We ship."}
        )
        for reply in ("It costs $15.", "$15."):
            answer = kb.ask("How much is the Pro plan?", provider=ScriptedProvider([reply]))
            assert not answer.is_answerable

    @pytest.mark.parametrize("layout", ["one fact", "one page", "pages", "questions"])
    @pytest.mark.parametrize(
        "question",
        [
            "How long does delivery take?",
            "how long does delivery take",
            "How long does delivery last?",
            "How long can delivery take?",
            "How long is delivery going to take?",
            "Hi, how long does delivery usually take?",
        ],
    )
    def test_a_short_question_in_english_gets_its_answer(self, question, layout):
        facts = {
            "delivery": "Standard delivery takes 5 business days.",
            "refund": "Refunds take 10 business days after delivery of the item.",
            "repair": "A repair takes 3 weeks. Delivery of the item is included.",
        }
        asked = "How long does {} take? {}"
        shop = Ancora.from_texts(
            {
                "one fact": {"delivery": facts["delivery"]},
                "one page": {"info": "\n".join(facts.values())},
                "pages": facts,
                "questions": {key: asked.format(key, fact) for key, fact in facts.items()},
            }[layout]
        )
        answer = shop.ask(question, provider=ScriptedProvider([facts["delivery"]]))
        assert answer.verdict is Verdict.GROUNDED

    @pytest.mark.parametrize(
        ("question", "reply"),
        [
            ("How long does delivery take?", "Refunds take 10 business days."),
            ("How long will delivery take?", "Repairs take 3 weeks."),
            ("How long does a repair take?", "Repairs cost 80 dollars."),
            ("How much does delivery cost?", "Repairs cost 80 dollars."),
            ("How much does a repair cost?", "Repairs take 3 weeks."),
            ("How much will the repairs cost?", "A gift box costs 4 dollars."),
            ("How long does the exchange of a gift box take?", "Refunds take 10 business days."),
        ],
    )
    def test_the_answer_to_another_short_question_is_off_topic(self, question, reply):
        shop = Ancora.from_texts(
            {
                "delivery": "Delivery takes 5 business days.",
                "refunds": "Refunds take 10 business days.",
                "repairs": "Repairs take 3 weeks. Repairs cost 80 dollars.",
                "gifts": "A gift box costs 4 dollars. The exchange of a gift box is free.",
            }
        )
        answer = shop.ask(question, provider=ScriptedProvider([reply]))
        assert answer.verdict is Verdict.OFF_TOPIC

    def test_a_checker_that_does_not_take_the_question_still_works(self):
        class Older(GroundingChecker):
            def check_answer(self, answer, evidence):
                return super().check_answer(answer, evidence)

        wrapped = GroundingChecker()
        wrapped.check_answer = functools.wraps(wrapped.check_answer)(
            lambda answer, evidence: GroundingChecker().check_answer(answer, evidence)
        )
        for checker in (Older(), wrapped):
            kb = Ancora.from_texts(KB, checker=checker)
            provider = ScriptedProvider(["O prazo de entrega e de 5 dias uteis."])
            assert kb.ask("qual o prazo?", provider=provider).is_answerable

    def test_a_checker_that_passes_everything_on_gets_the_question(self):
        class Logged(GroundingChecker):
            def check_answer(self, *args, **kwargs):
                return super().check_answer(*args, **kwargs)

        kb = Ancora.from_texts(
            {"entrega": "A entrega leva 5 dias.", "pagamento": "O boleto vence em 3 dias."},
            checker=Logged(),
        )
        answer = kb.ask("E a entrega?", provider=ScriptedProvider(["São 3 dias."]))
        assert not answer.is_answerable and "E a entrega" in answer.claim_checks[0].reason

    def test_wrong_number_escalates(self, kb):
        provider = ScriptedProvider(["O prazo de entrega e de 3 dias uteis."])
        answer = kb.ask("qual o prazo?", provider=provider)
        assert answer.action is Action.ESCALATE
        assert answer.verdict is Verdict.UNSAFE_NUMERIC

    def test_draft_preserved_for_the_human(self, kb):
        draft = "O prazo de entrega e de 3 dias uteis."
        answer = kb.ask("qual o prazo?", provider=ScriptedProvider([draft]))
        assert answer.draft == draft
        assert answer.text != draft

    def test_fabricated_policy_escalates(self, kb):
        provider = ScriptedProvider(["Oferecemos garantia vitalicia em todos os produtos."])
        answer = kb.ask("qual o prazo?", provider=provider)
        assert not answer.is_answerable

    def test_model_declining_is_honoured(self, kb):
        answer = kb.ask("qual o prazo?", provider=ScriptedProvider(["INSUFICIENTE"]))
        assert answer.verdict is Verdict.NO_EVIDENCE
        assert answer.action is Action.ESCALATE

    def test_unretrievable_question_escalates(self, kb):
        answer = kb.ask("qual a capital da Mongolia?", provider=EchoProvider())
        assert not answer.is_answerable
        assert answer.verdict is Verdict.NO_EVIDENCE

    def test_refuse_mode_instead_of_escalate(self):
        kb = Ancora.from_texts(KB, policy=Policy(escalate_to_human=False))
        answer = kb.ask("qual o prazo?", provider=ScriptedProvider(["O prazo e de 3 dias."]))
        assert answer.action is Action.REFUSE
        assert answer.text == kb.policy.refusal_text

    def test_rejected_claims_listed_in_diagnostics(self, kb):
        answer = kb.ask("qual o prazo?", provider=ScriptedProvider(["O prazo e de 3 dias uteis."]))
        assert answer.diagnostics.get("rejected_claims")


class TestConstructors:
    def test_from_directory(self, tmp_path):
        (tmp_path / "faq.md").write_text(KB["faq"], encoding="utf-8")
        (tmp_path / "ignore.png").write_bytes(b"\x89PNG")
        kb = Ancora.from_directory(tmp_path)
        assert kb.ask("qual o prazo?", provider=EchoProvider()).is_answerable

    def test_from_directory_rejects_empty(self, tmp_path):
        with pytest.raises(ValueError):
            Ancora.from_directory(tmp_path)

    def test_from_directory_rejects_file(self, tmp_path):
        f = tmp_path / "x.md"
        f.write_text("hi", encoding="utf-8")
        with pytest.raises(NotADirectoryError):
            Ancora.from_directory(f)

    def test_custom_chunks_accepted(self):
        from ancora.chunking import chunk_documents
        from ancora.types import Document

        chunks = chunk_documents([Document(id="d", text=KB["faq"])])
        assert Ancora(chunks).ask("frete?", provider=EchoProvider()).is_answerable


class TestAudit:
    def test_to_dict_is_json_serialisable(self, kb):
        answer = kb.ask("qual o prazo?", provider=EchoProvider())
        assert json.loads(json.dumps(answer.to_dict(), ensure_ascii=False))

    def test_audit_log_is_one_line(self, kb):
        answer = kb.ask("qual o prazo?", provider=EchoProvider())
        assert "\n" not in kb.audit_log(answer)

    def test_diagnostics_present(self, kb):
        d = kb.ask("qual o prazo?", provider=EchoProvider()).diagnostics
        assert "elapsed_ms" in d and "index_size" in d


class TestValidation:
    def test_empty_question_rejected(self, kb):
        with pytest.raises(ValueError):
            kb.ask("", provider=EchoProvider())

    def test_invalid_top_k(self):
        with pytest.raises(ValueError):
            Ancora.from_texts(KB, top_k=0)

    def test_invalid_policy(self):
        with pytest.raises(ValueError):
            Policy(max_unsupported_claims=-1)


class TestEchoProviderHeadings:
    def test_leading_markdown_heading_is_dropped(self):
        """A heading is a topic label, not an answer."""
        from ancora import EchoProvider

        kb = Ancora.from_texts({"faq": "# Entregas e Frete\n\nO frete custa R$ 24,90."})
        answer = kb.ask("quanto custa o frete?", provider=EchoProvider())
        assert not answer.text.lstrip().startswith("#")
        assert "24,90" in answer.text

    def test_heading_only_chunk_falls_back_to_the_heading(self):
        from ancora import EchoProvider

        assert EchoProvider()._strip_leading_headings("# Só um título") == "# Só um título"
