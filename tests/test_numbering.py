"""List numbers are dropped before the numeric guard, and real figures never are."""

import pytest

from ancora import Ancora, ScriptedProvider
from ancora.chunking import chunk_documents
from ancora.grounding import GroundingChecker
from ancora.numbering import bullet_lists
from ancora.types import Document

DOCS = {
    "entrega": "A entrega padrão leva 5 dias úteis para capitais.",
    "trocas": "As trocas podem ser pedidas em até 30 dias após o recebimento.",
    "pagamento": "Aceitamos Pix e cartão de crédito em até 6x sem juros.",
}
TRUE = list(DOCS.values())
STYLES = [
    "{n}. {x}",
    "{n}.{x}",
    "{n}. **{x}**",
    "{n}. ✅ {x}",
    "{n}) {x}",
    "{n}){x}",
    "({n}) {x}",
    "   {n}) {x}",
    "- {n}) {x}",
    "> {n}. {x}",
    "**{n}.** {x}",
    "**{n}. {x}**",
    "**{n})** {x}",
    "**{n}** - {x}",
    "*{n}.* {x}",
    "### {n}. {x}",
    "📦 {n}. {x}",
    "👉 *{n}.* {x}",
    "→ {n}. {x}",
    "{n}\ufe0f\u20e3 {x}",
    "{n}\u20e3{x}",
    "{n} - {x}",
    "{n}- {x}",
    "{n} – {x}",
    "{n} ‑ {x}",
    "{n}\u00a0– {x}",
    "{n}: {x}",
    "Passo {n}: {x}",
    "**Passo {n}:** {x}",
    "**Passo {n}** {x}",
    "**Etapa {n}** – {x}",
    "{n}º passo: {x}",
    "📱 *Passo {n}:* {x}",
    "Passo\u202f{n}: {x}",
    "**Paso {n}:** {x}",
    "**Passaggio {n}:** {x}",
    "Step {n}. {x}",
]


def numbered(style, items, sep="\n"):
    return sep.join(style.format(n=n, x=x) for n, x in enumerate(items, 1))


@pytest.fixture
def evidence():
    return chunk_documents([Document(id=k, text=v) for k, v in DOCS.items()])


class TestReplies:
    @pytest.mark.parametrize("style", STYLES)
    def test_a_numbered_reply_is_judged_by_its_facts(self, evidence, style):
        checker = GroundingChecker()
        assert all(c.supported for c in checker.check_answer(numbered(style, TRUE), evidence))
        assert len(checker.check_answer(numbered(style, TRUE), evidence)) == 3

        wrong = [TRUE[0].replace("5 dias", "3 dias"), *TRUE[1:]]
        checks = checker.check_answer(numbered(style, wrong), evidence)
        assert [c.unsupported_numbers for c in checks] == [("3",), (), ()]

    def test_the_wrong_figure_may_be_the_number_of_the_item(self, evidence):
        checks = GroundingChecker().check_answer(
            numbered("{n}) {x}", [TRUE[2], TRUE[1], TRUE[0].replace("5 dias", "3 dias")]), evidence
        )
        assert [c.unsupported_numbers for c in checks] == [(), (), ("3",)]

    @pytest.mark.parametrize("style", STYLES)
    def test_an_abbreviation_does_not_join_two_items(self, evidence, style):
        items = ["Aceitamos Pix, cartão de crédito em até 6x etc.", "A entrega padrão leva 6 dias"]
        checks = GroundingChecker().check_answer(numbered(style, items), evidence)
        assert [c.unsupported_numbers for c in checks] == [(), ("6",)]

    @pytest.mark.parametrize(
        "answer",
        [
            "Os prazos são: 1. Trocas: até 30 dias, 2. Entrega padrão: 30 dias úteis.",
            "1) Trocas em até 30 dias 2) Entrega padrão em 30 dias úteis para capitais",
            "São: 1) trocas em até 30 dias e 2) entrega padrão em 30 dias úteis.",
            "Trocas em até 30 dias: (1) abra o app, (2) entrega padrão em 30 dias úteis.",
        ],
    )
    def test_an_item_inside_a_line_does_not_vouch_for_the_next(self, evidence, answer):
        checks = GroundingChecker().check_answer(answer, evidence)
        assert checks[-1].unsupported_numbers == ("30",)

    @pytest.mark.parametrize("answer", ["1. {}", "2. {}", "1. {}\n1. {}", "2. {}\n3. {}"])
    def test_a_number_outside_a_series_may_still_open_a_line(self, evidence, answer):
        checks = GroundingChecker().check_answer(answer.format(*TRUE), evidence)
        assert checks and all(c.supported for c in checks)

    def test_a_figure_on_a_line_of_its_own_is_checked(self, evidence):
        answer = "Entrega padrão em dias úteis:\n{}\nAceitamos Pix e cartão de crédito."
        checker = GroundingChecker()
        assert all(c.supported for c in checker.check_answer(answer.format(5), evidence)[1:])
        assert "3" in str(checker.check_answer(answer.format(3), evidence))

    @pytest.mark.parametrize("style", [s for s in STYLES if s not in ("{n}. {x}", "**{n}. {x}**")])
    def test_an_option_that_the_source_numbers_otherwise(self, style):
        source = "Para cancelar por telefone, digite 1 para Vendas, 2 para Suporte e 7 para Cancelamento."
        evidence = chunk_documents([Document(id="menu", text=source)])
        answer = "Para cancelar por telefone:\n" + numbered(style, ["Vendas", "Suporte", "Cancelamento"])
        failed = [c for c in GroundingChecker().check_answer(answer, evidence) if not c.supported]
        assert [c.unsupported_numbers for c in failed] == [("3",)]

    def test_titles_on_their_own_line_still_tell_what_the_figure_is_about(self, evidence):
        answer = "**1. Entrega padrão**\n{} dias úteis\n\n**2. Trocas**\n30 dias"
        checker = GroundingChecker()
        assert all(c.supported for c in checker.check_answer(answer.format(5), evidence))
        assert not all(c.supported for c in checker.check_answer(answer.format(3), evidence))

    def test_the_customer_gets_the_reply_with_its_numbers(self):
        answer = "1. **Entrega padrão:** 5 dias úteis para capitais.\n2. **Trocas:** até 30 dias."
        kb = Ancora.from_texts(DOCS)
        reply = kb.ask(
            "Qual o prazo da entrega padrão e das trocas?", provider=ScriptedProvider([answer])
        )
        assert (reply.action.value, reply.text) == ("answer", answer)


class TestTakenOut:
    @pytest.mark.parametrize("style", STYLES)
    def test_every_style(self, style):
        # Whatever is left of the markup, each item is on its line.
        out = bullet_lists(numbered(style, ["Pix", "Boleto", "Cartão"]))
        assert not any(ch.isdigit() for ch in out)
        assert [line.strip(" *>#✅📦👉📱→-") for line in out.split("\n")] == ["Pix", "Boleto", "Cartão"]

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("1. Pix\n2. Boleto", "- Pix\n- Boleto"),
            ("• 1. Pix\n* 2. Boleto", "• Pix\n* Boleto"),
            ("▪️ 1. Pix\n👩‍💻 2. Boleto", "▪️ Pix\n👩‍💻 Boleto"),
            ("**1. Pix** ok\n**2. Boleto** ok", "- **Pix** ok\n- **Boleto** ok"),
            ("**1**. Pix\n**2**. Boleto", "- Pix\n- Boleto"),
            ("**1**) Pix\n**2**) Boleto", "- Pix\n- Boleto"),
            ("**1:** Pix\n**2:** Boleto", "- Pix\n- Boleto"),
            ("**Passo 1**\nEntre\n**Passo 2**\nPague", "- \nEntre\n- \nPague"),
            ("Passo 1\nEntre\nPasso 2\nPague", "- \nEntre\n- \nPague"),
            ("Passo 1) Entre\nPasso 2) Pague", "- Entre\n- Pague"),
            ("1ª etapa: entre\n2ª etapa: pague", "- entre\n- pague"),
            ("1. A\n  1. a\n  2. b\n2. B", "- A\n  - a\n  - b\n- B"),
            ("1) A\n2) B\n\nDepois:\n1) C\n2) D", "- A\n- B\n\nDepois:\n- C\n- D"),
            ("1) dia útil\n\nAceitamos:\n1) Pix\n2) TED", "1) dia útil\n\nAceitamos:\n- Pix\n- TED"),
            ("1. 5 dias\r\n2. 7 dias", "- 5 dias\r\n- 7 dias"),
            ("1. **Abra** o app\n2. **Digite** o CEP\n3. Fim", "- **Abra** o app\n- **Digite** o CEP\n- Fim"),
            # inside a line
            ("Temos: 1) Pix; 2) boleto; 3) TED.", "Temos: \n- Pix; \n- boleto; \n- TED."),
            ("Temos 1) Pix 2) boleto", "Temos Pix \n- boleto"),
            ("1) Pix (até 3) 2) boleto", "- Pix (até 3) \n- boleto"),
            ("Temos: (1) Pix, (2) TED, e (3) boleto.", "Temos: \n- Pix, \n- TED, e \n- boleto."),
            ("**Temos:** 1. Pix, 2. TED", "**Temos:** \n- Pix, \n- TED"),
            ("Temos: 1. Pix, 2. TED e 3. boleto.", "Temos: \n- Pix, \n- TED e \n- boleto."),
            ("We accept: 1. Pix and 2. cards.", "We accept: \n- Pix and \n- cards."),
            ("Aceptamos: 1. Pix y 2. tarjeta.", "Aceptamos: \n- Pix y \n- tarjeta."),
            ("Siga: 1. **Abra;** 2. **Pague.**", "Siga: \n- **Abra;** \n- **Pague.**"),
            ("Como pagar? 1. Abra o app; 2. Pague.", "Como pagar? \n- Abra o app; \n- Pague."),
            ("Veja… 1. Pix… 2. Boleto", "Veja… \n- Pix… \n- Boleto"),
            ("Siga os passos. 1. Abra o app! 2. Pague.", "Siga os passos. \n- Abra o app! \n- Pague."),
            ("Passo 1: entre. Passo 2: pague.", "- entre. \n- pague."),
            ("Digite o CEP.\nTemos: 1) Pix; 2) TED.", "Digite o CEP.\nTemos: \n- Pix; \n- TED."),
        ],
    )
    def test_position_and_markup(self, text, expected):
        assert bullet_lists(text) == expected

    def test_long_lists(self):
        keycaps = [f"{n}\ufe0f\u20e3" for n in range(1, 10)] + ["🔟", "1\ufe0f\u20e31\ufe0f\u20e3"]
        assert bullet_lists("\n".join(f"{k} X" for k in keycaps)) == "\n".join(["- X"] * 11)
        for style in ("{}. X", "{}) X", "{} - X", "Passo {}: X"):
            listed = "\n".join(style.format(n) for n in range(1, 41))
            assert bullet_lists(listed) == "\n".join(["- X"] * 40)


class TestKept:
    @pytest.mark.parametrize(
        "text",
        [
            # ranges, prices, deadlines and quantities that open a line
            "1 - 5 dias úteis\n2 - 7 dias úteis",
            "1 -  5 dias úteis\n2 -  7 dias úteis",
            "1 – 2 business days\n2 – 3 business days",
            "1 - dia útil em SP\n2 - **dias úteis** no RJ",
            "1 - última unidade\n2 - últimas unidades",
            "1 - R$ 50\n2 - R$ 90",
            "1 - US$ 50\n2 - US$ 90",
            "1 - USD 50\n2 - USD 90",
            "1 - $50\n2 - $90",
            "1 - € 50\n2 - € 90",
            "1 - £50\n2 - £90",
            "1 - ~5 dias\n2 - ~7 dias",
            "1: **50** reais\n2: **90** reais",
            "1️⃣ dia útil em SP\n2️⃣ dias úteis no RJ",
            "• 1 – king bed\n• 2 – bunk beds",
            "1 dia útil em SP\n2 dias úteis no RJ",
            "1x de R$ 100\n2x de R$ 55",
            "1-Year warranty\n2-Day shipping",
            "1.5 kg\n2.5 kg",
            "1:30\n2:30",
            "1.º andar: recepção\n2.º andar: pediatria",
            "Dia 1: chegada\nDia 2: passeio",
            "Etapa 1 leva 5 dias\nEtapa 2 leva 7 dias",
            "1ª parcela: 30 dias\n2ª parcela: 60 dias",
            # figures inside a line
            "O mínimo é 1. O máximo é 2.",
            "O mínimo é 1. O máximo, 2. Certo?",
            "Mínimo: 1. Máximo: 2.",
            "Cama de casal, 1. Beliche, 2. Berço, 3.",
            "Planos: 1. Básico inclui o pacote 2. Fale conosco",
            "Temos lojas em São Paulo (1) e no Rio (2)",
            "Leva 5 dias (no mínimo 1) ou 7 (no máximo 2) em capitais",
            "Prazo: 1 - 3 dias em SP, 2 - 4 dias no RJ",
            "Prazos: 1 - Norte, 2 - Sul",
            "Digite 1️⃣ para vendas ou 2️⃣ para suporte",
            "Entrega: 1️⃣ dia útil em capitais, 2️⃣ dias úteis no interior",
            "Combo: 1️⃣ Pizza + 2️⃣ Refrigerantes",
            "Use a versão 2.1. Ou a 2.2. Pronto.",
            # no series
            "3) dias úteis",
            "1) dia útil",
            "2. Boleto\n3. Pix",
            "1) Pix\n3) Boleto",
            "1) Pix\n2 - Boleto",
            "",
        ],
    )
    def test_figures(self, text):
        assert bullet_lists(text) == text

    @pytest.mark.parametrize(
        "text, kept",
        [
            ("1 - PAC\n2 - Sedex\n\nPrazo:\n3 - 7 dias úteis", "3 - 7 dias úteis"),
            ("*1 - Sedex*\n1 - 2 dias\n*2 - PAC*\n3 - 7 dias", "3 - 7 dias"),
            ("1️⃣ Pix\n2️⃣ Cartão em até 3️⃣ vezes", "até 3️⃣ vezes"),
            ("1️⃣ Pix\n2️⃣ Boleto\n\nO prazo é de 3️⃣ dias.", "de 3️⃣ dias"),
        ],
    )
    def test_figures_after_a_list(self, text, kept):
        out = bullet_lists(text)
        assert kept in out and out != text

    @pytest.mark.parametrize(
        "intro",
        """Digite: | No telefone, *tecle*: | Use as teclas: | Aperte: | Pressione: | Disque: | Ramal:
        | Ramais da clínica: | Pulse: | Presione: | Oprima: | Marque: | In the phone menu, press:
        | Dial: | Digite o número: | Press the number:
        | Digite no teclado do seu telefone a opção: | Extension: | Extensions:""".split("|"),
    )
    def test_keys_to_type(self, intro):
        kept = "- 1: Vendas\n\n- 2: **Suporte**"
        assert bullet_lists(f"{intro}\n \n1) Vendas\n\n2) **Suporte**") == f"{intro}\n \n{kept}"
        assert "1: Vendas" in bullet_lists(f"{intro} 1) Vendas 2) Suporte")

    def test_keys_to_type_in_a_long_line(self):
        for intro in ("Olá! " * 90 + "Tecle:", "Tecle o número que diz respeito ao assunto do seu contato:"):
            assert "2: Suporte" in bullet_lists(f"{intro}\n1) Vendas\n2) Suporte")
        assert "1" not in bullet_lists("Tecle 9. " + "Olá! " * 90 + "\n1) Vendas\n2) Suporte")

    @pytest.mark.parametrize(
        "intro",
        [
            "Marque sua consulta pelo site:",
            "To install the Chrome extension:",
            "To reset the router, press the reset button for 10 seconds, then:",
            "Digite o CEP e escolha:",
            "Para rastrear, digite o número do pedido:",
        ],
    )
    def test_words_that_do_not_ask_for_a_key(self, intro):
        assert bullet_lists(f"{intro}\n1) Abra\n2) Siga") == f"{intro}\n- Abra\n- Siga"

    def test_keys_to_type_after_another_list(self):
        text = "No app:\n1) Entre\n2) Cancele\n\nOu ligue e tecle:\n1) Vendas\n2) Suporte\n3) Cancelamento"
        assert bullet_lists(text).endswith("- 1: Vendas\n- 2: Suporte\n- 3: Cancelamento")
        assert "- Entre\n- Cancele" in bullet_lists(text)

    def test_a_number_above_its_item_is_checked_with_it(self):
        text = "**Passo 1**\nEntre\n**Passo 2**\nVendas"
        assert bullet_lists(text, ["Entre: 1. Vendas: 9"]).endswith("- 2: Vendas")

    def test_a_range_that_opens_a_line_is_checked(self):
        evidence = chunk_documents([Document(id="e", text="A entrega leva de 3 a 5 dias úteis.")])
        answer = "Prazos de entrega:\n1 - 2 dias úteis\n2 - 3 dias úteis"
        assert not all(c.supported for c in GroundingChecker().check_answer(answer, evidence))


def second_item(item, source, style="{n}) {x}"):
    """What is left of the second item of a list whose first item is the first of a menu."""
    out = bullet_lists(numbered(style, ["Recepção", item]), ["Recepção: 1", source])
    assert out.startswith("- Recepção\n- ") or "**" in style
    return out.split("\n")[1]


class TestSources:
    @pytest.mark.parametrize(
        "source, item",
        [
            ("Tecle 1 para Vendas e 9 para Cancelamento.", "Cancelamento de plano"),
            ("Digite 9 para falar com o nosso setor de vendas.", "Vendas"),
            ("Para falar com vendas, tecle 9 no menu.", "Vendas (das 8h às 9h)"),
            ("A opção 9 é Cancelamento.", "Cancelamento"),
            ("A opção 9 atende cancelamento.", "Cancelamento"),
            ("Escolha a opção 9 (Cancelamento).", "Cancelamento"),
            ("Menu: 1 Vendas, 3 Suporte, 9 Cancelamento", "Cancelamento"),
            ("No menu, **9** para falar com Cancelamento de plano", "Cancelamento"),
            ("1. Vendas\n2. Suporte\n9. Cancelamento", "Cancelamento"),
            ("1. Vendas\n3. Suporte", "Vendas"),
            ("1 - Vendas\n9 - Cancelamento", "Cancelamento"),
            ("1\ufe0f\u20e3 Vendas\n0\ufe0f\u20e3 Falar com atendente", "Falar com atendente"),
            ("| Opção | Setor |\n|---|---|\n| 9 | Cancelamento |", "Cancelamento"),
            ("| Cancelamento | 9 | seg a sex |", "Cancelamento"),
            ("opção;setor\n9;Cancelamento", "Cancelamento"),
            ("[9] Cancelamento", "Cancelamento"),
            ("9 → Cancelamento", "Cancelamento"),
            ("Ramais: financeiro 9, recepção 1", "Setor financeiro"),
            ("- Exames de sangue: 9\n- Vacinas: 8", "Exames de sangue"),
            ("A pediatria fica no 9.º andar.", "Pediatria"),
            ("9º andar: Pediatria", "Pediatria"),
            ("9ª sala: Pediatria", "Pediatria"),
            ("Vendas: ramal 12", "Vendas"),
            ("Pediatrics is on the 9th floor.", "Pediatrics"),
            ("Press 9 to speak to Billing.", "**Billing**"),
            ("Oprima 9 para Facturación.", "Facturación"),
            ("1 hóspede R$ 200, 9 hóspedes R$ 420", "R$ 420"),
            ("1 guest $20, 9 guests $42", "$42"),
            ("$42 por 9 noite", "$42"),
        ],
    )
    def test_a_menu_has_another_number_for_it(self, source, item):
        assert second_item(item, source) == f"- 2: {item}"

    @pytest.mark.parametrize(
        "source",
        [
            "Para Pix, tecle 2.",
            "Tecle 9 para vendas, 2 para Pix.",  # the closest number
            "Pix, tecle 2, vendas, tecle 9.",
            "O Pix tem 5% de desconto.",
            "O Pix custa R$ 3.",
            "Pix: € 9",
            "Pix em 3 dias",
            "Pix em 3 a 5 vez",
            "Pix cai em 1 dia",
            "Pix das 8 às 9.",
            "Pix das 9 em diante",
            "Pix from 9 to 5.",
            "Pix opens at 9.",
            "Pix até o dia 9.",
            "Pix: 150",
            "Pix com 8 GB",
            "Pix em caixas de 5kg",
            "Pix 24/7",
            "Pix (11) 98888-7777",
            "Pix: 11 98888-7777",
            "Pix: 11 9 8888-7777",
            "O Pix pede 4 etapas.",  # quantities
            "São 9 lojas com boleto, cartão e Pix.",
            "Artigo 9: Pix",
            "Passo 9: Pix",
            "Section 9: Pix",
            "Módulo 9: Pix",
            "Release 9: Pix",
            "4. Boleto\nO boleto vence.\n\n5. Pix\nO Pix cai na hora.",  # parts of a text
            "**4**. Boleto\n**5**) Pix",
            "1. Loja\n2. Site\n\n1. Boleto\n2. Cartão\n3. Pix",
            "Tecle 9 para vendas. Pix na loja.",
            "Tecle 9 para vendas! Pix na loja.",
            "Tecle 9 para vendas\nPix na loja",
            "Tecle 9 para falar com a loja sobre o seu pedido, entrega ou Pix",  # too far
            "Pix na loja, no site, no app ou no 9",
            "",
        ],
    )
    def test_other_numbers_say_nothing_about_the_list(self, source):
        assert second_item("Pix", source) == "- Pix"

    def test_a_menu_numbers_everything_in_the_list(self):
        source = "Crianças até 9 pagam meia. Adultos pagam inteira."
        assert bullet_lists("1) Adultos\n2) Crianças", [source]) == "- Adultos\n- Crianças"

    def test_a_figure_that_the_item_gives_is_not_its_number(self):
        text = "1) Sessões: 4\n2) Retornos: 6"
        assert bullet_lists(text, ["Sessões: 4. Retornos: 6."]) == "- Sessões: 4\n- Retornos: 6"

    def test_only_the_title_tells_what_the_item_is_about(self):
        assert second_item("Pix no site ou por vendas", "vendas: 9") == "- Pix no site ou por vendas"
        text = "1) Recepção\n2) Vendas\n\nTemos 9 lojas."
        assert "- 2: Vendas" in bullet_lists(text, ["Recepção: 1", "Vendas: 9"])

    def test_a_number_that_the_sentence_splitter_cuts_off_is_still_not_checked(self):
        # Right replies to "Cardiologia: sala 4" would be blocked, and never were.
        menu = "Recepção: 1. Vendas: 9."
        for text in (
            "1. Recepção\n2. Vendas",
            "**1. Recepção**\n**2. Vendas**",
            "  1. Recepção\n  2. Vendas",
            "No app. 1. Recepção. 2. Vendas.",
        ):
            assert not any(ch.isdigit() for ch in bullet_lists(text, [menu]))
        for text in (
            "1. **Recepção**\n2. **Vendas**",
            "> 1. Recepção\n> 2. Vendas",
            "📦 1. Recepção\n📦 2. Vendas",
            "1. recepção\n2. vendas",
            "No app: 1. Recepção, 2. Vendas",
            "No app: 1. Recepção; 2. vendas.",
            "Tecle:\n1. Recepção\n2. Vendas",
        ):
            assert "2: " in bullet_lists(text, [menu])
        assert "1: Vendas" in bullet_lists("No app: 1. Vendas. 2. Recepção.", ["Recepção 2, vendas 9"])


@pytest.mark.parametrize(
    "unit",
    """1)\xa0| *| >|1|( 1) |1) a\n|passo 1 |1 - |**1** |1️⃣|📦|\n|tecle 9 para vendas, |vendas 9 """.split("|"),
)
def test_time_grows_with_the_length(unit):
    long = unit * (40_000 // len(unit)) + "x"
    bullet_lists(long)  # a slow pattern would hang here
    bullet_lists("1) Vendas\n2) Suporte", [long])
