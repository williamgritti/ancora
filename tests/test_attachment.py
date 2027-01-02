"""A figure is checked against the thing that the source gives it for."""

import random

import pytest

from ancora import Ancora, ScriptedProvider
from ancora.attachment import misplaced_figures, read_entries
from ancora.chunking import chunk_documents
from ancora.grounding import GroundingChecker
from ancora.types import Chunk, Document

DELIVERY = (
    "Standard delivery takes 5 business days and costs $4.\n\n"
    "Orders to the North region take 12 business days.\n\n"
    "Refunds are paid within 30 days of the request."
)
ENTREGA = (
    "# Entrega\n\nO prazo padrão é de 5 dias úteis.\n\n"
    "Para a região Norte, o prazo é de 12 dias úteis.\n\n"
    "O frete expresso custa R$ 29,90 e o econômico, R$ 12,90.\n"
)
PRICES = (
    "| Plan | Monthly price | Users |\n|---|---|---|\n"
    "| Starter | $12 | 3 |\n| Team | $39 | 10 |\n| Business | $89 | 30 |\n"
)
FAQ = (
    "## ¿Cuánto cuesta una limpieza dental?\n\nCuesta 55 € y dura 30 minutos.\n\n"
    "## ¿Cuánto cuesta un empaste?\n\nCuesta 65 € y dura 45 minutos.\n"
)
CLINICA = (
    "**Cardiologista**\nConsulta: R$ 320, com duração de 45 minutos.\n\n"
    "**Nutricionista**\nConsulta: R$ 160, com duração de 50 minutos.\n"
)
NOLEGGIO = (
    "- Citycar (Fiat Panda): 39 € al giorno, 230 € a settimana\n"
    "- SUV (Jeep Renegade): 75 € al giorno, 440 € a settimana\n"
    "- Furgone 9 posti: 98 € al giorno, 590 € a settimana\n"
)
HOURS = (
    "The pool is open from 7:00 to 21:00. The gym is open from 6 am to 11 pm.\n\n"
    "Dogs pay £48 a year and cats £44."
)
BAGS = (
    "Bicycles travel in a hard case. The fee is €65 per flight.\n\n"
    "Skis and golf bags travel in a padded bag. The fee is €40 per flight."
)

POSTAGE = (
    "# Extra weight\n\nEach extra kilo costs £2.20 in Zone 1, £3.10 in Zone 2 and £6.50 in Zone 3."
    "\n\nDelivery takes 3 to 4 working days in Zone 1 and 8 to 14 working days in Zone 3."
)
HOSTING = (
    "# Plans\n\n- **Starter** - €4.90/month\n- **Business** - €11.90/month\n\n"
    "These prices are for annual billing. With monthly billing, Starter costs €6.90 and "
    "Business costs €14.90."
)
GROOMING = (
    "# Banho\n\n- Até 10 kg: R$ 60,00\n- Acima de 10 kg: R$ 90,00\n\n"
    "# Tosa\n\n- Até 10 kg: R$ 80,00\n- Acima de 10 kg: R$ 110,00\n"
)
FARES = "Classic: changes cost $35, refunds $90.\n\nFlex: changes cost $0, refunds $20."
SIZES = (
    "| Size | Width (cm) | Length (cm) |\n|---|---|---|\n| S | 50 | 69 |\n| M | 53 | 72 |\n"
    "| L | 56 | 75 |\n"
)
ALIGNED = (
    "OPENING HOURS\n\n"
    "Branch         Weekdays         Saturday\n"
    "Leeds          8:00 - 18:00     8:00 - 13:00\n"
    "York           7:30 - 19:00     9:00 - 12:00\n"
)
DOTTED = "Haircut ............ $30\nBeard .............. $15\nHot towel shave .... $25\n"
FIELDS = "servico;preco;prazo\nbainha;R$ 20,00;2 dias\nziper;R$ 35,00;5 dias\n"
NESTED = (
    "- Meeting room\n    - Half day: $120\n    - Full day: $200\n"
    "- Auditorium\n    - Half day: $450\n    - Full day: $800\n"
)
BELOW = "Coleta em casa\n\nAté 10 km\nR$ 45,00\nDe 10 a 25 km\nR$ 70,00\n"
CANCEL = (
    "Meeting rooms can be cancelled up to 24 hours before the event.\n\n"
    "The ballroom can be cancelled up to 14 days before the event.\n"
)
COPIES = "- Cópia A4: R$ 0,50\n- Cópia A3: R$ 1,20\n- Plotagem A1: R$ 18,00\n"
PACKS = "A pack of 5 classes is valid for 3 months. A pack of 10 classes is valid for 6 months."
SEASONS = (
    "| Cabin | Low season (€) | High season (€) |\n|---|---|---|\n"
    "| Pine | 70 | 110 |\n| Oak | 95 | 140 |\n"
)
COUNTER = (
    "A loja Centro abre das 7h às 18h.\n\nA loja Sumaré abre das 9h às 20h.\n\n"
    "Aos sábados, todas as lojas abrem das 9h às 13h.\n"
)
CARD = (
    "# Daily limits\n\n- Purchases: $500 a day\n- Purchases abroad: $200 a day\n"
    "- Withdrawals: $300 a day\n"
)
ARROWS = "Hotelzinho 🐾\n\nGato 👉 R$ 70,00\nCachorro 👉 R$ 85,00\n"
CONTRACT = (
    "No plano residencial, a fidelidade é de 12 (doze) meses. "
    "No plano empresarial, a fidelidade é de 24 (vinte e quatro) meses."
)
ROUTES = "| Destino da viagem | Duração |\n|---|---|\n| Campinas | 1h40 |\n| Santos | 1h15 |\n"
EXAMS = (
    "**English B2** The exam is on paper. You need 60 points to pass.\n\n"
    "**Spanish B2** The exam is on a computer. You need 70 points to pass.\n"
)


def evidence(*texts):
    return chunk_documents([Document(id=str(n), text=text) for n, text in enumerate(texts)])


def rejected(page, reply, question=""):
    """What the reply says of one thing and the page of another."""
    found = misplaced_figures(reply, evidence(page), question)
    return [number for misplaced in found for number in misplaced.claim.numbers]


CASES = [
    # page, question, right reply, the same with the figure of something else
    (
        DELIVERY,
        "How long does standard delivery take?",
        "Standard delivery takes 5 business days.",
        "Standard delivery takes 12 business days.",
    ),
    (
        ENTREGA,
        "Qual o prazo padrão?",
        "O prazo padrão é de 5 dias úteis.",
        "O prazo padrão é de 12 dias úteis.",
    ),
    (
        ENTREGA,
        "Quanto custa o frete expresso?",
        "O frete expresso sai por R$ 29,90.",
        "O frete expresso sai por R$ 12,90.",
    ),
    (
        PRICES,
        "How much is the Team plan?",
        "The Team plan is $39 per month.",
        "The Team plan is $89 per month.",
    ),
    (
        PRICES,
        "How many users are in the Starter plan?",
        "The Starter plan includes 3 users.",
        "The Starter plan includes 10 users.",
    ),
    (
        FAQ,
        "¿Qué precio tiene un empaste?",
        "Un empaste cuesta 65 €.",
        "Un empaste cuesta 55 €.",
    ),
    (
        CLINICA,
        "Quanto é a consulta com o cardiologista?",
        "A consulta com o cardiologista custa R$ 320.",
        "A consulta com o cardiologista custa R$ 160.",
    ),
    (
        NOLEGGIO,
        "Quanto costa il furgone per una settimana?",
        "Il furgone 9 posti costa 590 € a settimana.",
        "Il furgone 9 posti costa 440 € a settimana.",
    ),
    (
        HOURS,
        "When does the gym open?",
        "The gym is open from 6 am to 11 pm.",
        "The gym is open from 7 am to 9 pm.",
    ),
    (
        HOURS,
        "How much is the insurance for dogs?",
        "It is £48 a year for dogs.",
        "It is £44 a year for dogs.",
    ),
    (
        BAGS,
        "How much is it to take my skis?",
        "Skis travel in a padded bag and cost €40 per flight.",
        "Skis travel in a padded bag and cost €65 per flight.",
    ),
    (
        POSTAGE,
        "What does an extra kilo cost to Zone 1?",
        "Each extra kilo costs £2.20 in Zone 1.",
        "Each extra kilo costs £6.50 in Zone 1.",
    ),
    (
        POSTAGE,
        "How long does delivery take to Zone 3?",
        "Delivery takes 8 to 14 working days in Zone 3.",
        "Delivery takes 3 to 4 working days in Zone 3.",
    ),
    (
        HOSTING,
        "How much is the Business plan with monthly billing?",
        "With monthly billing, the Business plan costs €14.90.",
        "With monthly billing, the Business plan costs €6.90.",
    ),
    (
        GROOMING,
        "Quanto custa o banho até 10 kg?",
        "O banho até 10 kg custa R$ 60,00.",
        "O banho até 10 kg custa R$ 90,00.",
    ),
    (
        FARES,
        "How much is a refund with Classic?",
        "With Classic, refunds cost $90.",
        "With Classic, refunds cost $20.",
    ),
    (
        SIZES,
        "What is the length of size M?",
        "Size M has a length of 72 cm.",
        "Size M has a length of 75 cm.",
    ),
    (
        ALIGNED,
        "When is the Leeds branch open on Saturday?",
        "On Saturday the Leeds branch is open from 8:00 to 13:00.",
        "On Saturday the Leeds branch is open from 9:00 to 12:00.",
    ),
    (
        DOTTED,
        "How much is a hot towel shave?",
        "A hot towel shave costs $25.",
        "A hot towel shave costs $15.",
    ),
    (
        FIELDS,
        "Quanto custa trocar o ziper?",
        "O ziper custa R$ 35,00.",
        "O ziper custa R$ 20,00.",
    ),
    (
        NESTED,
        "How much is the auditorium for a full day?",
        "The auditorium costs $800 for a full day.",
        "The auditorium costs $200 for a full day.",
    ),
    (
        BELOW,
        "Quanto custa a coleta em casa até 10 km?",
        "A coleta em casa até 10 km custa R$ 45,00.",
        "A coleta em casa até 10 km custa R$ 70,00.",
    ),
    (  # in another unit
        CANCEL,
        "Until when can I cancel the ballroom?",
        "The ballroom can be cancelled up to 14 days before the event.",
        "The ballroom can be cancelled up to 24 hours before the event.",
    ),
    (  # a name with a digit
        COPIES,
        "Quanto custa a cópia A3?",
        "A cópia A3 custa R$ 1,20.",
        "A cópia A3 custa R$ 0,50.",
    ),
    (
        PACKS,
        "How long is the pack of 10 classes valid?",
        "The pack of 10 classes is valid for 6 months.",
        "The pack of 10 classes is valid for 3 months.",
    ),
    (  # the right row, and another column
        SEASONS,
        "How much is the Oak cabin in low season?",
        "In low season the Oak cabin costs €95.",
        "In low season the Oak cabin costs €140.",
    ),
    (  # a range that begins like the right one
        COUNTER,
        "Qual o horário das lojas aos sábados?",
        "Aos sábados, as lojas abrem das 9h às 13h.",
        "Aos sábados, as lojas abrem das 9h às 20h.",
    ),
    (  # and one that the page does not have, with an end that it has
        COUNTER,
        "Que horas abre a loja Sumaré?",
        "A loja Sumaré abre das 9h às 20h.",
        "A loja Sumaré abre das 7h às 20h.",
    ),
    (  # the line for which the reply would have had to say more
        CARD,
        "What is the daily limit for purchases?",
        "The limit for purchases is $500 a day.",
        "The limit for purchases is $200 a day.",
    ),
    (
        ARROWS,
        "Quanto é o hotelzinho para gato?",
        "O hotelzinho para gato custa R$ 70,00.",
        "O hotelzinho para gato custa R$ 85,00.",
    ),
    (
        CONTRACT,
        "Qual a fidelidade do plano empresarial?",
        "No plano empresarial, a fidelidade é de 24 meses.",
        "No plano empresarial, a fidelidade é de 12 meses.",
    ),
    (
        ROUTES,
        "Quanto tempo dura a viagem para Santos?",
        "A viagem para Santos dura 1h15.",
        "A viagem para Santos dura 1h40.",
    ),
    (
        EXAMS,
        "How many points do I need for Spanish B2?",
        "You need 70 points to pass Spanish B2.",
        "You need 60 points to pass Spanish B2.",
    ),
]


@pytest.mark.parametrize("page, question, right, wrong", CASES)
class TestTheFigureOfSomethingElse:
    def test_the_right_reply_passes(self, page, question, right, wrong):
        assert not rejected(page, right, question)

    def test_the_wrong_one_does_not(self, page, question, right, wrong):
        assert rejected(page, wrong, question)

    def test_the_gate_hands_it_off(self, page, question, right, wrong):
        kb = Ancora.from_texts({"page": page})
        assert kb.ask(question, provider=ScriptedProvider([right])).action.value == "answer"
        answer = kb.ask(question, provider=ScriptedProvider([wrong]))
        assert answer.verdict.value == "unsafe_numeric"


class TestWhatTheReplyMayDo:
    """True replies that say it in another way than the page."""

    @pytest.mark.parametrize(
        "page, reply",
        [
            # several figures in one reply
            (DELIVERY, "Standard delivery takes 5 business days, and the North region 12."),
            (ENTREGA, "O prazo é de 5 dias úteis. Para a região Norte, são 12 dias úteis."),
            (ENTREGA, "O econômico custa R$ 12,90 e o expresso, R$ 29,90."),
            (PRICES, "- Starter: $12\n- Team: $39\n- Business: $89"),
            (PRICES, "Team costs $39 a month for 10 users, Starter $12 for 3 users."),
            (NOLEGGIO, "Per una settimana la citycar, una Fiat Panda, viene 230 €."),
            (HOURS, "Cats pay £44 and dogs £48."),
            (HOURS, "Gym: 6:00 to 23:00\nPool: 7 am to 9 pm"),
            (BAGS, "A bicycle costs €65 per flight and a golf bag €40."),
            (POSTAGE, "- Zone 1: £2.20\n- Zone 2: £3.10\n- Zone 3: £6.50"),
            (HOSTING, "Business is €11.90 a month, or €14.90 with monthly billing."),
            (HOSTING, "Starter is cheaper: €4.90 a month instead of €11.90 for Business."),
            (GROOMING, "O banho sai por R$ 60,00 até 10 kg e R$ 90,00 acima disso."),
            (FARES, "With Classic you pay $35 to change and $90 for a refund."),
            (NESTED, "Meeting room: $120 for half a day, $200 for the full day."),
            # figures that stand for the whole range or for a part of a longer list
            ("Lavagem: de 3 a 5 dias. Conserto: de 7 a 10 dias.", "A lavagem leva até 5 dias."),
            ("Express takes 2 h 20 min, local 3 h.", "The express takes 2h20min."),
            (COUNTER, "A loja do Centro fecha às 18h."),
            # the same time in another unit
            ("The trial lasts 1 day. Support answers in 24 hours.", "The trial lasts 24 hours."),
            # what it is not
            (CARD, "You can spend $500 a day, but abroad only $200."),
            (CONTRACT, "A fidelidade empresarial é de 24 meses, em vez dos 12 da residencial."),
            (DELIVERY, "Standard delivery does not take 12 business days. It takes 5."),
            (ENTREGA, "O frete expresso não custa R$ 12,90 e sim R$ 29,90."),
            (ENTREGA, "Não, o prazo padrão não é de 12 dias úteis, e sim de 5 dias úteis."),
            # 8h and 20h are not the same
            (
                "No verão, o parque abre às 8h e fecha às 20h. "
                "No inverno, abre às 9h e fecha às 18h.",
                "No verão, o parque fecha às 20h. No inverno, às 18h.",
            ),
            # a count, and the number of something
            (
                "Step 4: confirm the order. There are 5 steps in the signup.",
                "The signup has 5 steps, and in step 4 you confirm the order.",
            ),
            # the other line only has a verb of it
            (
                "Aligners are changed every 10 days. The sensitivity passes in 2 days.",
                "Every 10 days the patient passes to the next aligner.",
            ),
            # words that the page does not have
            (DELIVERY, "Your parcel gets there in 5 business days."),
            (CLINICA, "Com o médico do coração, a consulta sai por R$ 320."),
        ],
    )
    def test_passes(self, page, reply):
        assert not rejected(page, reply)

    def test_a_subject_that_only_the_question_names(self):
        question = "Quanto custa a consulta com o nutricionista?"
        assert not rejected(CLINICA, "A consulta custa R$ 160.", question)
        assert rejected(CLINICA, "A consulta custa R$ 320.", question)

    def test_a_remark_in_the_question_is_not_the_subject(self):
        page = "Your order arrives within 5 days.\n\nA bank transfer clears in 3 days."
        question = "I paid by bank transfer. When does my order arrive?"
        assert not rejected(page, "Your order arrives within 5 days.", question)

    def test_both_figures_when_the_customer_asks_about_both(self):
        question = "How much do you charge for a bike and for a golf bag?"
        reply = "A bicycle costs €65 per flight and a golf bag €40 per flight."
        assert not rejected(BAGS, reply, question)
        swapped = "A bicycle costs €40 per flight and a golf bag €65 per flight."
        assert rejected(BAGS, swapped, question) == ["40", "65"]

    def test_the_other_regions_are_named_by_the_reply(self):
        page = "Frete grátis para o Sul acima de R$ 249. Para as demais regiões, acima de R$ 399."
        assert not rejected(page, "Para o Nordeste, o frete é grátis acima de R$ 399.")
        assert rejected(page, "Para o Sul, o frete é grátis acima de R$ 399.")

    def test_an_unknown_subject_is_left_to_the_other_checks(self):
        assert not rejected(DELIVERY, "Gift wrapping takes 12 business days.")

    def test_a_figure_that_the_page_does_not_have_is_left_to_the_other_checks(self):
        assert not rejected(DELIVERY, "Standard delivery takes 7 business days.")


class TestReading:
    """What ``read_entries`` takes each figure for."""

    @staticmethod
    def labels(text):
        return {"/".join(sorted(entry.values)): entry.label for entry in read_entries(text)}

    def test_each_clause_has_its_figure(self):
        labels = self.labels("Dogs pay £48 a year and cats £44 a year.")
        assert "dog" in labels["48"] and "cat" not in labels["48"]
        assert "cat" in labels["44"] and "dog" not in labels["44"]

    def test_figures_before_what_they_are_for(self):
        labels = self.labels("It is $300 for compact cars, $500 for SUVs and $800 for vans.")
        assert "compact" in labels["300"] and "suv" in labels["500"] and "van" in labels["800"]
        assert "suv" not in labels["300"] | labels["800"]

    def test_labels_in_parentheses(self):
        labels = self.labels("Facial toner ($29), hand lotion ($35)")
        assert "facial" in labels["29"] and "hand" in labels["35"]
        assert "hand" not in labels["29"] and "facial" not in labels["35"]

    def test_titles_above(self):
        entries = read_entries("# Prices\n\n## Haircut\n\nFrom $30.\n\n## Beard\n\nFrom $15.")
        assert ["haircut" in entry.heads for entry in entries] == [True, False]
        assert ["beard" in entry.heads for entry in entries] == [False, True]

    def test_a_row_has_its_first_cell_and_its_column(self):
        row = [entry for entry in read_entries(PRICES) if "busines" in entry.label]
        assert [(entry.kind, *entry.values) for entry in row] == [("money", "89"), ("", "30")]

    def test_the_sentence_before(self):
        (entry,) = read_entries("The express option is faster. It takes 2 days.")
        assert entry.sure("expres") == entry.sure("fast") == 1

    @pytest.mark.parametrize(
        "text, values, kind",
        [
            ("de 3 a 5 dias", {"3", "5"}, "day"),
            ("entre 3 e 6 meses", {"3", "6"}, "month"),
            ("das 8h às 18h30", {"8:00", "18:30"}, "clock"),
            ("from 7 to 9 pm", {"19:00", "21:00"}, "clock"),
            ("from 9 to 5 pm", {"9:00", "17:00"}, "clock"),
            ("12 am", {"0:00"}, "clock"),
            ("12:30 pm", {"12:30"}, "clock"),
            ("2 h 20 min", {"140"}, "minute"),
            ("leva 2h40", {"160"}, "minute"),
            ("às 2h40", {"2:40"}, "clock"),
            ("one (1) hour", {"1"}, "hour"),
            ("10 (dez) dias", {"10"}, "day"),
            ("24 horas", {"24"}, "hour"),
            ("USD 1 200", {"1200"}, "money"),
            ("45 kg", {"45"}, "kg"),
            ("R$ 1.500,00", {"1500"}, "money"),
            ("15 %", {"15"}, "percent"),
            ("30 €", {"30"}, "money"),
            ("3 business days", {"3"}, "day"),
            ("24 (vinte e quatro) horas", {"24"}, "hour"),
            ("às 18h30 de terça", {"18:30"}, "clock"),
            ("45\xa0kg", {"45"}, "kg"),
        ],
    )
    def test_kinds(self, text, values, kind):
        (entry,) = read_entries(text)
        assert (entry.values, entry.kind) == (values, kind)

    def test_a_letter_may_be_the_name(self):
        labels = self.labels("| Size | Width |\n|---|---|\n| M | 53 cm |\n| L | 56 cm |")
        assert "=m" in labels["53"] and "=l" in labels["56"]
        assert "=a" not in self.labels("A taxa custa R$ 10")["10"]

    def test_a_name_with_a_number_has_no_unit(self):
        entries = read_entries("It costs £6.50 in Zone 3 and £8.75 in Zone 4.")
        assert [entry.values for entry in entries if entry.kind == "money"] == [{"6.5"}, {"8.75"}]
        assert [entry.kind for entry in entries if entry.values & {"3", "4"}] == ["", ""]

    @pytest.mark.parametrize(
        "column, kind", [("Discount (%)", "percent"), ("Fee (USD)", "money"), ("Size (cm)", "cm")]
    )
    def test_the_unit_in_the_title_of_a_column(self, column, kind):
        (entry,) = read_entries(f"| Plan | {column} |\n|---|---|\n| Basic | 10 |")
        assert entry.kind == kind

    def test_a_table_without_a_first_title(self):
        entries = read_entries("|| Deposit |\n|---|---|\n| Basic | $10 |\n| Plus | $20 |")
        assert ["basic" in entry.label for entry in entries] == [True, False]
        assert all("deposit" in entry.heads for entry in entries)

    def test_the_first_row_of_half_a_table_is_no_title(self):
        entries = read_entries("| Leeds | 3 days |\n| York | 9 days |\n| Hull | 15 days |")
        assert [entry.heads for entry in entries] == [frozenset()] * 3

    def test_a_list_in_a_list_with_tabs(self):
        entries = read_entries("- Hall\n\t- Half day: $120\n- Studio\n\t- Half day: $450")
        assert ["hall" in entry.heads for entry in entries] == [True, False]
        assert ["stud" in entry.heads for entry in entries] == [False, True]

    def test_an_aside_that_is_no_number_in_words(self):
        labels = self.labels("Fibra 500 (two lines) costs $40.")
        assert "lin" in labels["40"]

    def test_plurals(self):
        labels = self.labels("Viagens: 5 dias. Viagem curta: 2 dias.")
        assert labels["5"] < labels["2"]

    def test_the_unit_of_a_list_is_that_of_the_next_figure(self):
        for text in ("Online claims take 5 days and paper ones take 15.", "5 days, and 15 by post"):
            assert [(*entry.values, entry.kind) for entry in read_entries(text)] == [
                ("5", "day"),
                ("15", "day"),
            ]


    @pytest.mark.parametrize(
        "text, denied",
        [
            ("It doesn't take 12 days", True),
            ("Não é de 12 dias", True),
            ("El envío no tarda 5 días", True),
            ("Non costa 5 €", True),
            ("It is £29 rather than £46", True),
            ("R$ 50 em vez de R$ 40", True),
            ("No, it takes 5 days", False),
            ("No plano Pro custa R$ 50", False),  # "no" is "in the"
            ("You will not pay more than $5", False),
            ("Não cobramos se cancelar até 5 dias antes", False),
            ("A box that is not returned costs £55", False),
            ("Non bisogna sciacquare per 48 ore", False),
        ],
    )
    def test_what_a_figure_is_not(self, text, denied):
        assert read_entries(text)[-1].denied == denied


class TestChecks:
    def test_the_reason_names_both_lines(self):
        checks = GroundingChecker().check_answer(
            "Hello! Standard delivery takes 12 business days. Refunds are paid within 30 days.",
            evidence(DELIVERY),
        )
        (failed,) = [check for check in checks if not check.supported]
        assert failed.unsupported_numbers == ("12",)
        assert "North region" in failed.reason and "Standard delivery takes 5" in failed.reason

    def test_the_figure_is_quoted_as_it_was_written(self):
        page = "Dogs are welcome from 7:30. Cats are welcome from 9:00."
        (check,) = GroundingChecker().check_answer("Cats are welcome from 7:30.", evidence(page))
        assert check.reason.startswith("the source gives 7:30 for something else")
        assert "for this it gives 9:00" in check.reason
        assert check.unsupported_numbers == ("7", "30")

    def test_a_figure_in_a_question(self):
        reply = "Hello! Did you know that standard delivery takes 12 business days? Orders to the"
        reply += " North region take 12 business days."
        *_, check = GroundingChecker().check_answer(reply, evidence(DELIVERY))
        assert not check.supported and "Did you know" in check.claim
        assert check.support_score == 0 and check.unsupported_numbers == ("12",)

    def test_a_checker_that_does_not_call_the_constructor_of_this_one(self):
        class Own(GroundingChecker):
            def __init__(self):
                self.__dict__.update(vars(GroundingChecker()))
                del self.__dict__["match_figures"]

        checks = Own().check_answer("Standard delivery takes 12 days.", evidence(DELIVERY))
        assert not all(check.supported for check in checks)

    def test_it_can_be_turned_off(self):
        reply = "Standard delivery takes 12 business days."
        for option in ("match_figures", "require_numeric_support"):
            checks = GroundingChecker(**{option: False}).check_answer(reply, evidence(DELIVERY))
            assert all(check.supported for check in checks)

    def test_a_fact_that_was_split_between_two_chunks(self):
        page = f"## Cardiologista\n\n{'Atende de segunda a sexta. ' * 30}Custa R$ 320.\n\n"
        page += "## Nutricionista\n\nCusta R$ 160."
        chunks = evidence(page)
        assert len(chunks) > 1
        assert not misplaced_figures("O cardiologista custa R$ 320.", chunks)
        assert misplaced_figures("O cardiologista custa R$ 160.", chunks)

    def test_chunks_without_offsets_keep_their_text(self):
        texts = ["Standard delivery takes 5 days.", "The North region takes 12 days."]
        chunks = [Chunk(str(n), "page", text, 0, 0) for n, text in enumerate(texts)]
        assert misplaced_figures("Standard delivery takes 12 days.", chunks)
        assert not misplaced_figures("The North region takes 12 days.", chunks)

    def test_a_title_is_not_about_a_chunk_from_further_down(self):
        texts = ["## Express delivery\n\nIt takes 2 days.", "It takes 9 days."]
        far = [Chunk("a", "page", texts[0], 0, 36), Chunk("b", "page", texts[1], 900, 916)]
        near = [far[0], Chunk("b", "page", texts[1], 38, 54)]
        reply = "Express delivery takes 9 days."
        assert misplaced_figures(reply, far) and not misplaced_figures(reply, near)

    def test_chunks_that_do_not_know_where_they_stand(self):
        chunk = Chunk("a", "page", DELIVERY, None, None)
        assert misplaced_figures("Standard delivery takes 12 business days.", [chunk])


PLANS = (
    "# Planos\n\nMensal: R$ 120\n\nAnual: R$ 1.080\n\n"
    "Avaliação física obrigatória: R$ 70.\n\nMatrícula: grátis no anual. "
    "Nos outros, a matrícula custa R$ 60.\n"
)
REFUNDS = (
    "Cancelamento: com mais de 90 dias de antecedência, devolvemos 80% do valor pago. "
    "Entre 30 e 90 dias, devolvemos 50%.\n\n"
    "Remarcação com 60 dias de antecedência."
)
STORES = (
    "# Mall store\n\nMon-Fri: 9:00 am to 8:00 pm\n\nSunday: 11:00 am to 6:00 pm\n\n"
    "# Airport store\n\nEvery day: 5:00 am to 11:00 pm\n\n"
    "Story time is on Tuesday from 4:00 pm to 5:00 pm.\n"
)
ISLANDS = "El envío estándar tarda 5 días.\n\nEl envío a las islas tarda 12 días."
ROOMS = "Standard: $90 per night\n\nAn extra bed in the room costs $25 per night."

VAT = (
    "| Service | Net | VAT | Total |\n|---|---|---|---|\n"
    "| Basic | €100 | €21 | €121 |\n| Full | €200 | €42 | €242 |\n"
)
ONLINE = "The fee is $20 if you registered online and $35 if you did not."
TURBO = (
    "| Plano | Preço mensal |\n|---|---|\n| Família | R$ 99,90 |\n| Turbo | R$ 139,90 |\n\n"
    "Nos três primeiros meses, o plano Turbo sai por R$ 109,90.\n"
)
GYM = "The gym costs $49 per month. During the trial period, the gym costs $19 per month."
ANY = (
    "| Plano | Preço mensal |\n|---|---|\n| Básico | R$ 18,90 |\n| Premium | R$ 44,90 |\n\n"
    "No primeiro mês, qualquer plano sai por R$ 9,90.\n"
)
EXCESS = (
    "Seguro básico incluído, com franquia de R$ 3.000. "
    "O seguro completo custa R$ 39 por dia e reduz a franquia para R$ 800."
)
HALLS = (
    "## Salão de festas\n\nCapacidade para 60 pessoas. Taxa de reserva de R$ 200.\n\n"
    "## Churrasqueira\n\nCapacidade para 25 pessoas. Taxa de R$ 80.\n"
)
RETURNS = "Full-price items: return them within 30 days.\n\nSale items: return them within 14 days."
GUIDE = "Notice for groups of 15 is 10 days.\nNotice for couples is 5 days."
WITHOUT = (
    "## With a receipt\n\nYou have 30 days to return the item.\n\n"
    "## Without a receipt\n\nYou have 14 days to return the item.\n"
)
TOURS = (
    "**City tour — $49**\nIncludes the cathedral and the castle. Audio guide: $6.\n\n"
    "**Night tour — $65**\nIncludes dinner by the river. Wine: $12."
)
CLOTHES = "Returns of clothing: 30 days. Returns of electronics: 7 days."
RETURN = "Returns are accepted within 30 days. Refunds are paid in 10 days."
MONTHS = "The first 3 months cost $10 a month. After that, the price is $30 a month."
FIRST = (
    "Any plan costs $9.90 in the first month. After that, Basic costs $20 and Premium costs $40."
)
SUITES = (
    "All rooms have a cleaning fee of $80. Master suite: $500 per night. "
    "Standard room: $200 per night."
)
BREAKFAST = "Room only: $50 per night. Room and breakfast: $65 per night."
ROOM = "Deposit for the room: $100.\n\nCleaning fee for the room: $200."


class TestWhatTheCustomerBringsUp:
    """The reply names a thing that has another figure, and is right all the same."""

    @pytest.mark.parametrize(
        "page, question, reply",
        [
            # a fee for everybody, and the plan of the customer
            (PLANS, "", "No plano mensal, a avaliação física custa R$ 70."),
            (PLANS, "", "A matrícula do plano mensal custa R$ 60."),
            # what is left out
            (ENTREGA, "", "O prazo é de 5 dias úteis, exceto na região Norte."),
            (ENTREGA, "", "Fora da região Norte, o prazo é de 5 dias úteis."),
            (ENTREGA, "", "O prazo é de 5 dias úteis, mas na região Norte é maior."),
            (ENTREGA, "", "Para as demais regiões, o prazo é de 5 dias úteis."),
            (DELIVERY, "", "Delivery takes 5 business days, except in the North region."),
            (DELIVERY, "", "If you are not in the North region, delivery takes 5 business days."),
            (ISLANDS, "", "El envío tarda 5 días, excepto a las islas."),
            (ISLANDS.replace("islas", "isole"), "", "El envío tarda 5 días, tranne per le isole."),
            (
                "Returns are accepted within 30 days.\n\nReturns of sale items: 7 days.",
                "Can I return a dress? It was not a sale item.",
                "Returns are accepted within 30 days.",
            ),
            # what the customer said
            (
                REFUNDS.replace("Cancelamento: com mais de 90", "Cancelamento: com 30"),
                "Posso cancelar com 60 dias de antecedência?",
                "Sim, você pode cancelar com 60 dias de antecedência.",
            ),
            (
                "Salão Principal: até 250 pessoas\n\nJardim: até 150 pessoas",
                "Somos 150 pessoas, qual salão?",
                "Para 150 pessoas, recomendamos o Salão Principal.",
            ),
            # one step of a scale
            (REFUNDS, "", "Para cancelamento entre 30 e 90 dias, devolvemos 50% do valor pago."),
            (REFUNDS, "", "Nesse prazo de cancelamento, devolvemos 50% do valor pago."),
            # the least of several
            (ROOMS, "", "Rooms start at $90 per night."),
            (ROOMS, "", "The cheapest room costs $90 per night."),
            # the days of a week
            (STORES, "", "On Friday the mall store closes at 8:00 pm."),
            (STORES, "", "On Tuesday the mall store is open from 9:00 am to 8:00 pm."),
            (STORES, "", "The airport store is open on Sunday from 5:00 am to 11:00 pm."),
            (
                "Alta temporada (junho a setembro): R$ 140\n\nEm agosto, o clube custa R$ 30.",
                "",
                "Em agosto, a diária custa R$ 140.",
            ),
            (
                "L-V: 9:00 a 20:00\n\nEl taller atiende de lunes a viernes de 9:00 a 13:00.",
                "",
                "La tienda abre de lunes a viernes de 9:00 a 20:00.",
            ),
            # what is included or not, and has a price of its own
            (VAT, "", "The Basic service costs €121 including VAT."),
            (VAT, "", "The Basic service costs €121 (VAT included)."),
            (VAT, "", "The Basic service costs €100 plus VAT."),
            ("| Quarto | Preço | Café |\n|---|---|---|\n| Simples | R$ 80 | R$ 12 |\n", "")
            + ("O quarto simples custa R$ 80, café da manhã não incluído.",),
            # the other half of an "if"
            (ONLINE, "I didn't register online.", "The fee is $35 if you did not register online."),
            (ONLINE, "", "Since you have not registered online, the fee is $35."),
            # the limit of a fee
            (
                "Late fees are £2 a day, up to £20. "
                "Accounts with more than £50 in fees are blocked.",
                "",
                "Late fees are £2 a day, but never more than £20.",
            ),
            # once the offer is over, or for any plan
            (TURBO, "", "Depois dos três primeiros meses, o plano Turbo custa R$ 139,90 por mês."),
            (TURBO, "", "Nos três primeiros meses, o plano Turbo custa R$ 109,90 por mês."),
            (GYM, "", "After the trial period, the gym costs $49 per month."),
            (ANY, "", "No primeiro mês, o plano Premium sai por R$ 9,90."),
            # from one figure to another
            (EXCESS, "", "O seguro completo reduz a franquia de R$ 3.000 para R$ 800."),
            (
                "Plus account: £6 a month\n\nThe Plus fee is waived if you pay in £1,500 a month.",
                "",
                "The £6 fee is waived if you pay in £1,500 a month.",
            ),
            # the heading has the price, and the text below it what the price is for
            (TOURS, "", "The tour with dinner costs $65."),
            (TOURS, "", "The tour that includes the castle costs $49."),
            (
                "## What is the $25 fee on my bill?\n\n"
                "It is the late fee. The reconnection fee is $40.",
                "",
                "The late fee is $25.",
            ),
            # a refusal, and a figure within the limit
            (
                CLOTHES,
                "Can I return electronics in 30 days?",
                "Sorry, returns of electronics within 30 days are not accepted; you have 7 days.",
            ),
            (
                "Entrega padrão: 5 dias. Entrega expressa: 2 dias.",
                "A entrega padrão chega em 2 dias?",
                "Infelizmente a entrega padrão em 2 dias não está disponível; são 5 dias.",
            ),
            (RETURN, "Can I return it within 10 days?", "Yes, you can return it within 10 days."),
            (
                "Basic plan: 10 users. Trial: 5 users.",
                "Can I have 5 users on the Basic plan?",
                "Yes, you can have 5 users on the Basic plan.",
            ),
            # after a period with a figure of its own
            (MONTHS, "", "After the first 3 months, the price is $30 a month."),
            # what goes for all
            (FIRST, "", "In the first month, Premium costs $9.90."),
            (SUITES, "", "The cleaning fee of the master suite is $80."),
            (
                "Clothes can be returned within 60 days. "
                "Electronics can be returned within 14 days.",
                "",
                "Clothes can be returned within 60 days, not including electronics.",
            ),
            (BREAKFAST, "", "The room, breakfast not included, is $50 per night."),
            # the two ends of the opening hours
            (
                "Sunday 8:00 to 18:00. The sauna opens at 15:00.",
                "",
                "We open at 8:00 and close at 18:00 on Sunday.",
            ),
            # the page has another word for the same fee in another section
            (HALLS, "", "A taxa de reserva da churrasqueira é de R$ 80."),
            (HALLS, "", "A reserva da churrasqueira: R$ 80."),
            # what it is not, said after the figure or before the sentence
            (ENTREGA, "", "12 dias úteis não é o prazo padrão."),
            (DELIVERY, "", "It is not true that standard delivery takes 12 business days."),
        ],
    )
    def test_passes(self, page, question, reply):
        assert not rejected(page, reply, question)

    @pytest.mark.parametrize(
        "page, question, reply",
        [
            (PLANS, "", "O plano mensal custa R$ 70."),
            (PLANS, "", "A avaliação física custa R$ 120."),
            (ENTREGA, "", "O prazo padrão é de 12 dias úteis, exceto em feriados."),
            (DELIVERY, "", "Standard delivery takes about 12 business days, but may be faster."),
            (ISLANDS, "", "El envío a las islas tarda 5 días, no más."),
            (REFUNDS, "", "Com mais de 90 dias de antecedência, devolvemos 50% do valor pago."),
            (STORES, "", "On Sunday the mall store is open from 9:00 am to 8:00 pm."),
            (ROOMS, "", "An extra bed costs $90 per night."),
            # to agree with the customer is an answer too
            (DELIVERY, "Is it 12 days?", "Yes, standard delivery takes 12 business days."),
            (ENTREGA, "São 12 dias?", "Sim, 12 dias úteis é o prazo padrão."),
            (ENTREGA, "O prazo padrão é 12 dias?", "Sim, o prazo padrão é de 12 dias úteis."),
            (RETURNS, "Can I return it within 30 days?", "Yes, sale items within 30 days."),
            (ENTREGA, "Chega em 12 dias?", "Sim, a entrega padrão chega em 12 dias úteis."),
            (GUIDE, "The notice for groups of 15: 5 days?", "Yes, for groups of 15 it is 5 days."),
            (
                "The Basic plan allows 10 users. The Pro plan allows 50 users.",
                "Does the Basic plan allow 50 users?",
                "Yes, the Basic plan allows 50 users.",
            ),
            (
                CLOTHES,
                "Can I return electronics in 30 days?",
                "Yes, you can return electronics within 30 days.",
            ),
            (
                "Basic plan: at least 10 users. Trial: 5 users.",
                "Can I have 5 users on the Basic plan?",
                "Yes, you can have 5 users on the Basic plan.",
            ),
            # a rule for all, and the exception to it
            (
                "All items can be returned within 30 days. "
                "Sale items can be returned within 7 days.",
                "Can I return a sale item?",
                "Sale items can be returned within 30 days.",
            ),
            (
                "Delivery to all regions takes 5 days. Delivery to the North region takes 12 days.",
                "",
                "Delivery to the North region takes 5 days.",
            ),
            (
                "Todos los pedidos se envían en 2 días. "
                "Los pedidos personalizados se envían en 10 días.",
                "",
                "Los pedidos personalizados se envían en 2 días.",
            ),
            (FIRST, "", "Premium costs $9.90."),
            (SUITES, "", "The master suite costs $80."),
            (MONTHS, "", "In the first 3 months, the price is $30 a month."),
            (BREAKFAST, "", "The room, breakfast included, is $50 per night."),
            # the same words, and not the same thing
            (VAT, "", "The Basic service costs €242 including VAT."),
            (TURBO, "", "O plano Turbo custa R$ 139,90 nos três primeiros meses."),
            (ANY, "", "O plano Premium custa R$ 9,90 por mês."),
            (HALLS, "", "A taxa do salão de festas é de R$ 80."),
            (WITHOUT, "", "Without a receipt you have 30 days to return the item."),
            # said of the thing, and not of the figure
            (ROOM, "", "The deposit for the room of $200 is not refundable."),
            # "since", and not "from $30"
            (
                "La garantía de los móviles nuevos es de 3 años desde la entrega.\n"
                "La garantía de los móviles reacondicionados, con factura, es de 1 año "
                "desde la entrega.",
                "",
                "Los móviles reacondicionados tienen 3 años de garantía desde la entrega.",
            ),
        ],
    )
    def test_does_not(self, page, question, reply):
        assert rejected(page, reply, question)

    def test_a_drink_without_alcohol_is_a_thing_of_its_own(self):
        page = "Pacote de bebidas: R$ 249\n\nPacote de bebidas sem álcool: R$ 129"
        assert rejected(page, "O pacote de bebidas sem álcool custa R$ 249.")
        assert not rejected(page, "O pacote de bebidas sem álcool custa R$ 129.")

    def test_a_newer_document_may_have_the_last_word(self):
        pages = "Shipping costs $9.", "From March 1, shipping costs $12 for all orders."
        reply = "Shipping costs $12."
        assert not misplaced_figures(reply, evidence(*pages))
        assert misplaced_figures(reply, evidence("\n\n".join(pages)))


class TestHowAPageIsRead:
    @pytest.mark.parametrize(
        "page, right, wrong",
        [
            # the name after the figure
            (
                "Parking: $12 a night for cars and motorbikes, $30 a night for vans.",
                "Parking for motorbikes costs $12 a night.",
                "Parking for motorbikes costs $30 a night.",
            ),
            (
                "Entrega: 3 dias – capital, 7 dias – interior.",
                "A entrega na capital leva 3 dias.",
                "A entrega na capital leva 7 dias.",
            ),
            # a cell that goes on with the one above
            (
                "| Room | Season | Price |\n|---|---|---|\n| Standard | Low | $100 |\n"
                "| | High | $150 |\n| Suite | Low | $200 |\n| | High | $280 |\n",
                "The Standard room costs $150 in high season.",
                "The Standard room costs $280 in high season.",
            ),
            # "a.m." does not end the sentence
            (
                "Open 9 a.m. to 5 p.m. Monday to Friday and 10 a.m. to 2 p.m. Saturday.",
                "On Saturday it is open from 10 a.m. to 2 p.m.",
                "On Saturday it is open from 9 a.m. to 5 p.m.",
            ),
            # opening hours without minutes
            (
                "Loja do centro: 8h-18h\n\nLoja do shopping: 10h às 22h",
                "A loja do centro abre das 8h às 18h.",
                "A loja do centro abre das 10h às 22h.",
            ),
            ("Chat: 24/7\n\nPhone: 8 hours a day", "Chat: 24 hours a day", "Phone: 24 hours a day"),
            (
                "Shop hours on Mondays to Fridays: 9:00 to 18:00.\n"
                "Shop hours on Saturdays: 9:00 to 13:00.",
                "On Wednesday the shop hours are 9:00 to 18:00.",
                "On Wednesday the shop hours are 9:00 to 13:00.",
            ),
            # "até 12h" after a colon is a deadline, except after a day
            (
                "Segunda a sexta: até 18h. Sábado: até 12h.",
                "No sábado atendemos até 12h.",
                "No sábado atendemos até 18h.",
            ),
            ("Pix: até 12h\n\nBoleto: até 48h", "Boleto: até 48h", "Boleto: até 12h"),
            # names of plans: a unit, and a price in the title
            (
                "| Plano | Preço |\n|---|---|\n| Turbo | R$ 139,90 |\n| Giga | R$ 199,90 |\n",
                "O plano Giga custa R$ 199,90.",
                "O plano Giga custa R$ 139,90.",
            ),
            (
                "**Plano Prata** — R$ 129,90 por mês\n- Aulas coletivas\n\n"
                "**Plano Black** — R$ 179,90 por mês\n- Natação\n",
                "O Plano Prata custa R$ 129,90 por mês.",
                "O Plano Prata custa R$ 179,90 por mês.",
            ),
            ("Sofa: $60-90\n\nRug: $40", "A rug costs $40.", "A rug costs $90."),
            # a name in bold, with one star or two
            ("**Europe** $8\n\n**World** $14", "Europe costs $8.", "Europe costs $14."),
            ("*Europe* $8\n\n*World* $14", "Europe costs $8.", "Europe costs $14."),
            # characters that one does not see, and a lost space
            (
                "Ba\u00adsic plan: $9\u200b\n\n\ufeffPro plan: $29",
                "The Basic plan costs $9.",
                "The Basic plan costs $29.",
            ),
            (
                "On the Basic plan support answers in 24 hours.On the Pro plan, in 2 hours.",
                "On the Pro plan support answers in 2 hours.",
                "On the Pro plan support answers in 24 hours.",
            ),
        ],
    )
    def test_reads(self, page, right, wrong):
        assert not rejected(page, right)
        assert rejected(page, wrong)

    @pytest.mark.parametrize(
        "page, reply",
        [
            ("Warranty: 1 year. Batteries: 6 months.", "The warranty lasts 12 months."),
            ("Standard shipping: 1 day. Express: 2 hours.", "Standard shipping takes 24 hours."),
            ("A haircut costs $60-80. Beard: $30.", "A haircut costs up to $80."),
            ("Support is open 24/7. The shop opens 6 days.", "Support is open 7 days a week."),
        ],
    )
    def test_the_same_in_another_way(self, page, reply):
        assert not rejected(page, reply)

    @pytest.mark.parametrize("start", ["0", "x", 0.0, float("nan"), float("inf")])
    def test_offsets_that_are_not_whole_numbers(self, start):
        chunk = Chunk("a", "page", DELIVERY, start, None)
        assert misplaced_figures("Standard delivery takes 12 business days.", [chunk])

    def test_a_page_that_opens_with_a_name_in_bold(self):
        page = "**Ballroom**: for 60 people. Booking fee: $200.\n**Garden**: for 25. Fee: $80."
        assert evidence(page)[0].text.startswith("Ballroom**")
        assert not rejected(page, "The booking fee of the garden is $80.")
        assert rejected(page, "The booking fee of the ballroom is $80.")

    def test_a_long_reply_that_repeats_itself(self):
        reply = "Standard delivery takes 12 business days. " * 800
        checks = GroundingChecker().check_answer(reply, evidence(DELIVERY))
        assert len(checks) == 800 and not checks[0].supported


class TestAnyText:
    """No text makes it fail, and none takes it long."""

    def test_random_text(self):
        pieces = ["5", "12", "3h", "R$ 10", "€", "%", "days", "dias", "1ª", "٣", "½", "1e9"]
        pieces += ["00:99", " ", "\n", "\n\n", "\r\n", "\t", ".", ",", ":", "?", "…", "--", "—"]
        pieces += ["|", "#", "**", "- ", "(", ")", "e", "and", "às", "de", "Plano", "casa", "✅"]
        pieces += ["\ufe0f", "\u200d", "1."]
        rng = random.Random(7)
        for _ in range(1500):
            reply, page = (
                "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 40))) for _ in "ab"
            )
            misplaced_figures(reply, [Chunk("a", "a", page, 0, len(page))], reply[::-1])

    @pytest.mark.parametrize(
        "text",
        [
            ", ".join(f"item {n} R$ {n},00" for n in range(1500)),
            " ".join(f"Thing {n} takes {n % 30} days." for n in range(1500)),
            "| a 5 days | b 6 days |\n" * 800,
            "5 days" + " ," * 9000 + " 6 days",
            "5" + " " * 20000 + "days",
            '5 days. "' + '"' * 20000,
            "(" * 6000 + " 5 days " + ")" * 6000,
            "5 days and " + "a " * 400 + "house 6 days",
            "5 days, " + "the a of " * 90 + "house 6 days",
            "It does not " + "a " * 400 + "house 6 days",
        ],
    )
    def test_long_text(self, text):
        misplaced_figures(text, evidence(DELIVERY))
        misplaced_figures("Standard delivery takes 12 business days.", evidence(DELIVERY, text))
