"""The number of a part of a document is not a fact, and a fact is never taken for one."""

import time

import pytest

from ancora import Ancora, Policy, ScriptedProvider, Verdict
from ancora.grounding import GroundingChecker
from ancora.outline import numbers_to_check, read_source
from ancora.textutil import extract_numbers
from ancora.types import Chunk

QUESTION = "Qual o prazo da entrega padrão?"
RIGHT = "A entrega padrão leva 5 dias úteis."
WRONG = "A entrega padrão leva 3 dias úteis."
# Every way of numbering the part about delivery.
TERMS = {
    "dot": "1. Os pedidos são feitos no site.\n2. Aceitamos Pix.\n3. {x}",
    "paren": "1) Os pedidos são feitos no site.\n2) Aceitamos Pix.\n3) {x}",
    "dash": "1 - Os pedidos são feitos no site.\n2 - Aceitamos Pix.\n3 - {x}",
    "keycap": "1️⃣ Os pedidos são feitos no site.\n2️⃣ Aceitamos Pix.\n3️⃣ {x}",
    "bold": "**1.** Os pedidos são feitos no site.\n**2.** Aceitamos Pix.\n**3.** {x}",
    "heading": "## 1. Pedidos\nSão feitos no site.\n\n## 2. Pix\nAceito.\n\n## 3. Entrega\n{x}",
    "no mark": "1 PEDIDOS\nSão feitos no site.\n\n2 PIX\nAceito.\n\n3 ENTREGA\n{x}",
    "alone": "3. {x}",
    "one line": "1. Os pedidos são feitos no site. 2. Aceitamos Pix. 3. {x}",
    "article": "Art. 1º Os pedidos são feitos no site.\nArt. 2º Aceitamos Pix.\nArt. 3º {x}",
    "paragraph": "§ 1º Os pedidos são feitos no site.\n§ 2º Aceitamos Pix.\n§ 3º {x}",
    "clause": "Cláusula 3 - Entrega\n{x}",
    "step": "Passo 1: Peça no site.\nPasso 2: Pague com Pix.\nPasso 3: {x}",
    "named": "Regra 1: peça no site.\nRegra 2: pague com Pix.\nRegra 3: {x}",
    "level 2": "2.1 Aceitamos Pix.\n3 ENTREGA\n3.1 {x}",
    "level 3": "3.1.2 Aceitamos Pix.\n3.1.3 {x}",
    "lower case": "1 - peça no site, com o CPF e o endereço completos do titular.\n"
    "2 - pague com Pix, boleto ou cartão de crédito de qualquer banco.\n3 - {x}",
    "keycap, lower case": "1️⃣ peça no site\n2️⃣ pague com Pix\n3️⃣ {x}",
    "bar": "1 | Pedidos | São feitos no site.\n2 | Pix | Aceito.\n3 | Entrega | {x}",
    "ordinal": "1º) Pedidos\nSão feitos no site.\n2º) Pix\nAceito.\n3º) Entrega\n{x}",
    "nth": "1ª Etapa: peça no site.\n2ª Etapa: pague com Pix.\n3ª Etapa: {x}",
    "nº": "Regra nº 1: peça no site.\nRegra nº 2: pague com Pix.\nRegra nº 3: {x}",
    "abbreviation": "Cap. 3 Entrega\n{x}",
    "alone on a line": "2\nPagamento\nAceitamos Pix, boleto e cartão de crédito de qualquer "
    "banco.\n3\nEntrega\n{x}",
    "one heading": "## 3 Entrega\n{x}",
    "capitals": "3 ENTREGA\n{x}",
    "page": "Página 3 de 10\n\n{x}",
    "foot of a page": "{x}\n- 3 -\nAs trocas podem ser pedidas no site ou em uma das nossas "
    "lojas.\n- 4 -",
    "foot of a page, in words": "{x}\nPágina | 3\nAs trocas são grátis.",
    "foot of a page, spaced out": "{x}\n3 | P á g i n a\nAs trocas são grátis.",
    "foot of a page, of 10": "{x}\n3 de 10\nAs trocas são grátis.",
    "escaped": "## **3\\. Entrega**\n\n{x}",
    "one of three": "Passo 1 de 3: {x}",
    "sub-item": "Subitem 3 - Entrega\n{x}",
    "in Spanish": "Párrafo 3. Entrega\n{x}",
    "cited": "{x} Conforme a cláusula 3, o prazo conta do pagamento.",
    "cited with others": "{x} Veja as cláusulas 1, 2, e 3.",
    "cited in a range": "{x} Veja as cláusulas 1ª à 3ª.",
}


def ask(source, reply, question=QUESTION, **options):
    docs = source if isinstance(source, dict) else {"termos": source}
    return Ancora.from_texts(docs, **options).ask(question, provider=ScriptedProvider([reply]))


@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
def test_number_of_a_part_does_not_back_a_figure(terms):
    source = terms.format(x=RIGHT)
    assert ask(source, RIGHT).is_answerable
    answer = ask(source, WRONG)
    assert not answer.is_answerable
    assert answer.verdict is Verdict.UNSAFE_NUMERIC
    assert answer.claim_checks[0].reason == (
        "numbers that count the parts of a source and are not facts in it: 3"
    )


@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
def test_figure_without_a_subject_is_not_backed_either(terms):
    source = terms.format(x=RIGHT)
    assert ask(source, "São 5 dias úteis.").is_answerable
    assert not ask(source, "São 3 dias úteis.").is_answerable


def test_real_figure_equal_to_the_number_of_its_part():
    source = "1. Aceitamos Pix.\n2. As trocas são grátis.\n3. A entrega padrão leva 3 dias úteis."
    assert ask(source, WRONG).is_answerable
    assert not ask(source, RIGHT).is_answerable


RULES = (
    "Regulamento da academia\n\n1. Matrícula\nA matrícula é feita na recepção.\n\n"
    "2. Mensalidade\nA mensalidade vence todo dia 15.\n\n"
    "3. Convidados\nCada aluno pode trazer 4 convidados por mês.\n\n"
    "4. Aulas\nAs turmas de spinning têm até 20 alunos e a aula é na sala 7.\n\n"
    "5. Pontos\nCada amigo indicado rende 50 pontos.\n\n"
    "6. Estacionamento\nO estacionamento custa R$ 9 por hora."
)


@pytest.mark.parametrize(
    ("question", "right", "wrong"),
    [
        ("Quantos convidados posso trazer?", "Cada aluno pode trazer 4 convidados.", "2"),
        ("Quantos convidados posso trazer?", "Cada aluno pode trazer 4 por mês.", "2"),
        ("Quantos convidados posso trazer?", "- **4 Convidados** por aluno, todo mês", "2"),
        ("Em que sala é a aula de spinning?", "A aula de spinning é na sala 7.", "5"),
        ("Em que sala é a aula de spinning?", "A sala da aula de spinning é a 7.", "5"),
        ("Quantos pontos rende um amigo indicado?", "Cada amigo indicado rende 50 pontos.", "6"),
        ("Quanto custa o estacionamento?", "O estacionamento custa R$ 9 por hora.", "6"),
        ("Quando vence a mensalidade?", "A mensalidade vence no dia 15.", "2"),
    ],
)
def test_figure_of_any_kind(question, right, wrong):
    figure = next(word for word in ("50", "15", "4", "7", "9") if word in right)
    assert ask(RULES, right, question).is_answerable
    assert not ask(RULES, right.replace(figure, wrong), question).is_answerable


def test_part_of_another_document():
    docs = {"entrega": RIGHT, "trocas": "Cláusula 8 - Trocas\nAs trocas são grátis."}
    assert ask(docs, RIGHT).is_answerable
    assert not ask(docs, "A entrega padrão leva 5 dias úteis, conforme a cláusula 8.").is_answerable


@pytest.mark.parametrize(
    ("source", "question", "reply"),
    [
        (
            "Combo 1: X-burguer, R$ 28,00\nCombo 2: X-salada, R$ 32,00",
            "Quanto custa o combo 2?",
            "O combo 2 custa R$ 32,00.",
        ),
        (
            "Estacionamento\n1 Hora R$ 10,00\n2 Horas R$ 18,00\n3 Horas R$ 24,00",
            "Quanto custam 3 horas de estacionamento?",
            "O estacionamento por 3 horas custa R$ 24,00.",
        ),
        (
            "Lanches da casa\n1 - X-Salada: pão, carne e queijo.\n2 - X-Tudo: pão, carne e ovo.",
            "O que vem no lanche 2?",
            "O lanche 2 é o X-Tudo: pão, carne e ovo.",
        ),
        (
            "Andares do hospital\n1 - Recepção\n2 - Pediatria\n3 - Cardiologia",
            "Em que andar fica a cardiologia?",
            "O andar da cardiologia no hospital é o 3º.",
        ),
        (
            "Ramais\n21 - Financeiro\n22 - Agendamento\n23 - Ouvidoria",
            "Qual o ramal do agendamento?",
            "O número do agendamento nos ramais é 22.",
        ),
        (
            "Programação de julho\n12 - Show de jazz\n13 - Teatro infantil",
            "Que dia é o teatro infantil?",
            "O teatro infantil é no dia 13 de julho.",
        ),
        (
            "Nossas lojas\n1. Centro: Rua da Bahia\n2. Savassi: Avenida do Contorno",
            "Quantas lojas vocês têm no centro e na Savassi?",
            "Temos 2 lojas: Centro e Savassi.",
        ),
        (
            "Preço do passeio de barco\n\n| Pessoas | Preço |\n|---|---|\n| 1 | R$ 50 |\n"
            "| 2 | R$ 90 |\n| 3 | R$ 120 |",
            "Quanto custa o passeio de barco para 3 pessoas?",
            "O passeio de barco para 3 pessoas custa R$ 120.",
        ),
        (
            "3 DORMITÓRIOS\nSENDO 1 SUÍTE\n2 VAGAS DE GARAGEM\nÁREA DE LAZER COMPLETA",
            "Quantas vagas de garagem tem o apartamento?",
            "O apartamento tem 2 vagas de garagem.",
        ),
        (
            "SEMANA DA SAÚDE\n\n12 DE MAIO\nPalestra sobre sono\n\n14 DE MAIO\nVacinação",
            "Quando é a palestra sobre sono?",
            "A palestra sobre sono é no dia 12 de maio.",
        ),
        (
            "Material escolar\n4 - Cadernos\n2 - Lápis\n1 - Caixa de giz\n3 - Borrachas",
            "Quantas borrachas pede a lista de material escolar?",
            "O material escolar pede 3 borrachas.",
        ),
        (
            "Auditório Araucária – cap. 120, som e palco",
            "Qual a capacidade do Auditório Araucária?",
            "O Auditório Araucária tem lugar para 120 pessoas, com som e palco.",
        ),
        (
            "Zonas de entrega:\n1. Centro – R$ 8,00\n2. Água Verde – R$ 12,00",
            "Qual a taxa de entrega da zona 2?",
            "A entrega na zona 2 (Água Verde) custa R$ 12,00.",
        ),
        (
            "Novidades do aplicativo\n5.1 - Correção de erros\n5.2 - Modo escuro",
            "Que versão do aplicativo tem modo escuro?",
            "A versão 5.2 do aplicativo tem modo escuro.",
        ),
        (
            "PIZZAS\n1. Margherita - R$ 42,00\n2. Calabresa - R$ 39,00\n\nDOCES\n"
            "3. Chocolate - R$ 40,00\n4. Banana - R$ 38,00",
            "Quanto custam os doces de chocolate?",
            "Nos doces, Chocolate (número 3) custa R$ 40,00.",
        ),
    ],
)
def test_right_reply_is_still_delivered(source, question, reply):
    assert ask(source, reply, question).is_answerable


@pytest.mark.parametrize("item", ["{} - {}", "{}: {}", "{}) {}", "{}️⃣ {}", "{}. {}"])
@pytest.mark.parametrize("last", [3, 9])
def test_keys_of_a_menu_are_facts(item, last):
    keys = {1: "Consultas", 2: "Exames", last: "Financeiro"}
    menu = "\n".join(item.format(key, title) for key, title in keys.items())
    question = "Ao ligar para a clínica, qual é o número do financeiro?"
    source = f"Ao ligar para a clínica, tecle:\n{menu}"
    assert ask(source, f"Ao ligar para a clínica, o financeiro é o {last}.", question).is_answerable


@pytest.mark.parametrize(
    ("source", "question", "reply"),
    [
        (  # was read as "Etapa 3." and a 2
            "Etapa 3.1: Separação do pedido.\nEtapa 3.2: A entrega padrão leva 5 dias úteis.",
            QUESTION,
            "A entrega padrão leva 2 dias úteis.",
        ),
        (  # "nº3" has never been read as a number
            "Cláusula nº3 - Entrega\nA entrega padrão leva 5 dias úteis.",
            "Em que cláusula está a entrega padrão?",
            "A entrega padrão está na cláusula 3.",
        ),
        (  # is read as 3200
            "Receita do bolo\nPasso 3\n200 g de farinha no bolo.",
            "Quanta farinha vai no bolo?",
            "Vai 200 g de farinha no bolo.",
        ),
        (  # 12 and 500 ml are not 12500 ml
            "Kit 12 1) 500 ml de xampu 2) 300 ml de condicionador",
            "Quanto xampu tem o kit?",
            "O kit tem 12500 ml de xampu e condicionador.",
        ),
        ("4. O plano básico tem 1 aparelho. 5. O máximo é 3.", "Quantos aparelhos?", "Sim, 4!"),
    ],
)
def test_number_that_no_source_has_is_not_made_up(source, question, reply):
    assert not ask(source, reply, question).is_answerable


def test_tolerance_does_not_cover_the_number_of_a_part():
    docs = {
        "a": "3. Entrega\nO prazo é de 3 dias corridos.",
        "b": "Entrega para todo o Brasil, com rastreio pelo site.",
        "c": "As trocas levam 10 dias úteis. Veja também a entrega.",
    }
    answer = ask(
        docs,
        "São 3 dias úteis.",
        "Qual o prazo da entrega em dias úteis?",
        policy=Policy(max_unsupported_claims=1),
    )
    assert answer.verdict is Verdict.UNSAFE_NUMERIC


def test_number_of_steps_has_to_be_in_a_passage_about_them():
    text = "Pedir a troca de um produto: " + " ".join(f"{n}) Passo da troca." for n in range(1, 8))
    chunks = [
        Chunk("a", "troca", text, 0, len(text)),
        Chunk("b", "troca", "8) Aguarde o código.", len(text), len(text) + 20),
    ]
    check = GroundingChecker().check_claim("São 8 passos para pedir a troca de um produto.", chunks)
    assert check.unsupported_numbers == ("8",)
    check = GroundingChecker().check_claim("São 7 passos para pedir a troca de um produto.", chunks)
    assert check.supported


def test_name_of_a_list_may_be_in_another_chunk():
    chunks = [
        Chunk("a", "menu", "Lanches da casa\n1. X-Salada\n2. X-Bacon", 0, 38),
        Chunk("b", "menu", "3. X-Tudo com ovo\n4. X-Duplo com queijo", 38, 78),
    ]
    assert GroundingChecker().check_claim("O lanche 4 é o X-Duplo com queijo.", chunks).supported
    assert not GroundingChecker().check_claim("O prato 4 é o X-Duplo com queijo.", chunks).supported


def test_tolerance_does_not_cover_a_reply_off_the_subject():
    docs = {
        "a": "Entrega expressa\nO prazo é de 5 dias úteis.",
        "b": "Entrega expressa aos sábados. 3ª etapa: o motoboy sai em 5 dias corridos.",
    }
    policy = Policy(max_unsupported_claims=1)
    answer = ask(docs, "São 5 dias úteis.", "Como é a entrega expressa?", policy=policy)
    assert answer.verdict is Verdict.OFF_TOPIC


PARTS = (
    "Como pedir uma troca:\n1. Abra o pedido no site.\n2. Envie as fotos.\n3. Aguarde o código.\n"
    "\nCláusula 4 - Prazo da troca\n4.1 O pedido é analisado em 7 dias.\n4.2 O frete é grátis."
)


@pytest.mark.parametrize(
    "claim",
    [
        "conforme o item 3",
        "no passo 3 você aguarda o código",
        "3) Aguarde o código.",
        "3º passo",
        "passos 2 e 3",
        "clauses 3 and 4",
        "item 4.1",
        "4.1 O pedido é analisado",
        "opção 3 connects you",
        "a 3 é para o código",
        "3 para o código",
        "tecle 3",
        "envie 3",
        "conforme o ponto 3",
        "según el punto 3",
        "reply `3` to this message",
        "o código da troca é 3",
        "a opção é a 3",
        "no 3º passo",
        "regra nº 3",
        "São 3 (três) etapas.",
        "São 3 etapas.",
        "São 3 passos simples.",
        "the 3 steps",
        "em 7 dias",  # reported, as the facts of the source are not known here
    ],
)
def test_part_that_the_source_has(claim):
    assert numbers_to_check(claim, [read_source(PARTS)]) == (["7"] if "7" in claim else [])


@pytest.mark.parametrize(
    ("claim", "numbers"),
    [
        ("leva 3 dias", ["3"]),
        ("3 a 4 dias", ["3", "4"]),
        ("entre 1 e 3 horas", ["1", "3"]),
        ("3º dia útil", ["3"]),
        ("3 (três) dias", ["3"]),
        ("3-day pass", ["3"]),
        ("em até 3x", ["3"]),
        ("R$ 3", ["3"]),
        ("3%", ["3%"]),
        ("3 pessoas", ["3"]),
        ("the room seats 3 people", ["3"]),
        ("no mínimo 3", ["3"]),
        ("abre às 3", ["3"]),
        ("Prazo: 3", ["3"]),
        ("cláusula 4, 3 dias após", ["3"]),
        ("São 2 etapas.", ["2"]),
        ("conforme o item 9", ["9"]),
        ("3 GB", ["3"]),
        ("às 3:30", ["3", "30"]),
        ("a 3 reais", ["3"]),
        ("3, 5 ou 7 dias", ["3", "5", "7"]),
        ("itens 2 e 3%", ["3%"]),
        ("item 2 e 3 convidados", ["3"]),
        ("R$ 3 no passo 2", ["3"]),
        ("o conserto exige 3 (três) dias", ["3"]),
        ("3 convidados ou 2 etapas", ["3", "2"]),
        ("espere na linha 3 minutos", ["3"]),
        ("itens 2 e R$ 3", ["3"]),
        ("Pague 3 para levar", ["3"]),
        ("The 3 pools are open", ["3"]),
        ("a casa acomoda entre 1 e 3", ["1", "3"]),
        ("Temos 3.", ["3"]),
        ("o número máximo de trocas é 3", ["3"]),
        ("the maximum number of steps is 3", ["3"]),
        ("na opção grátis, o limite é 3", ["3"]),
        ("envie 3 fotos", ["3"]),
        ("escolha 3 sabores", ["3"]),
        ("o 3º café é grátis", ["3"]),
    ],
)
def test_quantity_has_to_be_a_fact(claim, numbers):
    assert numbers_to_check(claim, [read_source(PARTS)]) == numbers


@pytest.mark.parametrize(
    "text",
    [
        "Promoções de setembro\n1 - Pix\n2 - Boleto",
        "Setembro\n7 - Independência\n\nComo comprar\n1 - Escolha\n2 - Pague",
        "5 - Entregas\nTodo o país.\n\n6 - Feriados\n\nSetembro\n7 - Independência",
    ],
)
def test_days_of_a_month_and_parts_together(text):
    days = {"7"} & set(extract_numbers(text))
    source = read_source(text)
    assert source.facts == days
    assert source.parts == set(extract_numbers(text)) - days


def test_without_parts_every_number_is_checked():
    assert numbers_to_check("São 3 etapas, item 2.", [read_source("A entrega é rápida.")]) == [
        "3",
        "2",
    ]


@pytest.mark.parametrize(
    ("text", "facts"),
    [
        ("Parcelamos em até\n3. Acima disso, só à vista.", {"3"}),
        ("Ligue:\n(11) 4002-8922", {"11", "4002", "8922"}),
        ("4.90 Esfiha\n5.90 Quibe\n6.50 Pastel", {"4.9", "5.9", "6.5"}),
        ("3 Quartos\n2 Banheiros\n1 Vaga", {"1", "2", "3"}),
        ("Aula de 30 min: R$ 50\nAula de 45 min: R$ 80", {"30", "45", "50", "80"}),
        ("30-minute lessons: $5\n45-minute lessons: $8", {"30", "45", "5", "8"}),
        ("Cláusula 3, 5 dias após o pagamento.", {"5"}),
        ("No telefone, tecle:\n1. Vendas\n2. Suporte", {"1", "2"}),
        ("1. Vendas\n2. Suporte\n9. Cancelamento", {"1", "2", "9"}),
        ("24 - Véspera de Natal\n25 - Natal", {"24", "25"}),
        ("Abril\n21 - Tiradentes\n\nSetembro\n7 - Independência do Brasil", {"21", "7"}),
        ("## Novembro de 2027\n2 - Finados\n\n15 - República", {"2027", "2", "15"}),
        ("**July**\n4 - Independence Day", {"4"}),
        ("_Setembro_\n7 - Independência", {"7"}),
        ("Setembro\n7 - Independência\nNão abrimos.\n\n15 - Festa\nDe graça.", {"7", "15"}),
        ("Janeiro\n1 - feriado nacional\n2 - ponto facultativo", {"1", "2"}),
        ("December 24: closes at noon\nDecember 25: closed", {"24", "25"}),
        ("Leve 2: R$ 50,00\nLeve 3: R$ 70,00", {"2", "50", "3", "70"}),
        ("1 Hora\n2 Horas\n3 Horas", {"1", "2", "3"}),
        ("Plano\n1\nPro\n2\nMax\n3", {"1", "2", "3"}),
        ("Pacote 10: R$ 5\nPacote 20: R$ 9", {"10", "20", "5", "9"}),
        ("Crianças\n2 - 5 anos: grátis\n6 - 9 anos: meia", {"2", "5", "6", "9"}),
        ("O plano tem 3 itens 10% mais baratos.", {"3", "10%"}),
        ("Item 10355", {"10355"}),
        ("3 GB\n4 GB\n5 GB", {"3", "4", "5"}),
        ("3,5 KG DE CARNE\nServe a família.", {"3.5"}),
        ("$3 Espresso\n$4 Latte", {"3", "4"}),
        ("Siga os itens 2, 3 dias antes.", {"3"}),
        ("A entrega leva todo dia\n10. Depois disso, não.", {"10"}),
        ("O frete custa R$\n15. Para a capital é grátis.", {"15"}),
        ("30 DIAS\nGarantia de devolução", {"30"}),
        ("Item 12, 50 em estoque", {"50"}),
        ("3 QUARTOS\n2 VAGAS", {"3", "2"}),
        ("2 Pediatria\nTérreo", {"2"}),
        ("1 casa tem piscina\ne churrasqueira\n2 casas têm vista", {"1", "2"}),
        ("Tamanhos\n38 - P\n40 - M\n42 - G", {"38", "40", "42"}),
        ("Plano\n1 \nPro\n2 \nMax\n3 ", {"1", "2", "3"}),
        ("1\nPlano Pro\nR$ 20\n2\nPlano Max", {"1", "20", "2"}),
        ("Quartos: 3. Banheiros: 2. Vagas: 1.", {"3", "2", "1"}),
        ("Day 1: castle\nDay 2: museums", {"1", "2"}),
        ("Sala 12: Dentista\nSala 14: Contador\nSala 15: Advogado", {"12"}),
        ("4.8 Google\n4.7 Booking", {"4.8", "4.7"}),
        ("| 1 | R$ 50 |\n| 2 | R$ 90 |\n| 3 | R$ 120 |", {"1", "50", "2", "90", "3", "120"}),
        ("3: R$ 120\n4: R$ 150", {"3", "120", "4", "150"}),
        ("31 DECEMBER\nOffice closed all day", {"31"}),
        ("6 - Gavetas\n4 - Portas\n2 - Prateleiras", {"6", "4", "2"}),
        ("Item 4530 – Pendente de cobre", {"4530"}),
        ("Passo 2 de 3 dias", {"3"}),
        ("Van com ar, cap. 15 passageiros", {"15"}),
        ("A state of the art. 3 floors of equipment", {"3"}),
        ("CURSO\n12 PARCELAS SEM JUROS\nno cartão", {"12"}),
        ("10 UNIDADES DISPONÍVEIS\nno centro", {"10"}),
        ("AGENDA\n12 MAI\nPalestra\n14 MAI\nFeira", {"12", "14"}),
        ("Hóspedes | Quarto\n--- | ---\n1 | Duplo\n2 | Casal\n3 | Triplo", {"1", "2", "3"}),
        ("Chat on our support page 24/7.", {"24", "7"}),
        ("Siga os itens 2, 3x sem juros.", {"3"}),
        ("| 1 | Vendas |\n| 2 | Suporte |\n| 3 | Caixa |", {"1", "2", "3"}),
    ],
)
def test_numbers_that_stay_facts(text, facts):
    assert read_source(text).facts == facts


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("página 3 de 10", {"3", "10"}),
        ("cláusulas 3, 4 e 5", {"3", "4", "5"}),
        ("cláusula 3 e 4 lojas", {"3"}),
        ("3.1 Prazo\n4 MULTA\n4.1 Valor", {"3.1", "4", "4.1"}),
        ("3.1.2 Multa", {"3.1", "2"}),
        ("Art. 3º e § 2º", {"3", "2"}),
        (
            "1. Vendas pelo site e pelo telefone\n2. Suporte\n"
            "9. Cancelamento dos planos e dos serviços que o cliente contratou",
            {"1", "2", "9"},
        ),
        ("1. Vendas\n\n3. Cancelamento", {"1", "3"}),
        ("2 - Entrega\n\n3 - Troca", {"2", "3"}),
        ("3. Parcelamos sem juros.\n4. O frete é grátis.", {"3", "4"}),
        ("3 - A entrega é feita por transportadora, de segunda a sexta, no endereço do pedido.\n"
         "4 - A troca é grátis.", {"3", "4"}),
        ("4.1 Prazo\n5.1 Multa", {"4.1", "5.1"}),
        ("3.1 prazo\n3.2 multa", {"3.1", "3.2"}),
        ("1 | peça\n2 | pague\n3 | espere", {"1", "2", "3"}),
        ("1. Pix\n2. Boleto\n1. Site\n2. Loja", {"1", "2"}),
        ("Etapa 3.2: pague", {"3.2"}),
        ("cláusulas 3 e 4 lojas", {"3"}),
        ("cláusula n. 3", {"3"}),
        ("cláusula n.º 3", {"3"}),
        ("cláusula nº 3", {"3"}),
        ("3 | Pix\nAceito.\n4 | Troca\nGrátis.", {"3", "4"}),
        ("2 - Horário: abrimos todo dia.", {"2"}),
        ("1 R$ 900", set()),
        ("1 - R$ 900\n2 - R$ 450\n3 - R$ 300", set()),
        ("**1** Pedidos no site\ne nas lojas.\n**2** Pagamento", {"1", "2"}),
    ],
)
def test_numbers_of_parts(text, parts):
    source = read_source(text)
    assert source.parts == parts
    assert not source.facts & parts


@pytest.mark.parametrize(
    ("text", "claim", "numbers"),
    [
        ("Cláusula 3 - Entrega", "São 3 cláusulas.", []),
        ("Cláusula 3 - Entrega. Há 2 cláusulas sobre isso.", "São 3 cláusulas.", ["3"]),
        ("Requisitos:\n1. RG\n2. CPF", "São 2 requisitos.", []),
        ("Requisitos:\n1. RG\n2. CPF", "São 1 requisitos.", ["1"]),
        ("Cada aluno leva:\n1. RG\n2. CPF", "São 2 alunos.", ["2"]),
        ("Cada aluno leva:\n1. RG\n2. CPF", "O aluno 2 chega antes.", ["2"]),
        ("Lanches\n1 - Salada\n2 - Tudo", "O lanche 2 chega antes.", []),
        ("Regra 1: peça.\nRegra 2: pague.", "veja a regra 2", []),
        ("Regra 1: peça.\nRegra 2: pague.", "veja o prazo 2", ["2"]),
        ("Lanches\n1 - Salada\n2 - Tudo", "Os lanches 1 e 2 são novos.", []),
        ("Lanches\n1 - Salada\n2 - Tudo", "São 2 lanches.", []),
        ("Lanches da casa. Peça já\n1 - Salada\n2 - Tudo", "São 2 lanches.", ["2"]),
        ("Os lanches: 1. Salada. 2. Tudo.", "São 2 lanches.", []),
        ("Prazos em dias\n1 - Pac\n2 - Sedex", "São 2 dias.", ["2"]),
        ("2. Lanches\n3. Bebidas", "São 3 regras e 3 lanches.", ["3"]),
        ("# Planos\n\n## 1. Básico\nSó site.\n\n## 2. Pro\nTudo.", "São 2 planos.", []),
        ("Quantos ingressos?\n8. Para grupos, escreva.", "Até 8 ingressos.", ["8"]),
        ("Ramal 21: Caixa\nRamal 22: Exames", "Ramal dos exames: 22.", []),
        ("Viagem 1: Rio\nViagem 2: Recife", "São 2 viagens.", []),
        ("Nível 1: leitura\nNível 2: redação", "São 2 níveis.", []),
        ("Sessão 1: sala azul\nSessão 2: sala verde", "São 2 sessões.", []),
        ("Professor 1: Ana\nProfessor 2: Davi", "São 2 professores.", []),
        ("Parcela 1: R$ 200\nParcela 2: R$ 200", "A parcela 2 vence em 10/2.", ["10", "2"]),
        ("1 - Recepção\n2 - Pediatria", "Pediatrics is on the 2nd floor.", []),
        ("A lavanderia é no 1º andar.\n\n1. Aulas\n2. Festas", "é no 2º andar", ["2"]),
        ("A sala 7 é no térreo.\n\n1. Aulas\n2. Festas", "é na sala 2", ["2"]),
        ("1. Aulas\n2. Festas", "é na sala 2", []),
        ("Lanches, sucos e mais\n1 - Salada\n2 - Tudo", "O lanche 2 chega antes.", ["2"]),
        ("Sabor do dia\n1 - Uva\n2 - Kiwi", "O sabor 2 chega antes.", []),
        ("5.1 - Login\n5.2 - Modo escuro", "a versão 5.1 tem login", []),
        ("5.1 - Login\n5.2 - Modo escuro", "a versão 5.2 tem login", []),
        ("5.1 Login\nCom senha.\n5.2 Modo escuro", "a versão 5.2 tem login", ["5.2"]),
        ("Item 12 do contrato", "São 12 pessoas.", ["12"]),
        ("Cláusula 2 - Aulas", "é na sala 2", ["2"]),
        ("1. Aulas\nNa recepção.\n\n2. Salas\nAs salas são azuis.", "é na sala 2", ["2"]),
        ("1 JORNADA\nDe dia.\n2 FÉRIAS\nNo verão.", "São 2 seções.", []),
        ("1 JORNADA\nDe dia.\n2 FÉRIAS\nNo verão.", "São 1 seções.", ["1"]),
        ("2 VAGAS\nCOBERTAS", "São 2 vagas.", []),
        ("2 VAGAS\nCOBERTAS", "São 2 dias.", ["2"]),
        ("## 2 Vagas\nCobertas", "São 2 vagas.", []),
        ("Salão, cap. 12", "Cabem 12 pessoas.", []),
        ("Salão, cap. 12", "São 12 dias.", ["12"]),
        ("Aceitamos:\n1. Pix\n2. Boleto", "São 2 formas de pagar.", []),
        ("1. Pix\nSem taxa.\n\n2. Boleto\nCom taxa.", "São 2 formas de pagar.", ["2"]),
        ("Nossos planos:\n1. Pro\n2. Max", "o plano 2 tem tudo", []),
        ("O que o plano inclui:\n1. Site\n2. Chat", "o plano 2 tem tudo", ["2"]),
        ("CLÁUSULA 5 - FORO\nVer a cláusula 3.", "São 3 cláusulas.", ["3"]),
        ("CLÁUSULA 5 - FORO\nVer a cláusula 3.", "São 5 cláusulas.", []),
    ],
)
def test_what_a_number_may_stand_for(text, claim, numbers):
    assert numbers_to_check(claim, [read_source(text)]) == numbers


@pytest.mark.parametrize("text", [*TERMS.values(), RULES, PARTS])
def test_facts_and_parts_are_numbers_of_the_text(text):
    text = text.format(x=RIGHT)
    source = read_source(text)
    assert source.facts | source.parts <= set(extract_numbers(text))


def test_text_without_the_numbers_of_its_parts():
    source = read_source("**3. Entrega** em 5 dias.\n\nCláusula 4 - Troca em 30 dias.")
    assert source.facts == {"5", "30"}
    assert source.parts == {"3", "4"}
    assert source.text == "- **Entrega** em 5 dias.\n\nCláusula  - Troca em 30 dias."


def test_part_that_is_cited_twice_over_is_cut_once():
    source = read_source("Veja o artigo 3º parágrafo único. São 5 dias.")
    assert source.text == "Veja o artigo º parágrafo único. São 5 dias."


def test_evidence_still_shows_the_document_as_it_is():
    answer = ask(TERMS["dot"].format(x=RIGHT), RIGHT)
    assert any("3. A entrega padrão" in scored.chunk.text for scored in answer.retrieved)


@pytest.mark.parametrize("piece", ["1) a 2) b ", "3. A entrega leva 5 dias. ", "cláusulas 3, 4, "])
def test_long_text_takes_linear_time(piece):
    text = piece * (80_000 // len(piece))
    start = time.perf_counter()
    numbers_to_check(text, [read_source(text)])
    assert time.perf_counter() - start < 20
