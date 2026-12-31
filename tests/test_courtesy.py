"""A greeting used to exempt its whole sentence from checking, so
"Olá, o prazo é de 3 dias" reached the customer unverified."""

import time

import pytest

from ancora.chunking import chunk_documents
from ancora.courtesy import bare_yes, claim_text
from ancora.grounding import GroundingChecker, is_checkable_claim
from ancora.types import Document

FIGURE = "o prazo de entrega é de {} dias úteis"
POLICY = "oferecemos garantia vitalícia em todos os produtos"

WRAPPERS = [
    "{}",
    "Olá, {}",
    "Olá Maria, {}",
    "Olá, MARIA SILVA, {}",
    "Oi Maria da Silva {}",
    "Boa tarde, Sr. João, tudo bem? 😊 {}",
    "Olá! 😊 {}",
    "Olá! **{}**",
    "Olá, tenha um ótimo dia 😊 {}",
    "Olá, seja bem-vindo à nossa loja! {}",
    "Obrigado pelo contato, {}",
    "Obrigado pelo contato 😊 {}",
    "**Obrigado pelo contato** {}",
    "Obrigado pelo contato e saiba que {}",
    "Obrigada por aguardar: {}",
    "Thanks for asking — {}",
    "You're welcome, {}",
    "Um momento, por favor, {}",
    "Vou verificar - {}",
    "{}, certo?",
    "{} - certo?",
    "{} (certo?)",
    "{} né?",
    "{} ok?",
    "{}, certo, Maria?",
    "{}, tá bom? 😊",
    "{} tá bom?",
    "{}, **certo**?",
    "{}, posso ajudar em algo mais?",
    "{}, quer que eu finalize o pedido?",
    "{}, posso gerar o link ou prefere pensar mais?",
    "{}, boleto ou pix?",
    "Gostaria de informar que {}, tudo bem?",
    "Para o seu pedido, {}, quer que eu finalize?",
    "Do note that {}, okay?",
    "{} 😊 Posso ajudar em algo mais?",
    "{}! 😊 Quer fechar o pedido?",
    "{}, tenha um ótimo dia!",
    "Olá, {}, ok?",
]


@pytest.fixture(scope="module")
def evidence():
    return chunk_documents(
        [
            Document(id="entregas", text="O prazo de entrega padrão é de 5 dias úteis."),
            Document(id="pagamentos", text="O estorno cai em até 3 dias. Bom dia a todos."),
        ]
    )


@pytest.mark.parametrize("wrapper", WRAPPERS)
class TestCourtesyDoesNotHideClaims:
    def test_wrong_figure_is_caught(self, evidence, wrapper):
        checks = GroundingChecker().check_answer(wrapper.format(FIGURE.format(3)), evidence)
        assert [c.unsupported_numbers for c in checks if not c.supported] == [("3",)]

    def test_right_figure_still_passes(self, evidence, wrapper):
        checks = GroundingChecker().check_answer(wrapper.format(FIGURE.format(5)), evidence)
        assert [c.supported for c in checks] == [True]

    def test_invented_policy_is_caught(self, evidence, wrapper):
        checks = GroundingChecker().check_answer(wrapper.format(POLICY), evidence)
        assert [c.supported for c in checks] == [False]


@pytest.mark.parametrize(
    "sentence, claim",
    [
        ("Olá, Maria, O Prazo é de 5 dias, certo?", "O Prazo é de 5 dias"),
        ("**Prazo:** 5 dias úteis.", "**Prazo:** 5 dias úteis."),
        # A run-on: "é" is not the conjunction "e".
        ("Obrigado pelo contato o prazo é de 3 dias.", "o prazo é de 3 dias."),
        ("O valor é R$ 1.500 certo?", "O valor é R$ 1.500"),
        ("Entregamos sim, e em 3 dias úteis tá bom?", "Entregamos sim, e em 3 dias úteis"),
        # Capitals after a full stop, an emoji or a comma do not make a name.
        ("Olá! 😊 Aceitamos American Express!", "Aceitamos American Express!"),
        ("Olá, Aceitamos Bitcoin.", "Aceitamos Bitcoin."),
        ("Olá, Frete grátis!", "Frete grátis!"),
        ("Claro, Visa e Mastercard!", "Visa e Mastercard!"),
        ("PERFEITO, ACEITAMOS BITCOIN!", "ACEITAMOS BITCOIN!"),
        ("Olá! 😊 Garantia Vitalícia e Reembolso!", "Garantia Vitalícia e Reembolso!"),
        # Courtesy must fill its clause.
        ("Com certeza entregamos em 3 dias.", "Com certeza entregamos em 3 dias."),
        ("Ok o prazo é de 3 dias úteis.", "Ok o prazo é de 3 dias úteis."),
        ("Bem-vindo ao frete grátis vitalício!", "frete grátis vitalício!"),
        ("Aqui é a loja do cashback vitalício.", "cashback vitalício."),
        ("Obrigado pelo contato e o frete é grátis.", "o frete é grátis."),
        ("Obrigado pelo contato.A garantia é vitalícia.", "A garantia é vitalícia."),
        (
            "Chega em 5 dias, posso ajudar com entrega em 3 dias.",
            "Chega em 5 dias, posso ajudar com entrega em 3 dias.",
        ),
        (
            "Chega em 5 dias, obrigado e a garantia é vitalícia.",
            "Chega em 5 dias, obrigado e a garantia é vitalícia.",
        ),
        (
            "Chega em 5 dias, vou verificar se chega em 3 dias.",
            "Chega em 5 dias, vou verificar se chega em 3 dias.",
        ),
        # These only look like courtesy.
        ("Thankfully every product has a warranty.", "Thankfully every product has a warranty."),
        ("Thanks to our warranty, returns are free.", "Thanks to our warranty, returns are free."),
        ("De nada adianta pedir reembolso.", "adianta pedir reembolso."),
        # These only look like questions.
        ("Do Sul para o Norte são 4 dias, quer fechar?", "Do Sul para o Norte são 4 dias"),
        ("Quer dizer, a garantia é vitalícia, certo?", "Quer dizer, a garantia é vitalícia"),
        ("Garantia Vitalícia, certo?", "Garantia Vitalícia"),
        ("Garantia vitalícia, quer pix ou boleto?", "Garantia vitalícia"),
        ("Para qualquer compra damos brinde, quer?", "Para qualquer compra damos brinde"),
        ("Você pode nos devolver em 60 dias, ok?", "Você pode nos devolver em 60 dias"),
        ("Podemos enviar um técnico, quer agendar?", "Podemos enviar um técnico"),
        ("Se cancelar no dia devolvemos tudo, tá?", "Se cancelar no dia devolvemos tudo"),
        ("Depois do almoço a entrada é livre, viu?", "Depois do almoço a entrada é livre"),
        ("A garantia cobre qualquer dano viu?", "A garantia cobre qualquer dano"),
        ("Você pode mandar o produto usado, ok?", "Você pode mandar o produto usado"),
        ("If you cancel early we charge a fee, okay?", "If you cancel early we charge a fee"),
        (
            "Gostaria de te informar que a garantia é vitalícia, tudo bem?",
            "Gostaria de te informar que a garantia é vitalícia",
        ),
        ("Buscamos na sua casa, OK?", "Buscamos na sua casa"),
        ("Pode nos enviar o produto usado, tá?", "Pode nos enviar o produto usado"),
        ("Quantas vezes quiser, sem custo, viu?", "Quantas vezes quiser, sem custo"),
        ("Quanto mais compra, mais ganha, viu?", "Quanto mais compra, mais ganha"),
        ("Quantas vezes quiser sem custo, quer agendar?", "Quantas vezes quiser sem custo"),
        ("O que você comprar tem troca, tá?", "O que você comprar tem troca"),
        ("Should you cancel, we refund it all, ok?", "Should you cancel, we refund it all"),
        ("O frete sai grátis pra você tá?", "O frete sai grátis pra você"),
        ("A troca é sem custo certo, Maria?", "A troca é sem custo"),
        ("Garantia Vitalícia, quer contratar?", "Garantia Vitalícia"),
        ("Should you cancel, we refund it all, shall I?", "Should you cancel, we refund it all"),
        ("Olá, FRETE RÁPIDO!", "FRETE RÁPIDO!"),
        ("Olá, SUA CONSULTA FOI REMARCADA!", "SUA CONSULTA FOI REMARCADA!"),
        # An option is offered; a price is stated.
        ("R$ 9,90, à vista ou em 2x?", "R$ 9,90"),
        ("Prazo 3 dias, 1 ou 2 itens?", "Prazo 3 dias"),
        ("Total 99, pix ou cartão?", "Total 99"),
        ("Frete grátis, pix ou cartão?", "Frete grátis"),
        ("Frete: R$ 19,90, PIX ou cartão?", "Frete: R$ 19,90"),
        # A label is not a name.
        ("Olá, Prazo: 3 dias úteis.", "Prazo: 3 dias úteis."),
        ("Perfeito, **Prazo:** 3 dias úteis.", "Prazo:** 3 dias úteis."),
        # A deadline or a limit is not an order number.
        ("O prazo do pedido é 3 dias úteis certo?", "O prazo do pedido é 3 dias úteis"),
        ("Obrigado pelo contato o prazo do pedido é 3 dias.", "o prazo do pedido é 3 dias."),
        ("O frete do pedido é 15 reais certo?", "O frete do pedido é 15 reais"),
        ("Obrigado pelo contato trocamos até 8 produtos.", "trocamos até 8 produtos."),
        ("Trocamos até 8 produtos por pedido certo?", "Trocamos até 8 produtos por pedido"),
        # A condition with a figure, or with its consequence, is a statement.
        ("Se vier com defeito, a troca é grátis, ok?", "Se vier com defeito, a troca é grátis"),
        ("Para o Norte são 3 dias, quer fechar?", "Para o Norte são 3 dias"),
        ("Se passar de R$ 99 é grátis, quer fechar?", "Se passar de R$ 99 é grátis"),
        ("Acima de R$ 99 é grátis, quer fechar?", "Acima de R$ 99 é grátis"),
        ("Se passar de R$ 99, o frete é grátis, ok?", "Se passar de R$ 99, o frete é grátis"),
    ],
)
def test_only_the_courtesy_is_removed(sentence, claim):
    assert claim_text(sentence) == claim


@pytest.mark.parametrize(
    "text",
    [
        "",
        "😊",
        "Olá!",
        "Olá, Maria Silva!",
        "Olá, dona Maria e João!",
        "Olá, como posso ajudar? 😊",
        "Olá! 😊 Sou a Bia, assistente virtual da loja.",
        "Olá, seja bem-vindo à Casa do Tênis 😊",
        "Olá, agradecemos o seu contato!",
        "Olá, seja bem-vindo(a) ao atendimento da Loja Azul!",
        "Hi there, this is Max from customer support.",
        "Welcome to Acme Store!",
        "Oi, desculpe a demora!",
        "Tudo ótimo por aqui, e com você?",
        "Perfeito, Maria, posso ajudar em algo mais?",
        "Além disso, posso ajudar em algo mais?",
        "Sinto muito pelo transtorno, quer que eu verifique?",
        "Hi there!",
        "Hello, thanks for reaching out!",
        "Hi Emma, I'm sorry to hear that!",
        "Obrigado pelo contato, qualquer dúvida é só chamar!",
        "Thanks for your patience, and have a great day!",
        "Um momento, por favor.",
        "Vou verificar o pedido 4521 e já retorno.",
        "Vou verificar os 2 itens do pedido e da nota fiscal.",
        "Está tudo ok?",
        "Seu pedido chegou certo?",
        "Maria Silva, qual o número do seu pedido?",
        "Sr. Carlos Souza, qual o seu CEP?",
        "Você já fez a compra? 😊 Quer que eu calcule o frete?",
        "Ficou alguma dúvida, Maria?",
        "Me passa o seu CEP, por favor?",
        "Esse modelo você já viu?",
        "Is Tuesday morning ok?",
        "Terça de manhã seria ok?",
        "Dona Maria, quer que eu agende?",
        "Pode passar seu CPF, por gentileza?",
        "Pode me passar o seu CPF, tudo bem?",
        "Azul, preto ou branco?",
        "Yes, of course.",
        "Oi, querida!",
        "Obrigada, maria!",
        "Welcome to Acme, Jason!",
        "Boa noite, professora Cláudia!",
        "Poxa, que pena!",
        "Excelente escolha!",
        "Parabéns pela conclusão!",
        "Fica tranquila!",
        "Te esperamos!",
        "Olá, prof. Ana!",
        "Olá, doutora Ana!",
        "Bom dia, família Souza!",
        "Obrigada e bom dia pra você!",
        "Pode me informar o CEP no formato 00000-000, por favor?",
        "Sobre a troca do produto, qual o número do pedido?",
        "Tamanho 38, 39 ou 40?",
        "Você quer saber sobre 1) prazo, 2) frete ou 3) troca?",
        "Se o seu pedido atrasou, quer que eu verifique?",
        "Qual tamanho você quer, 38, 39 ou 40?",
        "Prefere pagar em 1x, 2x ou 3x?",
    ],
)
def test_pure_courtesy_and_questions_claim_nothing(text):
    assert not is_checkable_claim(text)


@pytest.mark.parametrize(
    "text",
    ["Parabéns pela aprovação!", "Parabéns pelo reembolso! 🎉", "Boa notícia!", "Great news!"],
)
def test_an_announcement_is_not_small_talk(text):
    assert is_checkable_claim(text)


@pytest.mark.parametrize(
    "answer",
    ["Claro, são 3! 😊", "Olá, são 3!", "Com certeza, é 3! Qualquer dúvida é só chamar."],
)
def test_a_short_wrong_figure_is_still_checked(evidence, answer):
    checks = GroundingChecker().check_answer(answer, evidence)
    assert [c.unsupported_numbers for c in checks] == [("3",)]


@pytest.mark.parametrize(
    "answer",
    [
        "Claro, sem problemas! 😊",
        "Claro que sim, fique tranquila! Qualquer dúvida é só chamar 😊",
        "Pode sim, sem problemas!",
        "Pode sim, fique tranquila!",
        "Claro, pode sim! Quer que eu cancele agora? 😊",
        "Claro, sem problemas! Quer que eu cancele agora?",
        "Claro, sem problemas! Obrigada pelo contato 😊",
        "Oi, tudo bem com você? Claro, sem problemas!",
        "Um momento, por favor. Claro, sem problemas!",
        "Quer cancelar? Claro, sem problemas!",
        "Claro, sem problemas! Precisa de mais ajuda?",
        "Olá! Aqui é a Bia. Claro, sem problemas! Tudo bem?",
        "Of course, no problem! Let me know if you need anything else.",
        "Claro, com certeza! Mais alguma coisa em que eu possa ajudar?",
        "Entregamos sim, com certeza!",
        "Claro, é gratuito! 😊",
        "Absolutely, no problem! Is there anything else I can help you with?",
    ],
)
def test_a_reply_that_only_says_yes_needs_a_source(evidence, answer):
    assert [c.supported for c in GroundingChecker().check_answer(answer, evidence)] == [False]


@pytest.mark.parametrize(
    "answer",
    [
        "Claro! Como posso ajudar?",
        "Claro, Maria! Um momento, por favor.",
        "Claro, sem problemas! Qual o número do pedido?",
        "Claro, sem problemas! Só um momento.",
        "Claro! Qual dia?",
        "Com certeza! Vou verificar.",
        "Olá, Maria! Tudo bem?",
    ],
)
def test_a_reply_that_has_not_answered_yet_claims_nothing(evidence, answer):
    assert GroundingChecker().check_answer(answer, evidence) == ()


@pytest.mark.parametrize("answer", ["Claro, é de graça!", "Fique tranquila, é grátis! 😊"])
def test_one_wrong_word_is_caught_beside_a_right_fact(evidence, answer):
    answer = f"O prazo de entrega é de 5 dias úteis. {answer}"
    checks = GroundingChecker().check_answer(answer, evidence)
    assert [c.supported for c in checks] == [True, False]


def test_one_word_in_the_source_does_not_license_a_yes():
    chunks = chunk_documents(
        [Document(id="consultas", text="Você pode remarcar com 24 horas de antecedência.")]
    )
    assert not GroundingChecker().check_answer("Claro, pode sim!", chunks)[0].supported


def test_a_yes_beside_a_fact_leaves_the_fact_to_decide(evidence):
    answer = "Claro, sem problemas! O prazo de entrega é de 5 dias úteis."
    assert [c.supported for c in GroundingChecker().check_answer(answer, evidence)] == [True]


@pytest.mark.parametrize("text", ["Quer o plano ①?", "Olá! Prefere a opção ②?"])
def test_a_symbol_that_counts_as_a_digit_does_not_hang(evidence, text):
    answer = f"O prazo de entrega é de 5 dias úteis. {text}"
    checks = GroundingChecker().check_answer(answer, evidence)
    assert checks[0].supported


def test_zero_minimum_tokens_still_skips_greetings(evidence):
    checker = GroundingChecker(min_content_tokens=0)
    checks = checker.check_answer("Olá! O prazo de entrega é de 5 dias úteis.", evidence)
    assert [c.supported for c in checks] == [True]


@pytest.mark.parametrize("unit", ["olá ", "obrigado, ", "obrigado e ", "a, ", "? ", "😊", "* "])
def test_repetition_does_not_stall_the_gate(unit):
    started = time.perf_counter()
    claim_text(unit * 20_000 + "certo?")
    bare_yes(unit * 20_000)
    assert time.perf_counter() - started < 2
