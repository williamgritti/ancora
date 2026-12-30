"""A greeting used to exempt its whole sentence from checking, so
"Olá, o prazo é de 3 dias" reached the customer unverified."""

import time

import pytest

from ancora.chunking import chunk_documents
from ancora.courtesy import claim_text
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


def test_zero_minimum_tokens_still_skips_greetings(evidence):
    checker = GroundingChecker(min_content_tokens=0)
    checks = checker.check_answer("Olá! O prazo de entrega é de 5 dias úteis.", evidence)
    assert [c.supported for c in checks] == [True]


@pytest.mark.parametrize("unit", ["olá ", "obrigado, ", "obrigado e ", "a, ", "? ", "😊", "* "])
def test_repetition_does_not_stall_the_gate(unit):
    started = time.perf_counter()
    claim_text(unit * 20_000 + "certo?")
    assert time.perf_counter() - started < 2
