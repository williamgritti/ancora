import time

import pytest

from ancora.questions import topic_share, topic_words

SHORT = [
    "How long does {} take?",
    "how long do {} take",
    "How long will {} take?",
    "How long is {} going to take?",
    "How long does {} last?",
    "How long does it take for {} to arrive?",
    "How long does {} take on average?",
    "How long does {} take right now pls?",
    "How long until I get {}?",
    "How long before I get {}?",
    "how long till i get {}",
    "When is there any {}?",
    "How long should I wait for {}?",
    "How much time does {} take?",
    "How many days does {} take?",
    "How many business days does {} take?",
    "How much does {} cost?",
    "What's the cost of {}?",
    "What’s the price of {}?",
    "What time is {}?",
    "When can I expect {}?",
    "What about {}?",
    "Hi, how long does {} usually take?",
    "Good morning! Quick question: how long does {} take?",
    "Ok, so roughly how long does {} take?",
    "Excuse me, could you please tell me how long {} takes?",
    "I need to know how long {} takes, thanks",
]


@pytest.mark.parametrize("question", SHORT)
def test_only_the_topic_is_left(question):
    assert topic_words(question.format("express delivery")) == ["express", "delivery"]


@pytest.mark.parametrize(
    ("question", "words"),
    [
        # Words that ask in one place can be the topic in another.
        ("Good morning! What time does the good bakery open?", "good bakery open"),
        ("How much was my last invoice?", "last invoice"),
        ("How long does the May course take?", "may course"),
        ("How long may I keep the book?", "keep book"),
        ("Do you have what I need in size M or S?", "size m s"),
        ("How long does a vitamin D test take?", "vitamin d test"),
        # Dropped elsewhere as words of other languages, or as too common.
        ("How long does a new SIM take?", "new sim"),
        ("What is the latest OS update?", "latest os update"),
        ("What time is check-in?", "checkin"),
        ("Why can't I log in?", "login"),
        # Nothing in particular.
        ("How much is it?", ""),
        ("How long will it take?", ""),
        # Nothing that shows that it is English.
        ("Is there any parking?", ""),
        ("Me cobram a entrega?", ""),
        ("Quanto tempo leva a entrega? Só 5 dias?", ""),
        ("¿Me dan la talla S o M?", ""),
        ("Inclui know-how?", ""),
        ("Inclui know how de gestão?", ""),
        ("Vende Can-Am?", ""),
        ("Passa Doctor Who?", ""),
        ("", ""),
    ],
)
def test_topic_words(question, words):
    assert topic_words(question) == words.split()


@pytest.mark.parametrize(
    ("one", "many"),
    [
        ("repair", "repairs"),
        ("exchange", "exchanges"),
        ("hoodie", "hoodies"),
        ("box", "boxes"),
        ("video", "videos"),
        ("lens", "lenses"),
        ("watch", "watches"),
        ("delivery", "deliveries"),
        ("tray", "trays"),
    ],
)
def test_a_regular_plural_is_the_same_topic(one, many):
    assert topic_share(f"How long does a {one} take?", f"The {many} take 4 days.") == 1
    assert topic_share(f"How long do {many} take?", f"A {one} takes 4 days.") == 1


@pytest.mark.parametrize(
    ("one", "other"), [("car", "care"), ("plan", "plane"), ("tub", "tube")]
)
def test_similar_words_are_not_the_same_topic(one, other):
    assert topic_share(f"How long does the {one} take?", f"The {other} takes 4 days.") == 0
    assert topic_share(f"How long does the {other} take?", f"The {one} takes 4 days.") == 0


@pytest.mark.parametrize(
    ("question", "answer", "share"),
    [
        ("How long does express delivery take?", "Standard delivery takes 5 days.", 0),
        ("How long does express delivery to Norway take?", "Express delivery takes 2 days.", 2 / 3),
        ("How long does the A2 course take?", "The A2 course takes 10 weeks.", 1),
        ("How long does the A2 course take?", "The B1 course takes 14 weeks.", 0),
        ("How long does the iPhone 13 screen repair take?", "iPhone 15 screen repair: 2 days.", 0),
        ("How long does check-in take?", "Check-out is until 11 am.", 0),
        ("How long does check-in take?", "You can check in within 5 minutes.", 1),
    ],
)
def test_a_sibling_is_not_the_topic(question, answer, share):
    assert topic_share(question, answer) == pytest.approx(share)


@pytest.mark.parametrize(
    "answer",
    [
        "A repair takes 3 weeks.",
        "A repair takes a week and costs 80 dollars.",
        "A repair takes 2 hrs.",
        "A repair takes 30 seconds.",
        "A repair takes 30min.",
        "Repairs are ready at 5 p.m.",
        "A repair is done overnight.",
        "Repairs are ready on Mondays.",
        "Repairs are ready at 5pm.",
        "Repairs are instant.",
    ],
)
def test_how_long_needs_a_time(answer):
    assert topic_share("How long does a repair take?", answer) == 1
    only_a_time = "cost" not in answer
    assert topic_share("How much does a repair cost?", answer) == (0 if only_a_time else 1)


@pytest.mark.parametrize(
    "answer",
    [
        "A repair costs 80.",
        "A repair: $80.",
        "We charge 80 USD for a repair.",
        "A repair is 5 dollars per month.",
        "A repair is €5 a month.",
        "A repair is £5/month.",
        "A repair is 5 USD a month.",
        "A repair is 5.99.",
        "There is no charge for a repair.",
        "Repairs are free.",
    ],
)
def test_how_much_needs_a_price(answer):
    assert topic_share("How much does a repair cost?", answer) == 1
    assert topic_share("How long does a repair take?", answer) == 0


@pytest.mark.parametrize(
    "answer",
    [
        "A repair of a second-hand phone.",
        "A repair needs a min. order.",
        "We collect repairs twice a day.",
        "Our repairs are worry-free.",
        "A repair of the screen is not included.",
    ],
)
def test_neither_a_time_nor_a_price(answer):
    assert topic_share("How long does a repair take?", answer) == 0
    assert topic_share("How much does a repair cost?", answer) == 0


def test_a_number_and_its_unit_can_be_written_together():
    for asked, said in (("10kg", "10 kg"), ("10 kg", "10kg")):
        question = f"How much does the {asked} bag cost?"
        assert topic_share(question, f"The {said} bag is 30 dollars.") == 1
        assert topic_share(question, "The 5 kg bag is 20 dollars.") == 0


def test_another_form_of_a_verb_is_the_same_topic():
    question = "How long do I have to return a hoodie?"
    assert topic_share(question, "A hoodie can be returned for 30 days.") == 1


def test_how_much_of_something_is_not_a_price():
    assert topic_share("How much notice do you need?", "We need 24 hours of notice.") == 1


@pytest.mark.parametrize(
    "unit", ["how many business ", "last ", "last!", "5 dollars a ", "check ", "a", "1", "'s", "/ "]
)
def test_repetition_takes_linear_time(unit):
    started = time.perf_counter()
    topic_share("How long does " + unit * 20_000, unit * 20_000)
    assert time.perf_counter() - started < 2
