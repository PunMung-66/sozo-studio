import json

import pytest

from sozo.config import ROOT, SozoError, read_yaml
from sozo.vocab import Vocab

V = Vocab(read_yaml(ROOT / "configs/vocab.yaml"))


def prompts():
    for name in ("test_set", "holdout_set"):
        yield from json.loads((ROOT / f"configs/eval/{name}.json").read_text())


def test_every_prompt_follows_the_vocabulary():
    for p in prompts():
        for a in p["attributes"]:
            assert V.check_attribute(p["furniture"], a) is None, p["prompt_id"]


def test_tag_prompts_read_back_to_their_attributes():
    for p in prompts():
        if p["format"] == "tag" and p["length"] != "short":
            attrs, warnings = V.parse(p["furniture"], p["prompt"])
            assert (attrs, warnings) == (p["attributes"], []), p["prompt_id"]
            assert V.caption(p["furniture"], attrs) == p["prompt"]


def test_holdout_does_not_repeat_test():
    a = {p["prompt"] for p in prompts() if not p["prompt_id"].startswith("h_")}
    b = {p["prompt"] for p in prompts() if p["prompt_id"].startswith("h_")}
    assert not a & b


@pytest.mark.parametrize("text,word", [
    ("nightstand, dark wood body, gold metal handles", None),
    ("nightstand, pink body", "pink"),
    ("nightstand, white dark wood body", "does not go with"),
    ("bed, white body", "first word"),
    ("nightstand, white wheels", "wheels"),
    ("nightstand", "No part has"),
    ("nightstand, white body, black body", "twice"),
    ("", "no caption yet"),
])
def test_caption_warnings(text, word):
    warnings = V.parse("nightstand", text)[1]
    assert not warnings if word is None else any(word in w for w in warnings)


def test_questions_ask_about_optional_parts_first():
    q = V.questions("nightstand", [{"part": "body", "color": None, "material": "dark wood"},
                                   {"part": "legs", "color": "black", "material": "metal"}])
    assert [(x["text"], x["depends_on"]) for x in q] == [
        ("Is there a nightstand in the image?", []), ("Is the nightstand body made of dark wood?", [1]),
        ("Does the nightstand have legs?", [1]), ("Are the nightstand legs black?", [3]),
        ("Are the nightstand legs made of metal?", [3])]


def test_unknown_furniture():
    with pytest.raises(SozoError):
        V.parts("piano")
