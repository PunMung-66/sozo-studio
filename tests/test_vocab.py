import json
from pathlib import Path

import pytest
import yaml

from sozo import wordlist
from sozo.config import ROOT, SozoError, Workspace, read_yaml
from sozo.dataset import Dataset
from sozo.qwen import allowed_words
from sozo.vocab import Vocab

HERE = Path(__file__).parent

V = Vocab(read_yaml(ROOT / "configs/vocab.yaml"))


def prompts():
    for name in ("test_set", "holdout_set"):
        yield from json.loads((HERE / f"old_prompts/{name}.json").read_text())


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


# ---------------------------------------------------- editing the list
def test_a_new_word_reaches_qwen_and_the_caption_check(ws):
    old = wordlist.read(ws)
    assert Vocab.load(ws).parse("bed", "bed, pink fabric bedding")[1]
    new = old.replace("colors: [white, beige,", "colors: [pink, white, beige,", 1).replace("fabric: [white,", "fabric: [pink, white,", 1)
    assert wordlist.check(ws, new)[1] == []
    wordlist.save(ws, new, old)
    assert not Vocab.load(ws).parse("bed", "bed, pink fabric bedding")[1]
    assert "'pink'" in allowed_words(Vocab.load(ws), "bed")
    with pytest.raises(SozoError, match="Someone else"):
        wordlist.save(ws, old, old)


def test_the_edit_goes_to_the_workspace_and_not_to_the_shipped_file(tmp_path):
    ws, shipped = Workspace(tmp_path), (ROOT / "configs/vocab.yaml").read_text(encoding="utf-8")
    wordlist.save(ws, shipped + "# mine\n", wordlist.read(ws))
    assert wordlist.read(ws).endswith("# mine\n") and (tmp_path / "vocab.yaml").exists()
    assert (ROOT / "configs/vocab.yaml").read_text(encoding="utf-8") == shipped == wordlist.original(ws)


@pytest.mark.parametrize("old,new,message", [
    ("colors: [white,", "colors: [White,", "White"),
    ("colors: [white,", "colors: [no,", "quotes"),
    ("metal: [white,", "metal: [silver,", "'silver' in materials > metal"),
    ("materials: [wicker, fabric, ceramic]", "materials: [wicker, glass]", "furniture > lamp > shade"),
    ("      main: true\n", "", "exactly one part"),
    ("optional: true", "option: true", "not a setting"),
    ("plural_parts:", "plural:", "plural_parts"),
    ("  lamp:", "  bed:", "twice"),
    ("colors: [white,", "colors: [[white,", "line"),
])
def test_mistakes_are_found_before_saving(ws, old, new, message):
    text = (ROOT / "configs/vocab.yaml").read_text(encoding="utf-8")
    assert old in text
    with pytest.raises(SozoError, match=message):
        wordlist.parse(text.replace(old, new, 1))


def test_names_in_use_cannot_be_removed_and_captions_that_stop_fitting_are_listed(ws):
    text, item = wordlist.read(ws), next(i for i in Dataset(ws).items() if i["caption"])
    raw = yaml.safe_load(text)
    for key, name in (("furniture", item["furniture"]), ("styles", item["style"])):
        less = {**raw, key: {k: v for k, v in raw[key].items() if k != name}}
        with pytest.raises(SozoError, match=f"'{name}'"):
            wordlist.check(ws, yaml.safe_dump(less))
    part = Vocab.load(ws).parse(item["furniture"], item["caption"])[0][0]["part"]
    raw["furniture"][item["furniture"]]["new " + part] = raw["furniture"][item["furniture"]].pop(part)
    raw["furniture"][item["furniture"]]["new " + part]["materials"] = []
    assert item["id"] in wordlist.check(ws, yaml.safe_dump(raw))[1]
