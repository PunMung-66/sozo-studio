import json

import pytest

from sozo.config import SozoError
from sozo.dataset import Dataset
from sozo.testsets import TestSets, check_questions, fingerprint, plan

Q = [{"id": 1, "text": "Is there a table?", "depends_on": []}, {"id": 2, "text": "Does it have legs?", "depends_on": [1]},
     {"id": 5, "text": "Are the legs black?", "depends_on": [2]}]


@pytest.fixture
def sets(ws):
    return TestSets(ws)


def test_make_rename_copy_delete(sets):
    t = sets.create("test glam")
    sets.add(t["key"], ["0006"])
    assert sets.rename(t["key"], "glam rooms")["key"] == "test-glam"
    assert sets.copy(t["key"], "glam 2")["images"] == sets.get(t["key"])["images"]
    for bad in ("", "test glam", "!!!"):
        with pytest.raises(SozoError):
            sets.create(bad)
    with pytest.raises(SozoError):
        sets.rename(t["key"], "Test Demo")
    sets.delete(t["key"])
    assert [t["name"] for t in sets.all()] == ["test demo", "glam 2"]


def test_only_approved_images_from_test_folders(ws, sets):
    with pytest.raises(SozoError, match="not in a test folder"):
        sets.add("test-demo", ["0001"])
    Dataset(ws).set_caption("0007", "sofa, orange fabric body")
    t = sets.create("more")
    with pytest.raises(SozoError, match="not approved"):
        sets.add(t["key"], ["0006", "0007"])
    assert sets.get(t["key"])["images"] == []       # all or nothing


def test_holdout_never_shares_images_with_a_test(sets):
    t = sets.create("holdout demo", "holdout")
    with pytest.raises(SozoError, match="both a test and a holdout"):
        sets.add(t["key"], ["0006"])


def test_questions_can_be_edited_and_made_again(sets):
    made = sets.entry("test-demo", "0006")["questions"]
    assert made[0]["text"] == "Is there a coffee table in the image?" and made[1]["depends_on"] == [1]
    assert sets.set_questions("test-demo", "0006", Q)["questions"][2] == {"id": 5, "text": "Are the legs black?", "type": "other", "part": None,
                                                                        "value": None, "depends_on": [2]}
    assert sets.set_questions("test-demo", "0006", None)["questions"] == made


@pytest.mark.parametrize("bad", [[], "x", ["x"], [{"id": 1, "text": ""}], [{"id": 1, "text": "a", "depends_on": [1]}], [{"id": 1, "text": "a", "depends_on": [2]}, {"id": 2, "text": "b"}],
                                 [{"id": 1, "text": "a"}, {"id": 1, "text": "b"}], [{"text": "a"}], [{"id": 1, "text": "a", "depends_on": 3}],
                                 [{"id": True, "text": "a"}], [{"id": 1, "text": "a"}, {"id": 2, "text": "b", "depends_on": [[1]]}]])
def test_bad_questions(bad):
    with pytest.raises(SozoError):
        check_questions(bad)


def test_json_out_and_in(sets):
    text = sets.to_json("test-demo")
    before = sets.get("test-demo")["images"]
    assert sets.load_json("test-demo", text)["images"] == before
    data = json.loads(text)
    data["images"] = [{"image": "0006", "questions": Q}, {"image": "0007"}]
    t = sets.load_json("test-demo", json.dumps(data))
    assert t["images"][0]["questions"][1]["depends_on"] == [1] and t["images"][1] == before[1]
    for bad in ("", "[]", "{}", '{"images": [1]}', '{"images": [{"image": "0001"}]}', '{"images": [{"image": "9999"}]}',
                '{"images": [{"image": "0006"}, {"image": "0006"}]}'):
        with pytest.raises(SozoError):
            sets.load_json("test-demo", bad)
    assert sets.get("test-demo")["images"] == t["images"]


def test_a_new_id_keeps_the_test_set_and_the_test_code(ws):
    sets = TestSets(ws)
    before = plan(ws, "test-demo", "demo", [1], None)
    sets.ds.change_id("0006", "H")
    after = plan(ws, "test-demo", "demo", [1], None)
    assert sets.entry("test-demo", "H0001") and not sets.problems("test-demo")[0]
    assert "H0001_s1" in [t["id"] for t in after] and [t["image"] for t in after] == [t["image"] for t in before]
    assert fingerprint(ws, after) == fingerprint(ws, before)
