"""The pages open, and the question table and the JSON say the same thing"""

import pytest

from sozo.config import SozoError
from sozo.testsets import TestSets, check_questions
from sozo.ui.tab_tests import from_rows, to_rows


def test_the_question_table_keeps_what_it_does_not_show(ws):
    old = TestSets(ws).entry("test-demo", "0006")["questions"]
    assert check_questions(from_rows(to_rows(old), old)) == check_questions(old)
    rows = [[q[0], q[1], q[2]] for q in to_rows(old)]
    rows[1][1] = "Is the table top round?"
    new = from_rows([*rows, ["", "Is it nice?", " 1 "], [None, "", ""]], old)
    assert [q["id"] for q in new] == [1, 2, 3, 4] and new[3]["depends_on"] == [1]
    assert "value" not in new[1] and new[2]["value"] == old[2]["value"]        # an edited question is no longer about brown
    with pytest.raises(SozoError, match="Question 1"):
        from_rows([[1, "Is it a table?", "first"]], [])


def test_all_pages_can_be_built(ws):
    from sozo.ui.app import build

    assert build(ws).fns
