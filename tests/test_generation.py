"""The picture tools the worker uses before and after the model, and the wording of Qwen's main question"""

import numpy as np
import pytest
from PIL import Image

from sozo.images import box_mask
from sozo.qwen import Qwen
from sozo.worker.sozo_worker import put_back, zoom_box

SIZE = (1024, 1024)


@pytest.mark.parametrize("box, side", [((158, 389, 251, 543), 512), ((708, 724, 865, 920), 512), ((0, 385, 849, 1021), 1024), ((860, 10, 1020, 410), 800)])
def test_zoom_covers_the_box_and_stays_in_the_photo(box, side):
    x1, y1, x2, y2 = zoom_box(box_mask(SIZE, box), 2.0)
    assert x2 - x1 == y2 - y1 == side
    assert 0 <= x1 <= box[0] and 0 <= y1 <= box[1] and box[2] <= x2 <= 1024 and box[3] <= y2 <= 1024


def test_no_zoom_uses_the_whole_photo():
    assert zoom_box(box_mask(SIZE, (10, 10, 50, 50)), 0) == zoom_box(Image.new("L", SIZE), 2.0) == (0, 0, 1024, 1024)


def test_the_room_outside_the_mask_does_not_change():
    rng = np.random.default_rng(1)
    room = Image.fromarray(rng.integers(0, 256, (1024, 1024, 3), "uint8"))
    mask, new = box_mask(SIZE, (300, 300, 500, 600)), Image.new("RGB", SIZE, "red")
    part = zoom_box(mask, 2.0)
    out, inside = np.asarray(put_back(room, mask, new, part, True)), np.asarray(mask) > 0
    assert (out[~inside] == np.asarray(room)[~inside]).all()
    assert (out[320:580, 320:480] == (255, 0, 0)).all()
    whole = np.asarray(put_back(room, mask, new, part, False))
    assert (whole[part[1]:part[3], part[0]:part[2]] == (255, 0, 0)).all()


def test_other_names_only_in_the_main_question(ws):
    q = Qwen(ws)
    main = {"type": "furniture", "value": "nightstand", "text": "Is there a nightstand in the image?"}
    assert q.wording(main) == "Is there a nightstand (bedside table or small bedside cabinet) in the image?"
    assert q.wording({**main, "type": "color", "value": "gold", "text": "Is it gold?"}) == "Is it gold?"
    assert q.wording({**main, "value": "bed", "text": "Is there a bed in the image?"}) == "Is there a bed in the image?"
