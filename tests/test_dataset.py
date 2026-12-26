import pytest
from PIL import Image

from sozo.config import SozoError
from sozo.dataset import Dataset, stage
from sozo.images import clean_box, crop_square, load_object, mask_box


@pytest.fixture
def photo(tmp_path):
    im = Image.new("RGB", (2000, 1200), "white")
    im.paste("red", (0, 0, 400, 1200))
    exif = Image.Exif()
    im.save(tmp_path / "rööm.jpg", exif=exif)
    return tmp_path / "rööm.jpg"


def test_photo_goes_from_raw_to_a_version(ws, photo):
    ds = Dataset(ws)
    item = ds.import_photo(photo, "demo", "nightstand")
    assert load_object(ws, item["image"]).size == (1024, 1024) and stage(item) == "mask"
    with pytest.raises(SozoError):
        ds.set_caption(item["id"], "nightstand, dark wood body", approve=True)
    item = ds.set_box(item["id"], [100, 200, 300, 400])
    assert mask_box(load_object(ws, item["mask"])) == [100, 200, 300, 400] and stage(item) == "caption"
    assert stage(ds.set_caption(item["id"], " Nightstand,  dark wood BODY ")) == "review"
    assert stage(ds.set_caption(item["id"], "nightstand, dark wood body", approve=True)) == "ready"
    v = ds.create_version("more")
    assert v["name"] == "v002" and len(v["items"]) == 5
    assert ds.diff("v001", "v002")["added"] == [item["id"]]
    with pytest.raises(SozoError):
        ds.create_version("same again")


def test_changing_the_crop_drops_the_old_mask(ws, photo):
    ds = Dataset(ws)
    item = ds.set_box(ds.import_photo(photo, "demo", "lamp")["id"], [0, 0, 100, 100])
    assert ds.recrop(item["id"], 0.0, 1.0)["mask"] is None
    assert load_object(ws, ds.get(item["id"])["image"]).getpixel((5, 5))[1] < 60       # the red strip on the left shows


def test_old_versions_do_not_change_and_can_come_back(ws):
    ds = Dataset(ws)
    before = ds.version("v001")
    ds.delete("0001-bed")
    ds.set_caption("0002-nightstand", "nightstand, black body", approve=True)
    assert ds.version("v001") == before
    ds.create_version()
    ds.restore("v001")
    assert ds.get("0001-bed")["approved"] and ds.get("0002-nightstand")["caption"] == "nightstand, dark wood body"


def test_portrait_crop_and_box_order():
    im = Image.new("RGB", (100, 300), "white")
    im.paste("blue", (0, 200, 100, 300))
    assert crop_square(im, 50, 1.0).getpixel((25, 25)) == (0, 0, 255)
    assert clean_box((300, 400), (100, 50), 1024) == [100, 50, 300, 400]
    with pytest.raises(SozoError):
        clean_box((1, 1), (3, 3), 1024)


def test_bad_file(ws, tmp_path):
    (tmp_path / "x.jpg").write_text("not an image")
    with pytest.raises(SozoError):
        Dataset(ws).import_photo(tmp_path / "x.jpg", "demo", "bed")
