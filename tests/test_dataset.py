import base64
import io

import pytest
from PIL import Image

from sozo.config import SozoError, read_json
from sozo.dataset import NO_FOLDER, Dataset, stage
from sozo.images import crop_preview, crop_square, load_object, mask_box
from sozo.runs import Runs
from sozo.ui.mask_editor import drawn_mask


def picture(path, size, color="red", at=0.0):
    im = Image.new("RGB", size, "white")
    im.paste(color, (int(size[0] * at), 0, int(size[0] * (at + 0.2)), size[1]))
    im.save(path, exif=Image.Exif())
    return path


@pytest.fixture
def photo(tmp_path):
    return picture(tmp_path / "rööm.jpg", (2000, 1200))


@pytest.fixture
def ds(ws):
    return Dataset(ws)


def approved(ds, path, folder=None):
    item = ds.import_photo(path, "demo")
    ds.set_box(item["id"], [100, 200, 300, 400])
    ds.set_caption(item["id"], "nightstand, dark wood body", approve=True, furniture="nightstand")
    if folder:
        ds.move([item["id"]], folder)
    return ds.get(item["id"])


def train_on(ds, version="v001"):
    return Runs(ds.ws).create_training(ds.ws.profile_path("demo").read_text(), "demo", version)


def test_photo_goes_from_raw_to_a_version(ws, ds, photo):
    item = ds.import_photo(photo, "demo")
    assert load_object(ws, item["image"]).size == (1024, 1024) and stage(item) == "mask" and item["folder"] is None
    with pytest.raises(SozoError):
        ds.set_caption(item["id"], "nightstand, dark wood body", approve=True)
    item = ds.set_box(item["id"], [100, 200, 300, 400])
    assert mask_box(load_object(ws, item["mask"])) == [100, 200, 300, 400] and stage(item) == "caption"
    with pytest.raises(SozoError):          # no furniture chosen yet
        ds.set_caption(item["id"], "nightstand, dark wood body", approve=True)
    assert stage(ds.set_caption(item["id"], " Nightstand,  dark wood BODY ", furniture="nightstand")) == "review"
    assert stage(ds.set_caption(item["id"], "nightstand, dark wood body", approve=True)) == "ready"
    v = ds.create_version("more", ["bedroom", NO_FOLDER], ["0002"], "ready")
    assert v["name"] == "v002" and [i["id"] for i in v["items"]] == ["0001", "0003", item["id"]]


@pytest.mark.parametrize("size,words", [((2000, 2000), []), ((1600, 1200), []), ((1600, 1000), ["38% is cut off", "a little small"]),
                                        ((640, 640), ["too small"]), ((1000, 1000), ["a little small"])])
def test_every_size_becomes_1024_and_only_problems_are_listed(ws, ds, tmp_path, size, words):
    item = ds.import_photo(picture(tmp_path / "a.png", size), "demo", batch="z")
    assert load_object(ws, item["image"]).size == (1024, 1024)
    alerts, newest = ds.size_alerts()
    assert newest == 1 and len(alerts) == len(words)
    assert all(any(w in text for _, text in alerts) for w in words)


def test_saving_the_part_to_keep_clears_the_cut_alert(ds, tmp_path):
    item = ds.import_photo(picture(tmp_path / "a.png", (3000, 1500)), "demo", batch="z")
    assert "50% is cut off" in ds.size_alerts()[0][0][1]
    ds.recrop(item["id"], 0.5, 1.0)
    assert ds.size_alerts() == ([], 1)


def test_changing_the_crop_drops_the_old_mask(ws, ds, photo):
    item = ds.set_box(ds.import_photo(photo, "demo")["id"], [0, 0, 100, 100])
    assert ds.recrop(item["id"], 0.0, 1.0)["mask"] is None
    assert load_object(ws, ds.get(item["id"])["image"]).getpixel((5, 5))[1] < 60       # the red strip on the left shows


# ------------------------------------------------ folders
def test_folders_hold_move_and_let_go(ds, photo):
    item = ds.import_photo(photo, "demo")
    ds.create_folder("nightstand")
    ds.move([item["id"]], "nightstand")
    assert ds.get(item["id"])["folder"] == ds.get(item["id"])["furniture"] == "nightstand"
    assert ds.rename_folder("nightstand", "Tables") == "Tables" and ds.get(item["id"])["folder"] == "Tables"
    assert ds.rename_folder("Tables", "Tables") == "Tables"
    ds.delete_folder("Tables")
    assert ds.get(item["id"])["folder"] is None and "Tables" not in ds.folders()
    for bad in ("", "Bedroom", "all images", NO_FOLDER):
        with pytest.raises(SozoError):
            ds.create_folder(bad)
    with pytest.raises(SozoError):
        ds.move([item["id"]], "nothing")


def test_a_test_photo_is_in_no_other_folder(ds, tmp_path):
    a = ds.import_photo(picture(tmp_path / "a.png", (1200, 1200)), "demo")
    b = ds.import_photo(picture(tmp_path / "b.jpg", (900, 900)), "demo")        # the same picture in another size
    with pytest.raises(SozoError, match="same photo"):
        ds.move([a["id"]], "test photos")
    ds.move([a["id"], b["id"]], "test photos")
    with pytest.raises(SozoError, match="same photo"):
        ds.move([a["id"]], "bedroom")
    ds.create_folder("other test", "test")
    with pytest.raises(SozoError, match="same photo"):
        ds.move([a["id"]], "other test")
    c = ds.import_photo(tmp_path / "a.png", "demo")
    with pytest.raises(SozoError, match="same photo"):
        ds.move([c["id"]], "lounge")
    assert any("looks the same as" in text for _, text in ds.size_alerts()[0])


def test_trained_images_cannot_become_test_images(ds):
    ds.move(["0001", "0002", "0003"], "bedroom")
    train_on(ds)
    with pytest.raises(SozoError, match="already trained"):
        ds.move(["0001", "0002", "0003"], "test photos")
    ds.create_version("other", ["bedroom"])
    ds.delete_version("v001")       # the run remembers its images even now
    with pytest.raises(SozoError, match="already trained"):
        ds.move(["0004", "0005"], "test photos")


def test_moving_to_a_test_folder_leaves_unused_versions(ds):
    assert ds.move(["0004", "0005"], "test photos") == ["v001"]
    assert [i["id"] for i in ds.version("v001")["items"]] == ["0001", "0002", "0003"]


def test_image_in_a_test_set_cannot_leave_or_be_deleted(ds):
    for act in (lambda: ds.move(["0006", "0007"], "bedroom"), lambda: ds.delete_images(["0006"]), lambda: ds.delete_folder("test photos")):
        with pytest.raises(SozoError, match="test set"):
            act()


# ------------------------------------------------ versions
def test_version_can_change_until_a_run_uses_it(ds):
    v = ds.save_version("v001", ["bedroom"], ["0002"], "no", "wrong masks")
    assert [i["id"] for i in v["items"]] == ["0001", "0003"] and v["status"] == "no"
    ds.save_version("v001", ["bedroom"], [], "ready", "")
    train_on(ds)
    before = ds.version("v001")["items"]
    v = ds.save_version("v001", ["lounge"], [], "no", "used, but bad")
    assert v["items"] == before and v["status"] == "no" and v["note"] == "used, but bad"
    copy = ds.copy_version("v001")
    assert copy["name"] == "v002" and copy["status"] == "draft" and copy["items"] == before
    assert len(ds.save_version("v002", ["lounge"], [], "draft", "")["items"]) == 1


def test_versions_do_not_change_when_an_image_does(ds):
    before = ds.version("v001")["items"]
    ds.set_caption("0002", "nightstand, black body", approve=True)
    assert ds.version("v001")["items"] == before


def test_only_good_versions_are_ready(ds):
    with pytest.raises(SozoError, match="no images"):
        ds.create_version("", [], status="ready")
    assert not ds.create_version("", ["test photos"])["items"]
    with pytest.raises(SozoError):
        ds.create_version("", ["bedroom"], status="great")


def test_deleting_a_version_frees_only_what_nothing_else_uses(ws, ds):
    old = ds.get("0001")
    ds.set_box("0001", [10, 10, 500, 500])
    files, freed = ds.delete_version("v001")
    assert files == {old["mask"]} and freed > 0 and not (ws.data / old["mask"]).exists()
    assert (ws.data / old["image"]).exists() and (ws.data / old["raw"]).exists()
    assert ds.create_version("", ["bedroom"])["name"] == "v002"        # the number v001 is not used again


def test_deleting_an_image_deletes_the_original_but_versions_keep_theirs(ws, ds, photo):
    item = approved(ds, photo, "bedroom")
    ds.create_version("", ["bedroom"])
    size = ds.images_size([item["id"]])
    assert ds.delete_images([item["id"]]) == size == photo.stat().st_size
    assert not (ws.data / item["raw"]).exists() and (ws.data / item["image"]).exists()
    kept, _ = ds.version_files("v002")
    assert kept == {item["image"], item["mask"]}
    ds.delete_version("v002")
    assert not (ws.data / item["image"]).exists()
    assert ds.import_photo(photo, "demo")["id"] == item["id"]       # nothing uses the number any more


def test_two_items_from_one_photo_share_the_original(ws, ds, photo):
    item = approved(ds, photo)
    other = ds.copy_for(item["id"], "lamp")
    ds.delete_images([item["id"]])
    assert (ws.data / other["raw"]).exists() and (ws.data / other["image"]).exists()


def test_data_from_the_older_studio_still_opens(ws, ds):
    p = ws.data / "versions/v001.json"
    v = read_json(p)
    p.write_text(__import__("json").dumps({k: v[k] for k in ("name", "note", "created", "items")}))
    assert ds.version("v001")["status"] == "ready"


def test_portrait_crop():
    im = Image.new("RGB", (100, 300), "white")
    im.paste("blue", (0, 200, 100, 300))
    assert crop_square(im, 50, 1.0).getpixel((25, 25)) == (0, 0, 255)
    dim = crop_preview(im, 1.0, 1.0)
    assert dim.getpixel((dim.width // 2, 5)) != (255, 255, 255) and dim.getpixel((dim.width // 2, dim.height - 20)) == (0, 0, 255)


def test_a_drawn_mask_is_saved_and_erasing_all_of_it_needs_a_new_box(ds):
    mask = Image.new("L", (1024, 1024))
    mask.paste(255, (100, 100, 400, 400))
    mask.paste(0, (100, 100, 200, 400))       # the wrong part, erased
    buf = io.BytesIO()
    mask.save(buf, "PNG")
    item = ds.set_mask("0001", drawn_mask("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()))
    assert item["box"] == [200, 100, 400, 400] and not item["approved"]
    item = ds.set_mask("0001", Image.new("L", (1024, 1024)))
    assert item["mask"] is None and item["box"] is None and stage(item) == "mask"


def test_a_broken_mask_from_the_browser():
    for bad in ("", "data:image/png;base64,", "data:image/png;base64,AAAA", "not a picture"):
        with pytest.raises(SozoError):
            drawn_mask(bad)


def test_bad_file(ds, tmp_path):
    (tmp_path / "x.jpg").write_text("not an image")
    with pytest.raises(SozoError):
        ds.import_photo(tmp_path / "x.jpg", "demo")


def test_a_small_image_can_be_asked_for_many_times_at_once(ws):
    from concurrent.futures import ThreadPoolExecutor

    from sozo.images import thumbnail
    item = Dataset(ws).get("0001")
    with ThreadPoolExecutor(8) as pool:
        assert len(set(pool.map(lambda _: thumbnail(ws, item["image"], item["mask"]), range(24)))) == 1


def test_the_original_photo_stays_while_another_image_uses_it(ws):
    ds = Dataset(ws)
    assert ds.shares_photo(["0001"]) == ["0001"] and ds.shares_photo(["0001", "0002", "0003"]) == []
    raw = ws.data / ds.get("0001")["raw"]
    ds.delete_images(["0001"])
    assert raw.exists()
    ds.delete_images(["0002", "0003"])
    assert not raw.exists()


def test_ids_run_by_letter_and_a_deleted_number_is_used_again(ws, ds, photo):
    add = lambda letter="": ds.import_photo(photo, "demo", letter=letter)["id"]
    first = add()
    assert first == "0008" and [add("t"), add("T"), add("H"), add()] == ["T0001", "T0002", "H0001", "0009"]
    ds.delete_images(["0008", "T0001"])
    assert [add(), add("T"), add("T"), add()] == ["0008", "T0001", "T0003", "0010"]
    assert "H" in ds.letters() and ds.copy_for("T0002", "nightstand")["id"] == "T0004"
    for bad in ("ก", "T-1", "ABCD"):
        with pytest.raises(SozoError):
            add(bad)


def test_the_number_of_a_deleted_image_is_not_used_again_while_a_version_has_it(ds, photo):
    a, b = approved(ds, photo)["id"], ds.import_photo(photo, "demo")["id"]
    v = ds.create_version("", [NO_FOLDER], [], "draft")["name"]
    ds.delete_images([a, b])
    assert ds.import_photo(photo, "demo")["id"] == b
    with pytest.raises(SozoError, match="still uses it"):
        ds.change_id(b, a)
    ds.delete_version(v)
    assert ds.import_photo(photo, "demo")["id"] == a


def test_a_new_image_never_overwrites_the_photo_of_a_renamed_one(ws, ds, tmp_path):
    a = ds.import_photo(picture(tmp_path / "a.jpg", (1024, 1024), "red"), "demo")
    old = (ws.data / a["raw"]).read_bytes()
    a = ds.change_id(a["id"], "t 5")
    b = ds.import_photo(picture(tmp_path / "b.jpg", (1024, 1024), "blue", 0.7), "demo")
    assert (a["id"], b["id"]) == ("T0005", "0008") and a["raw"] != b["raw"]
    assert (ws.data / a["raw"]).read_bytes() == old


def test_changing_an_id(ws, ds, photo):
    left = approved(ds, photo)["id"]
    v = ds.create_version("", ["bedroom", NO_FOLDER], [left], "draft")["name"]
    assert ds.change_id("0001", "T")["id"] == "T0001" and ds.change_id("T0001", "T")["id"] == "T0001"
    assert ds.change_id(left, "A7")["id"] == "A0007"
    assert "T0001" in [i["id"] for i in ds.version(v)["items"]] and ds.version(v)["left_out"] == ["A0007"]
    assert ds.change_id("T0001", "1")["id"] == "0001"
    for bad, why in (("0002", "another image"), ("", "Type the new ID"), ("0", "An ID is"), ("รูป1", "An ID is"), ("../x", "An ID is")):
        with pytest.raises(SozoError, match=why):
            ds.change_id("0001", bad)
    assert ds.get("0001")["id"] == "0001"
