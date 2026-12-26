"""The whole pipeline with a fake training server and a fake Qwen. No GPU needed."""

import json
import threading
import time

import pytest

from sozo import evalset
from sozo.config import SozoError, write_json
from sozo.dataset import Dataset
from sozo.images import box_mask, load_object
from sozo.jobs import Queue, preflight
from sozo.runs import Runs, load_profile, parse_profile


def train(ws, **kw):
    text = ws.profile_path("demo").read_text()
    run = Runs(ws).create_training(text, "demo", "v001")
    return run["id"], Queue(ws).add_training(run, **kw)


def status(ws):
    return [j["status"] for j in Queue(ws).all()]


def test_train_test_score_report(ws):
    base = Runs(ws).create_baseline("demo")
    Queue(ws).add_test(base)
    run_id, _ = train(ws)
    assert Queue(ws).serve(until_idle=True)
    runs = Runs(ws)
    run = runs.get(run_id)
    assert set(status(ws)) == {"done"} and run["test"]["images"] == 8 and run["train"]["final_loss"] == 0.5
    assert runs.baseline_for(run)["id"] == base["id"] and runs.best("demo")["id"] == run_id
    html = (runs.dir(run_id) / "report.html").read_text()
    assert f"{run['test']['score']}%" in html and "+0.0 vs baseline" in html and "v001" in html


def test_our_mask_is_always_used(ws):
    run_id, _ = train(ws, test="none")
    Queue(ws).serve(until_idle=True)
    cfg = json.loads((Runs(ws).dir(run_id) / "adapter.safetensors").read_text())
    assert cfg["masked_training"] is True and cfg["unmasked_probability"] == 0.0 and cfg["lora_rank"] == 8


def test_different_conditions_are_not_compared(ws):
    Queue(ws).add_test(Runs(ws).create_baseline("demo"), quick=True)
    run_id, _ = train(ws)
    Queue(ws).serve(until_idle=True)
    assert Runs(ws).baseline_for(Runs(ws).get(run_id)) is None


def test_failure_skips_the_rest_and_retry_continues(ws, tmp_path):
    fail = tmp_path / "worker/store/fail"
    fail.parent.mkdir(parents=True)
    fail.touch()
    run_id, jobs = train(ws)
    Queue(ws).serve(until_idle=True)
    assert status(ws) == ["failed", "skipped", "skipped"]
    assert "CUDA out of memory" in Queue(ws).get(jobs[0]["id"])["error"] and Runs(ws).get(run_id)["status"] == "failed"
    fail.unlink()
    Queue(ws).retry(jobs[0]["id"])
    Queue(ws).serve(until_idle=True)
    assert status(ws) == ["done"] * 3 and Runs(ws).get(run_id)["test"]


def test_cancel_running_job(ws, tmp_path):
    slow = tmp_path / "worker/store/slow"
    slow.parent.mkdir(parents=True)
    slow.touch()
    _, jobs = train(ws)
    q = Queue(ws)
    t = threading.Thread(target=lambda: q.serve(until_idle=True))
    t.start()
    while not q.get(jobs[0]["id"])["started_remote"]:
        time.sleep(0.1)
    assert not Queue(ws).serve(until_idle=True)         # only one program can run the queue
    q.cancel(jobs[0]["id"])
    t.join(15)
    assert not t.is_alive() and status(ws) == ["cancelled", "skipped", "skipped"]


def test_playground_with_two_adapters(ws):
    run_id, _ = train(ws, test="none")
    room = evalset.rooms(ws)["livingroom.png"]
    im = load_object(ws, room["image"])
    q = Queue(ws)
    job = q.add_play(im, box_mask(im.size, room["box"]), "coffee table", "demo", ["none"], [1, 2])
    q.serve(until_idle=True)
    job2 = q.add_play(im, box_mask(im.size, room["box"]), "coffee table", "demo", ["none", run_id], [1])
    q.serve(until_idle=True)
    assert len(q.play_images(q.get(job["id"]))) == 2 and len(q.play_images(q.get(job2["id"]))) == 2
    with pytest.raises(SozoError):
        q.add_play(im, im, "x", "demo", ["999-none"], [1])


def test_preflight_finds_leaks_and_missing_rooms(ws):
    profile = load_profile(ws, "demo")
    stops, warns = preflight(ws, profile, "v001")
    assert not stops and any("only 4 images" in w for w in warns)
    rooms = evalset.rooms(ws)
    rooms["livingroom.png"]["dhash"] = Dataset(ws).get("0004-sofa")["dhash"]
    write_json(ws.root / "rooms.json", rooms)
    assert "0004-sofa" in preflight(ws, profile, "v001")[0][0]
    write_json(ws.root / "rooms.json", {})
    assert any("livingroom.png" in s for s in preflight(ws, profile, "v001")[0])
    assert not preflight(ws, profile, "v001", "none")[0]
    assert preflight(ws, {**profile, "style": "glam"}, "v001")[0]


@pytest.mark.parametrize("text", ["style: nope", "style: demo\nfoo: 1", "style: demo\ntrain: {epochs: abc}", "style: demo\ntrain: {lr: 1}",
                                  "style: demo\ntrain: {epochs: 0}", "- a", "style: [", "style: demo\ntrain: {random_flip: 3}"])
def test_bad_profiles(ws, text):
    with pytest.raises(SozoError):
        parse_profile(ws, text)


def test_yaml_scientific_notation_learning_rate(ws):
    assert parse_profile(ws, "style: demo\ntrain: {learning_rate: 1e-4}")["train"]["learning_rate"] == 1e-4
