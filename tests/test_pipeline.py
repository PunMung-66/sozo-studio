"""The whole pipeline with a fake training server and a fake Qwen. No GPU needed."""

import csv
import json
import threading
import time

import pytest

from sozo import report
from sozo.config import SozoError
from sozo.dataset import Dataset
from sozo.images import load_object
from sozo.jobs import Queue, preflight
from sozo.runs import Runs, load_profile, parse_profile
from sozo.testsets import TestSets

SET = "test-demo"


def train(ws, test_set=SET, start_from="", text=None, **kw):
    run = Runs(ws).create_training(text or ws.profile_path("demo").read_text(), "demo", "v001", start_from=start_from)
    return run["id"], Queue(ws).add_training(run, test_set, **kw)


def status(ws):
    return [j["status"] for j in Queue(ws).all()]


def test_train_test_score_report(ws):
    base = Runs(ws).baseline("demo")
    assert Runs(ws).baseline("demo")["id"] == base["id"]
    Queue(ws).add_test(base, SET)
    run_id, _ = train(ws)
    assert Queue(ws).serve(until_idle=True)
    runs = Runs(ws)
    run = runs.get(run_id)
    result = run["tests"][SET]
    assert set(status(ws)) == {"done"} and run["train"]["final_loss"] == 0.5
    assert (result["images"], result["rooms"], result["seeds"], result["ssim"], result["lpips"]) == (4, 2, [1, 2], 0.9, 0.1)
    assert runs.baseline_for(run, result)[0]["id"] == base["id"] and runs.best("demo")[0]["id"] == run_id
    html = report.write(ws, run_id, SET).read_text()
    assert f"{result['score']}%" in html and "+0.0 vs plain SDXL" in html and "v001" in html
    assert html.count("<img") == 6 and "clip" not in html.lower()               # 2 rooms and 2 pictures of each
    assert "Example profile" in html and "config file" in html                  # the config as it was written
    assert "Training config" in report.write(ws, run_id).read_text()
    rows = list(csv.DictReader(report.csv_test(ws, run_id, SET).read_text("utf-8-sig").splitlines()))
    assert len(rows) == 4 and rows[0]["config"] == "demo" and rows[0]["ssim"] == "0.9" and rows[0]["seed"] == "1"
    rows = list(csv.DictReader(report.csv_all(ws).read_text("utf-8-sig").splitlines()))
    assert [r["run"] for r in rows] == [base["id"], run_id] and rows[1]["epochs"] == "5" and rows[1]["test_set"] == "test demo"
    assert runs.download(run).name == f"{run_id}.safetensors" and runs.download(run).read_bytes() == runs.adapter(run).read_bytes()


def test_the_prompt_is_the_caption(ws):
    run_id, _ = train(ws)
    Queue(ws).serve(until_idle=True)
    tasks = json.loads((Runs(ws).test_dir(run_id, SET) / "tasks.json").read_text())
    assert {t["prompt"] for t in tasks} == {f"demo, {Dataset(ws).get(i)['caption']}" for i in ("0006", "0007")}


def test_our_mask_is_always_used(ws):
    run_id, _ = train(ws, "")
    Queue(ws).serve(until_idle=True)
    cfg = json.loads((Runs(ws).dir(run_id) / "adapter.safetensors").read_text())
    assert cfg["masked_training"] is True and cfg["unmasked_probability"] == 0.0 and cfg["lora_rank"] == 8 and "lora_model_name" not in cfg


def test_training_can_go_on_from_an_old_adapter(ws):
    first, _ = train(ws, "")
    with pytest.raises(SozoError, match="no adapter file yet"):
        train(ws, "", start_from=first)
    Queue(ws).serve(until_idle=True)
    old = (Runs(ws).dir(first) / "adapter.safetensors").read_text()
    text = ws.profile_path("demo").read_text().replace("rank: 8", "rank: 32")
    assert any("same as in" in w for w in preflight(ws, parse_profile(ws, text), "v001", "", first)[1])
    second, _ = train(ws, "", start_from=first, text=text)
    Queue(ws).serve(until_idle=True)
    run = Runs(ws).get(second)
    cfg = json.loads((Runs(ws).dir(second) / "adapter.safetensors").read_text())
    assert run["start_from"] == first and run["profile_edited"] and not Runs(ws).get(first)["profile_edited"]
    assert cfg["lora_model_name"].startswith("{STORE}/adapters/") and cfg["lora_rank"] == 8
    assert (Runs(ws).dir(first) / "adapter.safetensors").read_text() == old


def test_quick_test_and_own_seeds(ws):
    run_id, _ = train(ws, quick=True, seeds="7, 8")
    Queue(ws).add_test(Runs(ws).get(run_id), SET, seeds="7, 8, 9")
    Queue(ws).serve(until_idle=True)
    tests = Runs(ws).get(run_id)["tests"]
    assert tests[SET + "-quick"]["seeds"] == [7] and tests[SET]["seeds"] == [7, 8, 9] and tests[SET]["images"] == 6
    for bad in ("a", "1, 1", "-1"):
        with pytest.raises(SozoError):
            Queue(ws).add_test(Runs(ws).get(run_id), SET, seeds=bad)


def test_different_conditions_are_not_compared_and_old_scores_stay(ws):
    runs, q = Runs(ws), Queue(ws)
    q.add_test(runs.baseline("demo"), SET)
    run_id, _ = train(ws)
    q.serve(until_idle=True)
    TestSets(ws).set_questions(SET, "0006", [{"id": 1, "text": "Is it a table?", "depends_on": []}])
    q.add_test(runs.get(run_id), SET)
    q.serve(until_idle=True)
    run = runs.get(run_id)
    old = next(k for k in run["tests"] if "-old-" in k)
    assert len(run["tests"]) == 2 and runs.baseline_for(run, run["tests"][SET]) is None and runs.baseline_for(run, run["tests"][old])
    assert report.write(ws, run_id, old).exists() and report.csv_test(ws, run_id, old).exists()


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
    assert status(ws) == ["done"] * 3 and Runs(ws).get(run_id)["tests"]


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
    with pytest.raises(SozoError, match="right now"):
        Dataset(ws).delete_version("v001")
    assert not Queue(ws).serve(until_idle=True)         # only one program can run the queue
    q.cancel(jobs[0]["id"])
    t.join(15)
    assert not t.is_alive() and status(ws) == ["cancelled", "skipped", "skipped"]


def test_playground_with_two_adapters(ws):
    run_id, _ = train(ws, "")
    room = Dataset(ws).get("0006")
    im, mask = load_object(ws, room["image"]), load_object(ws, room["mask"])
    q = Queue(ws)
    job = q.add_play(im, mask, "coffee table", "demo", ["none"], [1, 2])
    q.serve(until_idle=True)
    job2 = q.add_play(im, mask, "coffee table", "demo", ["none", run_id], [1])
    q.serve(until_idle=True)
    assert len(q.play_images(q.get(job["id"]))) == 2 and len(q.play_images(q.get(job2["id"]))) == 2
    with pytest.raises(SozoError):
        q.add_play(im, im, "x", "demo", ["999-none"], [1])


def test_preflight(ws):
    profile, ds, sets = load_profile(ws, "demo"), Dataset(ws), TestSets(ws)
    stops, warns = preflight(ws, profile, "v001", SET)
    assert not stops and any("only 4 images" in w for w in warns)
    ds.save_version("v001", ["bedroom", "lounge"], [], "no", "")
    assert "Ready to train" in preflight(ws, profile, "v001")[0][0]
    ds.save_version("v001", ["bedroom", "lounge"], [], "ready", "")
    item = ds.get("0006")
    ds.save({**item, "dhash": ds.get("0004")["dhash"]})         # pretend a test photo shows the same room
    assert "0004 ~ 0006" in preflight(ws, profile, "v001")[0][0]
    ds.save(item)
    ds.set_caption("0006", "coffee table, black top", approve=True)
    assert any("caption changed" in w for w in preflight(ws, profile, "v001", SET)[1])
    ds.set_caption("0006", "coffee table, black top")
    assert any("not approved" in s for s in preflight(ws, profile, "v001", SET)[0])
    assert any("no images yet" in s for s in preflight(ws, profile, "v001", sets.create("empty")["key"])[0])
    assert preflight(ws, {**profile, "style": "glam"}, "v001")[0]


def test_scores_from_the_older_studio_still_show(ws):
    runs = Runs(ws)
    run = runs.baseline("demo")
    path = runs.dir(run["id"]) / "run.json"
    data = {k: v for k, v in run.items() if k != "tests"}
    old = {"score": 50.0, "best_of_seeds": 60.0, "images": 8, "quick": False, "fake": False, "fingerprint": "x", "time": "2026"}
    path.write_text(json.dumps({**data, "test": old, "holdout": None}))
    assert list(runs.get(run["id"])["tests"]) == ["test"] and report.csv_all(ws).exists()


@pytest.mark.parametrize("text", ["style: nope", "style: demo\nfoo: 1", "style: demo\ntrain: {epochs: abc}", "style: demo\ntrain: {lr: 1}",
                                  "style: demo\ntrain: {epochs: 0}", "- a", "style: [", "style: demo\ntrain: {random_flip: 3}"])
def test_bad_profiles(ws, text):
    with pytest.raises(SozoError):
        parse_profile(ws, text)


def test_yaml_scientific_notation_learning_rate(ws):
    assert parse_profile(ws, "style: demo\ntrain: {learning_rate: 1e-4}")["train"]["learning_rate"] == 1e-4


def test_jobs_from_version_0_1(ws):
    """They have no test set key or seeds. Training can run again, but a test must be started again."""
    from sozo.config import write_json
    run_id, _ = train(ws, "")
    queue = Queue(ws)
    first = queue.all()[0]
    base = {**first, "run": run_id, "set": "test", "quick": False, "after": first["id"]}
    gen, score = {**base, "id": "0101-000000-generate", "kind": "generate"}, {**base, "id": "0101-000000-score", "kind": "score", "target": None}
    score["after"] = gen["id"]
    write_json(queue.root / f"{gen['id']}.json", {**gen, "status": "queued", "after": None})       # still waiting during the update
    write_json(queue.root / f"{score['id']}.json", {**score, "status": "queued"})
    queue.update(first["id"], status="failed")
    queue.serve(until_idle=True)
    assert "older version" in queue.get(gen["id"])["error"] and queue.get(score["id"])["status"] == "skipped"
    before = queue.get(gen["id"])
    with pytest.raises(SozoError, match="older version"):
        queue.retry(gen["id"])
    assert queue.get(gen["id"]) == before
    queue.update(gen["id"], status="skipped", after=first["id"])
    queue.retry(first["id"])
    queue.serve(until_idle=True)
    assert queue.get(first["id"])["status"] == "done" and queue.get(gen["id"])["status"] == "skipped"
    assert Runs(ws).get(run_id)["status"] == "done"


def test_delete_jobs(ws):
    run_id, jobs = train(ws)
    queue = Queue(ws)
    with pytest.raises(SozoError, match="Cancel it first"):
        queue.delete(jobs[0]["id"])
    queue.cancel(jobs[0]["id"])
    assert queue.delete(jobs[0]["id"]) == 3 and not queue.all()              # the test cannot run without the training
    assert Queue(ws).add_training(Runs(ws).get(run_id), SET) and queue.serve(until_idle=True)
    train_job, *_ = queue.all()
    queue.log_path(train_job["id"]).write_text("log")
    assert queue.delete(train_job["id"]) == 1 and len(queue.all()) == 2
    assert not queue.log_path(train_job["id"]).exists() and Runs(ws).get(run_id)["tests"][SET]["score"] == 100


def test_delete_a_report(ws):
    run_id, jobs = train(ws)
    queue, runs = Queue(ws), Runs(ws)
    with pytest.raises(SozoError, match="still working"):
        queue.delete_report(run_id, SET)
    queue.serve(until_idle=True)
    folder = runs.test_dir(run_id, SET)
    queue.delete_report(run_id, SET)
    assert not folder.exists() and runs.get(run_id)["tests"] == {} and runs.adapter(runs.get(run_id)).exists()
    assert (runs.dir(run_id) / "profile.yaml").exists() and report.csv_all(ws).exists() and runs.best("demo") is None
    with pytest.raises(SozoError, match="already deleted"):
        queue.delete_report(run_id, SET)
    with pytest.raises(SozoError, match="its record stays"):
        queue.delete_report(run_id, "")
    queue.add_test(runs.get(run_id), SET)
    queue.serve(until_idle=True)
    assert runs.get(run_id)["tests"][SET]["images"] == 4


def test_delete_a_run_with_nothing_in_it(ws):
    run_id, jobs = train(ws)
    queue, runs = Queue(ws), Runs(ws)
    queue.cancel(jobs[0]["id"])
    queue.serve(until_idle=True)
    queue.delete_report(run_id, "")
    assert not runs.dir(run_id).exists() and queue.get(jobs[0]["id"])["status"] == "cancelled"
    with pytest.raises(SozoError, match="not found"):
        queue.retry(jobs[0]["id"])
    assert queue.get(jobs[0]["id"])["status"] == "cancelled"
