"""The job queue: train -> generate test images -> score -> report, and Playground jobs

Jobs are stored as jobs/*.json. Only one program runs the queue per workspace (the web page or a sozo command, whichever started first).
GPU jobs run one at a time per server. Scoring runs on this computer, at the same time.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import threading
import time
import traceback
from pathlib import Path

import httpx

from . import report, scoring, testsets
from .config import SozoError, Workspace, read_json, write_json, write_text
from .dataset import Dataset, now
from .images import save_object, sha256
from .qwen import Qwen
from .remote import Offline, Target
from .runs import Runs, training_items, training_payload
from .testsets import TestSets, parse_seeds

KINDS = {"train": "Train", "generate": "Generate test images", "score": "Score", "play": "Playground"}
STATUS = {"queued": "Waiting", "running": "Running", "done": "Done", "failed": "Failed", "cancelled": "Cancelled", "skipped": "Skipped"}
ACTIVE = ("queued", "running")


OLD_TEST = ("This test was made by an older version of Sozo Studio, so it cannot run again. "
            "Start a new one on the Train page, in the tab \"Test a finished run\".")


class Cancelled(Exception):
    pass


def is_old_test(job: dict) -> bool:
    """Test jobs from before v0.2.0 do not say which test set and seeds to use."""
    return job["kind"] in ("generate", "score") and "key" not in job


class Queue:
    def __init__(self, ws: Workspace):
        self.ws, self.root = ws, ws.jobs
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ job list
    def all(self) -> list[dict]:
        """Sorted by time. Jobs from the same run are in step order."""
        jobs = [j for p in self.root.glob("*.json") if p.stat().st_size and (j := read_json(p))]
        return sorted(jobs, key=lambda j: (j["created"], list(KINDS).index(j["kind"])))

    def get(self, job_id: str) -> dict:
        job = read_json(self.root / f"{Path(job_id).name}.json")
        if job is None:
            raise SozoError(f"Job {job_id} not found")
        return job

    def exists(self, job_id: str) -> bool:
        return (self.root / f"{Path(job_id).name}.json").exists()

    def update(self, job_id: str, **changes) -> dict:
        job = {**self.get(job_id), **changes}
        write_json(self.root / f"{job_id}.json", job)
        return job

    def log_path(self, job_id: str) -> Path:
        return self.root / f"{Path(job_id).name}.log"

    def _add(self, kind: str, target: str | None, after: str | None = None, **extra) -> dict:
        while True:
            job_id = time.strftime("%m%d-%H%M%S") + f"-{kind}"
            path = self.root / f"{job_id}.json"
            try:
                path.touch(exist_ok=False)
                break
            except FileExistsError:
                time.sleep(0.3)
        job = {"id": job_id, "kind": kind, "target": target, "after": after, "status": "queued", "created": now(),
               "stage": "", "done": 0, "total": 0, "error": "", "started_remote": False, **extra}
        write_json(path, job)
        return job

    # ------------------------------------------------ add jobs
    def add_test(self, run: dict, test_set: str, quick: bool = False, seeds: str | list = "", target: str | None = None,
                 after: str | None = None) -> list[dict]:
        """A full test makes one picture per seed for every test image. A quick test uses only the first seed."""
        target, _ = self.ws.server(target)
        name = TestSets(self.ws).get(test_set)["name"]
        seeds = parse_seeds(seeds, self.ws.studio["generation"]["seeds"])
        what = {"run": run["id"], "set": test_set, "set_name": name, "key": test_set + ("-quick" if quick else ""), "quick": quick,
                "seeds": seeds[:1] if quick else seeds}
        gen = self._add("generate", target, after, **what)
        return [gen, self._add("score", None, gen["id"], **what)]

    def add_training(self, run: dict, test_set: str = "", quick: bool = False, seeds: str | list = "", target: str | None = None) -> list[dict]:
        """test_set = '' trains without a test"""
        target, _ = self.ws.server(target)
        parse_seeds(seeds, [])
        job = self._add("train", target, run=run["id"])
        return [job] + (self.add_test(run, test_set, quick, seeds, target, job["id"]) if test_set else [])

    def add_play(self, image, mask, prompt: str, style: str, adapters: list[str], seeds: list[int], scale: float = 1.0) -> dict:
        if not (prompt.strip() and adapters and seeds):
            raise SozoError("Write a prompt and choose at least 1 adapter")
        runs = Runs(self.ws)
        for a in adapters:       # check that the files exist first
            if a != "none":
                run_id, _, ck = a.partition("@")
                runs.adapter(runs.get(run_id), ck or None)
        target, _ = self.ws.server()
        text = f"{style}, {prompt.strip()}" if style else prompt.strip()
        return self._add("play", target, image=save_object(self.ws, image), mask=save_object(self.ws, mask), prompt=text,
                         adapters=adapters, seeds=seeds, scale=scale)

    def cancel(self, job_id: str) -> None:
        job = self.get(job_id)
        if job["status"] == "queued":
            self.update(job_id, status="cancelled")
            self._run_status(job, "cancelled")
        elif job["status"] == "running":
            (self.root / f"{job['id']}.cancel").touch()

    def retry(self, job_id: str) -> None:
        """Run a failed job again, with the jobs that follow it (images already generated or scored are kept)."""
        job = self.get(job_id)
        if job["status"] in ACTIVE or job["status"] == "done":
            raise SozoError("This job is still running or already done")
        if is_old_test(job):
            raise SozoError(OLD_TEST)
        if job.get("run"):
            Runs(self.ws).get(job["run"])       # it may have been deleted
        (self.root / f"{job['id']}.cancel").unlink(missing_ok=True)
        self.update(job_id, status="queued", error="", stage="", started_remote=False)
        self._run_status(job, "queued")
        for j in self.all():
            if j["after"] == job_id and j["status"] in ("skipped", "cancelled") and not is_old_test(j):
                self.retry(j["id"])

    def with_followers(self, job_id: str) -> list[dict]:
        """The job, and the later steps that cannot run without it. Steps after a finished job do not need it any more."""
        job, jobs = self.get(job_id), self.all()
        if job["status"] == "done":
            return [job]
        return [job] + [x for j in jobs if j["after"] == job_id for x in self.with_followers(j["id"])]

    def check_deletable(self, job_id: str) -> list[dict]:
        jobs = self.with_followers(job_id)
        if jobs[0]["status"] in ACTIVE:
            raise SozoError(f"This job is {STATUS[jobs[0]['status']].lower()}. Cancel it first, then you can delete it.")
        return jobs

    def delete(self, job_id: str) -> int:
        """Take a job out of the list, with its log. The run, its adapter and its scores stay. Pictures from Playground go. Returns how many jobs were deleted."""
        jobs = self.check_deletable(job_id)
        for j in reversed(jobs):
            for end in ("json", "log", "cancel"):
                (self.root / f"{j['id']}.{end}").unlink(missing_ok=True)
            if j["kind"] == "play":
                shutil.rmtree(self.ws.playground / j["id"], ignore_errors=True)
        return len(jobs)

    def delete_report(self, run_id: str, key: str) -> None:
        """Delete one test of a run: its scores and pictures. The adapter and the config stay, so it can be tested again.

        key = '' deletes the record of a run that has no adapter and no tests (it failed, or was cancelled).
        """
        runs = Runs(self.ws)
        if any(j["status"] in ACTIVE and j.get("run") == run_id and (not key or j.get("key") == key) for j in self.all()):
            raise SozoError("A job is still working on this. Wait for it to finish, or cancel it on the Train page first.")
        if key:
            runs.delete_test(run_id, key)
        else:
            runs.delete_empty(run_id)

    def _run_status(self, job: dict, status: str) -> None:
        if job.get("run"):
            Runs(self.ws).update(job["run"], status=status)

    # ------------------------------------------------ queue runner
    def serve(self, stop: threading.Event | None = None, until_idle: bool = False, log=lambda text: None) -> bool:
        """Returns False if another program is already running this queue."""
        lock = open(self.root / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            return False
        stop, lanes = stop or threading.Event(), {}
        try:
            while not stop.is_set():
                jobs = {j["id"]: j for j in self.all()}
                for j in jobs.values():
                    lane = j["target"] or "local-score"
                    busy = lane in lanes and lanes[lane].is_alive()
                    if j["status"] not in ACTIVE or busy:
                        continue
                    parent = jobs.get(j["after"]) if j["after"] else None
                    if parent and parent["status"] in ("failed", "cancelled", "skipped"):
                        self.update(j["id"], status="skipped")
                        continue
                    if parent and parent["status"] != "done":
                        continue
                    lanes[lane] = threading.Thread(target=self._work, args=(j["id"], stop, log), daemon=True)
                    lanes[lane].start()
                if until_idle and not any(t.is_alive() for t in lanes.values()) and \
                        not any(j["status"] in ACTIVE for j in self.all()):
                    break
                stop.wait(1)
            return True
        finally:
            lock.close()

    def start_background(self) -> threading.Event:
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                try:
                    self.serve(stop)
                except Exception:
                    traceback.print_exc()
                stop.wait(5)

        threading.Thread(target=loop, daemon=True, name="sozo-queue").start()
        return stop

    def _work(self, job_id: str, stop: threading.Event, log) -> None:
        job = self.update(job_id, status="running", started=self.get(job_id).get("started") or now())
        name = f"{KINDS[job['kind']]} {job.get('run', '')}".strip()
        log(f"Started: {name}")
        self._run_status(job, "running")
        try:
            if is_old_test(job):
                raise SozoError(OLD_TEST)
            finished = getattr(self, f"_do_{job['kind']}")(job, stop)
        except Cancelled:
            self.update(job_id, status="cancelled", finished=now())
            self._run_status(job, "cancelled")
            log(f"Cancelled: {name}")
            return
        except Exception as exc:
            text = str(exc) if isinstance(exc, SozoError) else f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, SozoError):
                with open(self.log_path(job_id), "a", encoding="utf-8") as f:
                    f.write("\n" + traceback.format_exc())
            self.update(job_id, status="failed", error=text, finished=now())
            self._run_status(job, "failed")
            log(f"Failed: {name}: {text}")
            notify(f"❌ {name} failed: {text[:300]}")
            return
        if finished is False:        # the program is closing; the job keeps running on the target and is picked up again next time
            return
        self.update(job_id, status="done", finished=now())
        self._run_status(job, "done")
        log(f"Done: {name}")
        if job["kind"] in ("train", "score"):
            result = Runs(self.ws).get(job["run"])["tests"].get(job.get("key", "")) or {}
            notify(f"✅ {name} done" + (f", score {result['score']}%" if result else ""))

    # ------------------------------------------------ each kind of job
    def _remote(self, job: dict, stop: threading.Event, prepare) -> Target | None:
        """Send a job to the target and wait for it to end. Returns None if this program is closing."""
        target, wait, cancel = Target(self.ws, job["target"]), 2, self.root / f"{job['id']}.cancel"
        while True:
            if stop.is_set():
                return None
            try:
                if cancel.exists():
                    if self.get(job["id"])["started_remote"]:
                        target.stop(job["id"])
                    cancel.unlink(missing_ok=True)
                    raise Cancelled
                if not self.get(job["id"])["started_remote"]:
                    self.update(job["id"], stage=f"Sending files to {target.name}")
                    target.start(job["id"], prepare(target))
                    self.update(job["id"], started_remote=True, stage="Started on the training server")
                p = target.poll(job["id"])
            except Offline as exc:
                if cancel.exists():
                    cancel.unlink(missing_ok=True)
                    raise SozoError(f"Cancelled, but the server cannot be reached. The job may still be running there. ({exc})") from None
                self.update(job["id"], stage=f"{exc} (will try again)")
                wait = min(wait * 2, 60)
                stop.wait(wait)
                continue
            if p["log"]:
                write_text(self.log_path(job["id"]), p["log"])
            if p["state"] == "missing":
                raise SozoError(f"The job folder on {target.name} is gone. It may have been deleted. You can run the job again.")
            if p["state"] == "failed":
                lines = [x for x in p["log"].strip().splitlines() if x.strip()]
                raise SozoError("The job failed on the training server: " + (lines[-1][:300] if lines else "there is no log (the server may have restarted)"))
            g = p["progress"]
            self.update(job["id"], stage=g.get("stage", ""), done=g.get("done", 0), total=g.get("total", 0))
            if p["state"] == "done":
                return target
            wait = 3
            stop.wait(wait)

    def _do_train(self, job: dict, stop) -> bool | None:
        runs = Runs(self.ws)
        run, folder = runs.get(job["run"]), runs.dir(job["run"])

        def prepare(t: Target) -> dict:
            payload, files = training_payload(self.ws, run, t.cfg)
            t.push_objects(self.ws.data, files)
            if run.get("start_from"):
                old = runs.adapter(runs.get(run["start_from"]))
                payload["config"]["lora_model_name"] = "{STORE}/" + t.push_adapter(old, sha256(old))
            return payload

        target = self._remote(job, stop, prepare)
        if target is None:
            return False
        self.update(job["id"], stage="Getting the results")
        target.pull(job["id"], "out/", folder)
        target.pull(job["id"], "log.txt", folder)
        (folder / "log.txt").replace(folder / "train.log")
        (folder / "info.json").replace(folder / "train_info.json")
        loss = read_json(folder / "loss.json", [])
        runs.update(run["id"], adapter_sha=sha256(folder / "adapter.safetensors"), target=target.name,
                    train={**read_json(folder / "train_info.json"), "final_loss": loss[-1][1] if loss else None})
        report.write(self.ws, run["id"])

    def _do_generate(self, job: dict, stop) -> bool | None:
        runs = Runs(self.ws)
        run, folder = runs.get(job["run"]), runs.test_dir(job["run"], job["key"])
        adapter = runs.adapter(run)
        gen = self.ws.studio["generation"]
        tasks = testsets.plan(self.ws, job["set"], run["style"], job["seeds"], "run" if adapter else None)
        mark = testsets.fingerprint(self.ws, tasks)
        if folder.exists() and read_json(folder / "mark.json") != mark:     # tested again under other conditions: keep the old results
            old = f"{job['key']}-old-{time.strftime('%Y%m%d-%H%M%S')}"
            folder.rename(folder.with_name(old))
            runs.rename_test(run["id"], job["key"], old)
        write_json(folder / "tasks.json", tasks)
        write_json(folder / "mark.json", mark)

        def prepare(t: Target) -> dict:
            t.push_objects(self.ws.data, [x[k] for x in tasks for k in ("image", "mask")])
            adapters = {}
            if adapter:
                adapters["run"] = {"path": t.push_adapter(adapter, sha256(adapter)), "scale": 1.0}
            keep = ("id", "image", "mask", "prompt", "seed", "adapter")
            return {"kind": "generate", "generation": gen, "metrics": True, "adapters": adapters, "tasks": [{k: x[k] for k in keep} for x in tasks]}

        target = self._remote(job, stop, prepare)
        if target is None:
            return False
        self.update(job["id"], stage="Getting the images")
        target.pull(job["id"], "out/images/", folder / "images")
        target.pull(job["id"], "out/metrics.json", folder)

    def _do_score(self, job: dict, stop) -> bool | None:
        runs = Runs(self.ws)
        run, folder = runs.get(job["run"]), runs.test_dir(job["run"], job["key"])
        if problem := Qwen(self.ws).problem():
            raise SozoError(problem)
        flag = self.root / f"{job['id']}.cancel"
        last = [0.0]

        def progress(done, total):
            if done == total or time.time() - last[0] > 1:
                last[0] = time.time()
                self.update(job["id"], stage="Qwen is checking the images", done=done, total=total)

        scoring.check_images(self.ws, folder, progress, lambda: flag.exists() or stop.is_set())
        if flag.exists():
            flag.unlink()
            raise Cancelled
        if stop.is_set():
            return False
        s = scoring.score(self.ws, folder, run["style"])
        try:
            use = TestSets(self.ws).get(job["set"])["use"]
        except SozoError:       # the set was deleted while this ran
            use = "test"
        runs.set_test(run["id"], job["key"], {
            "set": job["set"], "name": job["set_name"], "use": use, "folder": f"tests/{job['key']}", "quick": job["quick"], "seeds": job["seeds"],
            **{k: s[k] for k in ("score", "ssim", "lpips", "metrics_error", "best_of_seeds", "rooms", "images")},
            "fake": Qwen(self.ws).fake, "fingerprint": read_json(folder / "mark.json"), "time": now()})
        report.write(self.ws, run["id"], job["key"])

    def _do_play(self, job: dict, stop) -> bool | None:
        runs = Runs(self.ws)
        labels = {a: f"a{n}" for n, a in enumerate(job["adapters"]) if a != "none"}
        tasks = [{"id": f"{n}_{seed}", "image": job["image"], "mask": job["mask"], "prompt": job["prompt"], "seed": seed,
                  "adapter": labels.get(a)} for n, a in enumerate(job["adapters"]) for seed in job["seeds"]]

        def prepare(t: Target) -> dict:
            t.push_objects(self.ws.data, [job["image"], job["mask"]])
            adapters = {}
            for a, label in labels.items():
                run_id, _, ck = a.partition("@")
                path = runs.adapter(runs.get(run_id), ck or None)
                adapters[label] = {"path": t.push_adapter(path, sha256(path)), "scale": job["scale"]}
            return {"kind": "generate", "generation": self.ws.studio["generation"], "adapters": adapters, "tasks": tasks}

        target = self._remote(job, stop, prepare)
        if target is None:
            return False
        target.pull(job["id"], "out/images/", self.ws.playground / job["id"])

    def play_images(self, job: dict) -> list[tuple[str, str]]:
        d = self.ws.playground / job["id"]
        return [(str(p), f"{a if a != 'none' else 'Plain SDXL'} · seed {s}") for n, a in enumerate(job["adapters"])
                for s in job["seeds"] if (p := d / f"{n}_{s}.png").exists()]


# ---------------------------------------------------- checks before training
def preflight(ws: Workspace, profile: dict, version: str, test_set: str = "", start_from: str = "") -> tuple[list[str], list[str]]:
    """(problems to fix first, warnings)"""
    from .vocab import Vocab
    stops, warns = [], []
    ds, vocab = Dataset(ws), Vocab.load(ws)
    try:
        if ds.version(version)["status"] != "ready":
            raise SozoError(f"{version} is not marked \"Ready to train\". Change it on the Dataset page, Versions tab.")
        items = training_items(ws, version, profile["style"])
        if start_from:
            runs = Runs(ws)
            if runs.match_adapter(profile, start_from)["lora"] != profile["lora"]:
                warns.append(f"lora.rank and lora.alpha will be the same as in {start_from}: {runs.get(start_from)['profile']['lora']}")
    except SozoError as exc:
        return [str(exc)], []
    if len(items) < 20:
        warns.append(f"There are only {len(items)} images in the style {profile['style']}, so the result will not be reliable yet")
    try:
        ds.check_items(items)
    except SozoError as exc:
        stops.append(str(exc))
    odd = [i["id"] for i in items if vocab.parse(i["furniture"], i["caption"])[1]]
    if odd:
        warns.append(f"Captions with words outside the word list: {len(odd)} ({', '.join(odd[:5])})")
    if test_set:
        more = TestSets(ws).problems(test_set)
        stops, warns = stops + more[0], warns + more[1]
        if problem := Qwen(ws).problem():
            warns.append(problem + " (You can train, but there will be no score until this is fixed.)")
    return stops, warns


def notify(text: str) -> None:
    """Send a Discord message if SOZO_DISCORD_WEBHOOK is set in .env. If it cannot be sent, the job is not affected."""
    if url := os.environ.get("SOZO_DISCORD_WEBHOOK"):
        try:
            httpx.post(url, json={"content": text, "allowed_mentions": {"parse": []}}, timeout=10)
        except (httpx.HTTPError, httpx.InvalidURL):
            pass


