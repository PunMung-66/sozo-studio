"""คิวงาน: เทรน -> สร้างภาพเทส -> ให้คะแนน -> รีพอร์ต และงาน Playground

งานเก็บเป็นไฟล์ jobs/*.json มีตัวรันคิวได้ทีละตัวต่อ workspace (หน้าเว็บหรือคำสั่ง sozo ใครเปิดก่อน)
งาน GPU ทำทีละงานต่อเครื่อง งานให้คะแนนทำบนเครื่องนี้ขนานกันไปได้
"""

from __future__ import annotations

import fcntl
import os
import threading
import time
import traceback
from pathlib import Path

import httpx

from . import evalset, report, scoring
from .config import SozoError, Workspace, read_json, write_json, write_text
from .dataset import Dataset, now
from .images import save_object, sha256
from .qwen import Qwen
from .remote import Offline, Target
from .runs import Runs, training_items, training_payload

KINDS = {"train": "เทรน", "generate": "สร้างภาพเทส", "score": "ให้คะแนน", "play": "Playground"}
STATUS = {"queued": "รอคิว", "running": "กำลังทำ", "done": "เสร็จ", "failed": "พัง", "cancelled": "ยกเลิก", "skipped": "ข้าม"}
ACTIVE = ("queued", "running")


class Cancelled(Exception):
    pass


class Queue:
    def __init__(self, ws: Workspace):
        self.ws, self.root = ws, ws.jobs
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ รายการงาน
    def all(self) -> list[dict]:
        """เรียงตามเวลาที่สั่ง งานชุดเดียวกันเรียงตามลำดับขั้นตอน"""
        jobs = [j for p in self.root.glob("*.json") if p.stat().st_size and (j := read_json(p))]
        return sorted(jobs, key=lambda j: (j["created"], list(KINDS).index(j["kind"])))

    def get(self, job_id: str) -> dict:
        job = read_json(self.root / f"{Path(job_id).name}.json")
        if job is None:
            raise SozoError(f"ไม่พบงาน {job_id}")
        return job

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

    # ------------------------------------------------ สั่งงาน
    def add_test(self, run: dict, which: str = "test", quick: bool = False, target: str | None = None, after: str | None = None) -> list[dict]:
        target, _ = self.ws.server(target)
        gen = self._add("generate", target, after, run=run["id"], set=which, quick=quick)
        return [gen, self._add("score", None, gen["id"], run=run["id"], set=which, quick=quick)]

    def add_training(self, run: dict, test: str = "full", target: str | None = None) -> list[dict]:
        target, _ = self.ws.server(target)
        job = self._add("train", target, run=run["id"])
        return [job] + (self.add_test(run, "test", test == "quick", target, job["id"]) if test != "none" else [])

    def add_play(self, image, mask, prompt: str, style: str, adapters: list[str], seeds: list[int], scale: float = 1.0) -> dict:
        if not (prompt.strip() and adapters and seeds):
            raise SozoError("ต้องมี prompt และเลือกอย่างน้อย 1 adapter")
        runs = Runs(self.ws)
        for a in adapters:       # เช็กก่อนว่ามีไฟล์จริง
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
        """ทำงานที่พังใหม่ พร้อมงานที่ต่อจากมัน (ภาพที่สร้างหรือให้คะแนนไปแล้วไม่ทำซ้ำ)"""
        job = self.get(job_id)
        if job["status"] in ACTIVE or job["status"] == "done":
            raise SozoError("งานนี้ยังทำอยู่หรือเสร็จแล้ว")
        (self.root / f"{job['id']}.cancel").unlink(missing_ok=True)
        self.update(job_id, status="queued", error="", stage="", started_remote=False)
        self._run_status(job, "queued")
        for j in self.all():
            if j["after"] == job_id and j["status"] in ("skipped", "cancelled"):
                self.retry(j["id"])

    def _run_status(self, job: dict, status: str) -> None:
        if job.get("run"):
            Runs(self.ws).update(job["run"], status=status)

    # ------------------------------------------------ ตัวรันคิว
    def serve(self, stop: threading.Event | None = None, until_idle: bool = False, log=lambda text: None) -> bool:
        """คืน False ถ้ามีตัวอื่นรันคิวนี้อยู่แล้ว"""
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
        log(f"เริ่ม {name}")
        self._run_status(job, "running")
        try:
            finished = getattr(self, f"_do_{job['kind']}")(job, stop)
        except Cancelled:
            self.update(job_id, status="cancelled", finished=now())
            self._run_status(job, "cancelled")
            log(f"ยกเลิก {name}")
            return
        except Exception as exc:
            text = str(exc) if isinstance(exc, SozoError) else f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, SozoError):
                with open(self.log_path(job_id), "a", encoding="utf-8") as f:
                    f.write("\n" + traceback.format_exc())
            self.update(job_id, status="failed", error=text, finished=now())
            self._run_status(job, "failed")
            log(f"พัง {name}: {text}")
            notify(f"❌ {name} พัง: {text[:300]}")
            return
        if finished is False:        # ปิดโปรแกรมกลางคัน งานบน target ยังรันอยู่ เปิดใหม่แล้วตามต่อ
            return
        self.update(job_id, status="done", finished=now())
        self._run_status(job, "done")
        log(f"เสร็จ {name}")
        if job["kind"] in ("train", "score"):
            result = Runs(self.ws).get(job["run"]).get(job.get("set", "")) or {}
            notify(f"✅ {name} เสร็จ" + (f" คะแนน {result['score']}%" if result else ""))

    # ------------------------------------------------ งานแต่ละชนิด
    def _remote(self, job: dict, stop: threading.Event, prepare) -> Target | None:
        """ส่งงานไป target แล้วรอจนจบ คืน None ถ้าโปรแกรมนี้กำลังปิด"""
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
                    self.update(job["id"], stage=f"กำลังส่งไฟล์ไป {target.name}")
                    target.start(job["id"], prepare(target))
                    self.update(job["id"], started_remote=True, stage="เริ่มบนเครื่องเทรนแล้ว")
                p = target.poll(job["id"])
            except Offline as exc:
                if cancel.exists():
                    cancel.unlink(missing_ok=True)
                    raise SozoError(f"ยกเลิกแล้ว แต่ติดต่อเครื่องไม่ได้ งานบนเครื่องอาจยังรันอยู่ ({exc})") from None
                self.update(job["id"], stage=f"{exc} (จะลองใหม่เอง)")
                wait = min(wait * 2, 60)
                stop.wait(wait)
                continue
            if p["log"]:
                write_text(self.log_path(job["id"]), p["log"])
            if p["state"] == "missing":
                raise SozoError(f"ไม่พบโฟลเดอร์งานบน {target.name} อาจถูกลบไป กดทำใหม่ได้")
            if p["state"] == "failed":
                lines = [x for x in p["log"].strip().splitlines() if x.strip()]
                raise SozoError("งานบนเครื่องเทรนพัง: " + (lines[-1][:300] if lines else "ไม่มี log (เครื่องอาจรีสตาร์ต)"))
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
            return payload

        target = self._remote(job, stop, prepare)
        if target is None:
            return False
        self.update(job["id"], stage="กำลังดึงผลกลับ")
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
        run, folder = runs.get(job["run"]), runs.dir(job["run"]) / job["set"]
        adapter = runs.adapter(run)
        gen = self.ws.studio["generation"]
        seeds = gen["seeds"][:1] if job["quick"] else gen["seeds"]
        tasks = evalset.plan(self.ws, job["set"], run["style"], seeds, "run" if adapter else None)
        mark = evalset.fingerprint(self.ws, [{**t, "adapter": None} for t in tasks])
        if folder.exists() and read_json(folder / "mark.json") != mark:     # เทสใหม่ด้วยเงื่อนไขอื่น เก็บผลเก่าไว้
            folder.rename(folder.with_name(f"{job['set']}-old-{time.strftime('%Y%m%d-%H%M%S')}"))
        write_json(folder / "tasks.json", tasks)
        write_json(folder / "mark.json", mark)

        def prepare(t: Target) -> dict:
            t.push_objects(self.ws.data, [x["image"] for x in tasks])
            adapters = {}
            if adapter:
                adapters["run"] = {"path": t.push_adapter(adapter, sha256(adapter)), "scale": 1.0}
            keep = ("id", "image", "box", "prompt", "seed", "adapter")
            return {"kind": "generate", "generation": gen, "adapters": adapters, "tasks": [{k: x[k] for k in keep} for x in tasks]}

        target = self._remote(job, stop, prepare)
        if target is None:
            return False
        self.update(job["id"], stage="กำลังดึงภาพกลับ")
        target.pull(job["id"], "out/images/", folder / "images")

    def _do_score(self, job: dict, stop) -> bool | None:
        runs = Runs(self.ws)
        run, folder = runs.get(job["run"]), runs.dir(job["run"]) / job["set"]
        if problem := Qwen(self.ws).problem():
            raise SozoError(problem)
        flag = self.root / f"{job['id']}.cancel"
        last = [0.0]

        def progress(done, total):
            if done == total or time.time() - last[0] > 1:
                last[0] = time.time()
                self.update(job["id"], stage="Qwen กำลังตรวจภาพ", done=done, total=total)

        scoring.check_images(self.ws, folder, progress, lambda: flag.exists() or stop.is_set())
        if flag.exists():
            flag.unlink()
            raise Cancelled
        if stop.is_set():
            return False
        s = scoring.score(self.ws, folder, run["style"])
        runs.update(run["id"], **{job["set"]: {
            "score": s["score"], "best_of_seeds": s["best_of_seeds"], "images": s["images"], "quick": job["quick"],
            "fake": Qwen(self.ws).fake, "fingerprint": read_json(folder / "mark.json"), "time": now()}})
        report.write(self.ws, run["id"])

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
        return [(str(p), f"{a if a != 'none' else 'SDXL เปล่า'} · seed {s}") for n, a in enumerate(job["adapters"])
                for s in job["seeds"] if (p := d / f"{n}_{s}.png").exists()]


# ---------------------------------------------------- ตรวจก่อนเทรน
def preflight(ws: Workspace, profile: dict, version: str, test: str = "full") -> tuple[list[str], list[str]]:
    """(ปัญหาที่ต้องแก้ก่อน, คำเตือน)"""
    from .vocab import Vocab
    stops, warns = [], []
    ds, vocab, rooms = Dataset(ws), Vocab.load(ws), evalset.rooms(ws)
    try:
        items = training_items(ws, version, profile["style"])
    except SozoError as exc:
        return [str(exc)], []
    if len(items) < 20:
        warns.append(f"มีภาพสไตล์ {profile['style']} แค่ {len(items)} ภาพ ผลจะยังไม่น่าเชื่อถือ")
    same = {i["id"]: hits for i in items if (hits := ds.similar_to(i, rooms))}
    if same:
        stops.append("ภาพเทรนซ้ำกับภาพเทส คะแนนจะสูงเกินจริง: " + ", ".join(f"{k} ~ {v[0]}" for k, v in same.items()))
    odd = [i["id"] for i in items if vocab.parse(i["furniture"], i["caption"])[1]]
    if odd:
        warns.append(f"caption มีคำนอกคลังคำ {len(odd)} ภาพ: {', '.join(odd[:5])}")
    left = [i for i in ds.items() if not i["approved"]]
    if left:
        warns.append(f"ยังมี {len(left)} ภาพที่ยังไม่ได้ยืนยัน จึงไม่อยู่ในเวอร์ชันนี้")
    if test != "none":
        if miss := evalset.missing_rooms(ws, profile["style"]):
            stops.append(f"ภาพห้องสำหรับเทสยังขาด {len(miss)} ห้อง: {', '.join(miss[:4])}{' ...' if len(miss) > 4 else ''} "
                         "(เพิ่มที่หน้า Dataset หรือเลือกไม่เทส)")
        if problem := Qwen(ws).problem():
            warns.append(problem + " (เทรนได้ แต่จะให้คะแนนไม่ได้จนกว่าจะแก้)")
    return stops, warns


def notify(text: str) -> None:
    """แจ้ง Discord ถ้าตั้ง SOZO_DISCORD_WEBHOOK ไว้ใน .env ส่งไม่ได้ก็ไม่กระทบงาน"""
    if url := os.environ.get("SOZO_DISCORD_WEBHOOK"):
        try:
            httpx.post(url, json={"content": text, "allowed_mentions": {"parse": []}}, timeout=10)
        except (httpx.HTTPError, httpx.InvalidURL):
            pass


