from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import Dataset, count_by
from ..jobs import KINDS, STATUS, Queue, preflight
from ..remote import Target
from ..runs import Runs, new_profile, parse_profile
from ..vocab import Vocab
from .common import banner, friendly, jobs_html

TESTS = [("เทสเต็ม (ทุก seed)", "full"), ("เทสเร็ว (seed เดียว)", "quick"), ("ไม่เทส", "none")]


def build(ws: Workspace, demo: gr.Blocks) -> None:
    ds, runs, queue = Dataset(ws), Runs(ws), Queue(ws)
    banner(ws)
    gr.Markdown("# Train")
    with gr.Tab("เทรน"):
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    profile = gr.Dropdown([], label="โปรไฟล์")
                    previous = gr.Dropdown([], label="หรือเริ่มจากค่าของรอบเก่า", value=None)
                text = gr.Code(language="yaml", label="ค่าที่จะใช้เทรน (แก้ตรงนี้ได้ ไม่กระทบไฟล์เดิมจนกว่าจะกดบันทึก)", lines=24)
                with gr.Row():
                    save_name = gr.Textbox(label="บันทึกเป็นโปรไฟล์ชื่อ", placeholder="japandi-r32")
                    save = gr.Button("บันทึกโปรไฟล์")
            with gr.Column(scale=2):
                version = gr.Dropdown([], label="dataset")
                name = gr.Textbox(label="ชื่อรอบ (ไม่ใส่ = ชื่อโปรไฟล์)")
                why = gr.Textbox(label="รอบนี้ลองอะไร", placeholder="เพิ่ม rank จาก 16 เป็น 32")
                test = gr.Radio(TESTS, value="full", label="เทรนเสร็จแล้ว")
                check = gr.Button("ตรวจก่อนเทรน")
                result = gr.Markdown()
                go = gr.Button("เริ่มเทรน", variant="primary", size="lg")
    with gr.Tab("เทส baseline"):
        gr.Markdown("สร้างภาพเทสด้วย SDXL เปล่าที่ไม่มี adapter ทำครั้งเดียวต่อสไตล์ ใช้เป็นฐานเทียบว่าเทรนแล้วดีขึ้นจริงไหม")
        with gr.Row():
            base_style = gr.Dropdown(list(Vocab.load(ws).styles), label="สไตล์", value=next(iter(Vocab.load(ws).styles)))
            base_test = gr.Radio(TESTS[:2], value="full", label="แบบ")
            base_go = gr.Button("เริ่มเทส baseline", variant="primary")
    with gr.Tab("เครื่องเทรน"):
        gr.Markdown(f"แก้ IP, user หรือเพิ่มเครื่องที่ `{ws.cfg('servers.yaml')}` ติดตั้งเครื่องใหม่ด้วยคำสั่ง `uv run sozo server setup`")
        with gr.Row():
            server = gr.Dropdown([], label="เครื่อง")
            probe = gr.Button("ตรวจเครื่อง")
        server_result = gr.Markdown()

    gr.Markdown("### คิวงาน")
    board = gr.HTML()
    with gr.Row():
        job = gr.Dropdown([], label="งาน", scale=3)
        stop = gr.Button("ยกเลิกงาน", variant="stop")
        again = gr.Button("ทำใหม่ (งานที่พัง)")
    log = gr.Textbox(label="log ล่าสุด", lines=12, max_lines=12, interactive=False, autoscroll=True)

    def job_choices():
        return [(f"{KINDS[j['kind']]} {j.get('run') or ''} · {STATUS[j['status']]}", j["id"]) for j in reversed(queue.all())][:30]

    def first_load():
        profiles, versions = ws.profiles(), list(reversed(ds.versions()))
        value = profiles[0] if profiles else None
        cfg = ws.servers()
        jobs = job_choices()
        old = [r["id"] for r in reversed(runs.all()) if r["kind"] == "train"]
        return {profile: gr.Dropdown(profiles, value=value), previous: gr.Dropdown(old, value=None),
                text: ws.profile_path(value).read_text(encoding="utf-8") if value else "",
                version: gr.Dropdown([(f"{v['name']} ({len(v['items'])} ภาพ) {v['note']}", v["name"]) for v in versions],
                                     value=versions[0]["name"] if versions else None),
                server: gr.Dropdown(list(cfg["servers"]), value=cfg["target"]), board: jobs_html(ws),
                job: gr.Dropdown(jobs, value=jobs[0][1] if jobs else None)}

    def on_previous(run_id):
        if not run_id:
            return gr.skip(), gr.skip(), gr.skip()
        r = runs.get(run_id)
        return (runs.dir(run_id) / "profile.yaml").read_text(encoding="utf-8"), r["dataset"], r["profile_name"]

    @friendly
    def on_check(body, ver, test_):
        if not ver:
            raise SozoError("ยังไม่มี dataset ให้เลือก บันทึกเวอร์ชันที่หน้า Dataset ก่อน")
        p = parse_profile(ws, body)
        stops, warns = preflight(ws, p, ver, test_)
        items = [i for i in ds.version(ver)["items"] if i["style"] == p["style"]]
        steps = -(-len(items) // p["train"]["batch_size"]) * p["train"]["epochs"]
        lines = [f"<span class=sozo-bad>ต้องแก้ก่อน: {s}</span>" for s in stops] + [f"เตือน: {w}" for w in warns]
        lines.append(f"{len(items)} ภาพ ({', '.join(f'{f} {n}' for (f,), n in count_by(items, 'furniture').items())}) "
                     f"× {p['train']['epochs']} epoch = {steps} steps")
        if not stops:
            lines.append("<span class=sozo-ok>เริ่มเทรนได้</span>")
        return "\n\n".join(lines)

    @friendly
    def on_go(body, prof, ver, name_, why_, test_):
        message = on_check(body, ver, test_)
        if "ต้องแก้ก่อน" in message:
            gr.Warning("ยังเริ่มไม่ได้ ดูสิ่งที่ต้องแก้ใต้ปุ่มตรวจ", title="ยังไม่พร้อม")
            return message, gr.skip(), gr.skip()
        run = runs.create_training(body, prof or "custom", ver, name_, why_)
        jobs = queue.add_training(run, test_)
        gr.Info(f"ส่ง {run['id']} เข้าคิวแล้ว ปิดหน้านี้ได้ งานทำต่อเอง")
        return message, jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_baseline(style, test_):
        run = runs.create_baseline(style)
        jobs = queue.add_test(run, quick=test_ == "quick")
        gr.Info(f"ส่ง {run['id']} เข้าคิวแล้ว")
        return jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_save(name_, body):
        path = new_profile(ws, name_, body)
        gr.Info(f"บันทึก {path.name} แล้ว")
        return gr.Dropdown(ws.profiles(), value=path.stem)

    @friendly
    def on_probe(name_):
        return "\n".join(f"- {'✓' if ok else '✗'} {t}" for ok, t in Target(ws, name_).check())

    def show_log(job_id):
        path = queue.log_path(job_id) if job_id else None
        if not path:
            return ""
        body = path.read_text(encoding="utf-8", errors="replace")[-6000:] if path.exists() else ""
        error = queue.get(job_id)["error"]
        return body + (f"\n\n{error}" if error else "") or "ยังไม่มี log"

    def tick(job_id):
        return jobs_html(ws), show_log(job_id), gr.Dropdown(job_choices())

    @friendly
    def act(fn, job_id):
        if not job_id:
            raise SozoError("เลือกงานก่อน")
        fn(job_id)
        return jobs_html(ws)

    demo.load(first_load, None, [profile, previous, text, version, server, board, job], show_progress="hidden")
    profile.input(lambda n: ws.profile_path(n).read_text(encoding="utf-8"), profile, text)
    previous.input(on_previous, previous, [text, version, profile])
    save.click(on_save, [save_name, text], profile)
    check.click(on_check, [text, version, test], result)
    go.click(on_go, [text, profile, version, name, why, test], [result, board, job])
    base_go.click(on_baseline, [base_style, base_test], [board, job])
    probe.click(on_probe, server, server_result)
    stop.click(lambda j: act(queue.cancel, j), job, board)
    again.click(lambda j: act(queue.retry, j), job, board)
    job.change(show_log, job, log, show_progress="hidden")
    gr.Timer(3).tick(tick, job, [board, log, job], show_progress="hidden")
