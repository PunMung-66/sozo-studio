from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace
from ..images import box_mask, clean_box, crop_square, open_photo, overlay
from ..jobs import STATUS, Queue
from ..runs import Runs
from ..vocab import Vocab
from .common import banner, friendly


def build(ws: Workspace, demo: gr.Blocks) -> None:
    queue, runs, styles = Queue(ws), Runs(ws), list(Vocab.load(ws).styles)
    banner(ws)
    gr.Markdown("# Playground\nลองภาพของตัวเองกับ adapter ที่เลือก ไม่นับเป็นคะแนนเทส")
    photo, box, corner, waiting = gr.State(None), gr.State(None), gr.State(None), gr.State("")
    with gr.Row():
        with gr.Column(scale=3):
            upload = gr.Image(label="ภาพห้อง", type="filepath", sources=["upload", "clipboard"], height=160)
            canvas = gr.Image(label="คลิก 2 มุมเพื่อเลือกบริเวณ", type="pil", interactive=False, height=520, buttons=[], visible=False)
        with gr.Column(scale=2):
            style = gr.Dropdown([("ไม่ใส่", ""), *styles], value=styles[0], label="สไตล์ (เติมหน้า prompt ให้เอง)")
            prompt = gr.Textbox(label="prompt", lines=3, placeholder="nightstand, dark wood body, gold metal handles")
            adapters = gr.Dropdown([], label="adapter (เลือกหลายตัวเพื่อเทียบ)", multiselect=True)
            with gr.Row():
                count = gr.Slider(1, 4, 1, step=1, label="กี่ภาพต่อ adapter")
                scale = gr.Slider(0, 1.5, 1, step=0.05, label="น้ำหนัก adapter")
            go = gr.Button("สร้างภาพ", variant="primary", size="lg")
            state = gr.Markdown()
    result = gr.Gallery(label="ผล", columns=3, height="auto", object_fit="contain")
    past = gr.Dropdown([], label="ผลที่เคยลอง")

    def history():
        done = [j for j in reversed(queue.all()) if j["kind"] == "play" and j["status"] == "done"]
        return gr.Dropdown([(f"{j['created']} · {j['prompt'][:70]}", j["id"]) for j in done], value=None)

    @friendly
    def on_upload(path):
        im = crop_square(open_photo(path), ws.studio["dataset"]["size"])
        return im, None, None, gr.Image(im, visible=True)

    @friendly
    def on_click(im, first, evt: gr.SelectData):
        if first is None:
            return evt.index, None, overlay(im, point=evt.index)
        b = clean_box(first, evt.index, im.width)
        return None, b, overlay(im, box_mask(im.size, b))

    @friendly
    def on_go(im, b, text, style_, chosen, n, scale_):
        if im is None or b is None:
            raise SozoError("อัปโหลดภาพและคลิก 2 มุมเลือกบริเวณก่อน")
        job = queue.add_play(im, box_mask(im.size, b), text, style_, chosen, [42, 123, 2024, 7][:int(n)], scale_)
        return job["id"], "เข้าคิวแล้ว"

    def tick(job_id):
        if not job_id:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        j = queue.get(job_id)
        if j["status"] == "done":
            return "", "เสร็จแล้ว", queue.play_images(j), history()
        if j["status"] in ("queued", "running"):
            busy = f" {j['done']}/{j['total']}" if j["total"] else ""
            return job_id, f"{STATUS[j['status']]} {j['stage']}{busy}", gr.skip(), gr.skip()
        return "", f"<span class=sozo-bad>{STATUS[j['status']]} {j['error']}</span>", gr.skip(), gr.skip()

    demo.load(lambda: (gr.Dropdown(c := runs.adapter_choices(), value=[c[1][1]] if len(c) > 1 else ["none"]), history()),
              None, [adapters, past], show_progress="hidden")
    upload.upload(on_upload, upload, [photo, box, corner, canvas])
    canvas.select(on_click, [photo, corner], [corner, box, canvas], show_progress="hidden")
    go.click(on_go, [photo, box, prompt, style, adapters, count, scale], [waiting, state])
    past.input(lambda j: queue.play_images(queue.get(j)), past, result)
    gr.Timer(2).tick(tick, waiting, [waiting, state, result, past], show_progress="hidden")
