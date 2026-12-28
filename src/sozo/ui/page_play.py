from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace
from ..images import crop_square, mask_box, open_photo
from ..jobs import STATUS, Queue
from ..runs import Runs
from ..testsets import parse_seeds
from ..vocab import Vocab
from .common import banner, friendly
from .mask_editor import drawn_mask, editor_value, mask_editor


def build(ws: Workspace, demo: gr.Blocks) -> None:
    queue, runs = Queue(ws), Runs(ws)
    usual_seed = ws.studio["generation"]["seeds"][0]
    banner(ws)
    gr.Markdown("# Playground\nTry your own image with the adapters you choose. This does not count as a test score.")
    photo, area, waiting = gr.State(None), gr.State(None), gr.State("")
    with gr.Row():
        with gr.Column(scale=3):
            upload = gr.Image(label="Room image", type="filepath", sources=["upload", "clipboard"], height=160)
            with gr.Column(visible=False) as editor:
                gr.Markdown("Drag a box over the area to change")
                canvas = mask_editor()
        with gr.Column(scale=2):
            style = gr.Dropdown([("None", "")], value="", label="Style (added to the start of the prompt)")
            prompt = gr.Textbox(label="prompt", lines=3, placeholder="nightstand, dark wood body, gold metal handles")
            adapters = gr.Dropdown([], label="Adapters (choose several to compare)", multiselect=True)
            with gr.Row():
                seeds = gr.Textbox(value=str(usual_seed), label="Seeds", info="1 picture per seed for each adapter, for example 42, 123")
                scale = gr.Slider(0, 1.5, 1, step=0.05, label="Adapter strength")
            go = gr.Button("Generate", variant="primary", size="lg")
            state = gr.Markdown()
    result = gr.Gallery(label="Result", columns=3, height="auto", object_fit="contain")
    past = gr.Dropdown([], label="Earlier results")

    def history():
        done = [j for j in reversed(queue.all()) if j["kind"] == "play" and j["status"] == "done"]
        return gr.Dropdown([(f"{j['created']} · {j['prompt'][:70]}", j["id"]) for j in done], value=None)

    @friendly
    def on_upload(path):
        im = crop_square(open_photo(path), ws.studio["dataset"]["size"])
        return im, None, gr.Column(visible=True), editor_value(path, im)

    @friendly
    def on_draw(path, evt: gr.EventData):
        if evt.key != path:       # drawn on the photo before this one
            return gr.skip()
        mask = drawn_mask(evt.mask)
        return mask if mask_box(mask) else None

    @friendly
    def on_go(im, mask, text, style_, chosen, seeds_, scale_):
        if im is None or mask is None:
            raise SozoError("Upload an image and drag a box over the area to change first")
        job = queue.add_play(im, mask, text, style_, chosen, parse_seeds(seeds_, []) or [usual_seed], scale_)
        return job["id"], "Added to the queue"

    def tick(job_id):
        if not job_id:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        if not queue.exists(job_id):
            return "", "This job was deleted", gr.skip(), history()
        j = queue.get(job_id)
        if j["status"] == "done":
            return "", "Done", queue.play_images(j), history()
        if j["status"] in ("queued", "running"):
            busy = f" {j['done']}/{j['total']}" if j["total"] else ""
            return job_id, f"{STATUS[j['status']]} {j['stage']}{busy}", gr.skip(), gr.skip()
        return "", f"<span class=sozo-bad>{STATUS[j['status']]} {j['error']}</span>", gr.skip(), gr.skip()

    demo.load(lambda: (gr.Dropdown(c := runs.adapter_choices(), value=[c[1][1]] if len(c) > 1 else ["none"]), history(),
                       gr.Dropdown([("None", ""), *(s := list(Vocab.load(ws).styles))], value=s[0])),
              None, [adapters, past, style], show_progress="hidden")
    in_turn = {"concurrency_id": "play-area", "concurrency_limit": 1}       # a mask drawn just before Generate counts
    upload.upload(on_upload, upload, [photo, area, editor, canvas], **in_turn)
    canvas.draw(on_draw, upload, area, show_progress="hidden", trigger_mode="multiple", **in_turn)
    go.click(on_go, [photo, area, prompt, style, adapters, seeds, scale], [waiting, state], **in_turn)
    past.input(lambda j: queue.play_images(queue.get(j)), past, result)
    gr.Timer(2).tick(tick, waiting, [waiting, state, result, past], show_progress="hidden")
