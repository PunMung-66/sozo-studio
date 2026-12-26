from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import Dataset, count_by
from ..jobs import KINDS, STATUS, Queue, preflight
from ..remote import Target
from ..runs import Runs, new_profile, parse_profile
from ..vocab import Vocab
from .common import banner, friendly, jobs_html

TESTS = [("Full test (all seeds)", "full"), ("Quick test (one seed)", "quick"), ("No test", "none")]


def build(ws: Workspace, demo: gr.Blocks) -> None:
    ds, runs, queue = Dataset(ws), Runs(ws), Queue(ws)
    banner(ws)
    gr.Markdown("# Train")
    with gr.Tab("Train"):
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    profile = gr.Dropdown([], label="Profile")
                    previous = gr.Dropdown([], label="Or start from the settings of an old run", value=None)
                text = gr.Code(language="yaml", label="Training settings (edit here; the file does not change until you save)", lines=24)
                with gr.Row():
                    save_name = gr.Textbox(label="Save as a profile named", placeholder="japandi-r32")
                    save = gr.Button("Save profile")
            with gr.Column(scale=2):
                version = gr.Dropdown([], label="Dataset")
                name = gr.Textbox(label="Run name (empty = the profile name)")
                why = gr.Textbox(label="What are you trying in this run?", placeholder="Rank from 16 to 32")
                test = gr.Radio(TESTS, value="full", label="After training")
                check = gr.Button("Check before training")
                result = gr.Markdown()
                go = gr.Button("Start training", variant="primary", size="lg")
    with gr.Tab("Baseline test"):
        gr.Markdown("Generate the test images with plain SDXL and no adapter. Do this once per style, so you can see whether training really helps.")
        with gr.Row():
            base_style = gr.Dropdown(list(Vocab.load(ws).styles), label="Style", value=next(iter(Vocab.load(ws).styles)))
            base_test = gr.Radio(TESTS[:2], value="full", label="Test type")
            base_go = gr.Button("Start the baseline test", variant="primary")
    with gr.Tab("Training server"):
        gr.Markdown(f"Change the IP or user, or add a server, in `{ws.cfg('servers.yaml')}`. Set up a new server with `uv run sozo server setup`.")
        with gr.Row():
            server = gr.Dropdown([], label="Server")
            probe = gr.Button("Check the server")
        server_result = gr.Markdown()

    gr.Markdown("### Job queue")
    board = gr.HTML()
    with gr.Row():
        job = gr.Dropdown([], label="Job", scale=3)
        stop = gr.Button("Cancel the job", variant="stop")
        again = gr.Button("Run again (failed jobs)")
    log = gr.Textbox(label="Latest log", lines=12, max_lines=12, interactive=False, autoscroll=True)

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
                version: gr.Dropdown([(f"{v['name']} ({len(v['items'])} images) {v['note']}", v["name"]) for v in versions],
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
            raise SozoError("There is no dataset to choose yet. Save a version on the Dataset page first.")
        p = parse_profile(ws, body)
        stops, warns = preflight(ws, p, ver, test_)
        items = [i for i in ds.version(ver)["items"] if i["style"] == p["style"]]
        steps = -(-len(items) // p["train"]["batch_size"]) * p["train"]["epochs"]
        lines = [f"<span class=sozo-bad>Fix first: {s}</span>" for s in stops] + [f"Warning: {w}" for w in warns]
        lines.append(f"{len(items)} images ({', '.join(f'{f} {n}' for (f,), n in count_by(items, 'furniture').items())}) "
                     f"× {p['train']['epochs']} epoch = {steps} steps")
        if not stops:
            lines.append("<span class=sozo-ok>Ready to train</span>")
        return "\n\n".join(lines)

    @friendly
    def on_go(body, prof, ver, name_, why_, test_):
        message = on_check(body, ver, test_)
        if "Fix first" in message:
            gr.Warning("Cannot start yet. See what to fix under the check button.", title="Not ready")
            return message, gr.skip(), gr.skip()
        run = runs.create_training(body, prof or "custom", ver, name_, why_)
        jobs = queue.add_training(run, test_)
        gr.Info(f"{run['id']} is in the queue. You can close this page; the job keeps going.")
        return message, jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_baseline(style, test_):
        run = runs.create_baseline(style)
        jobs = queue.add_test(run, quick=test_ == "quick")
        gr.Info(f"{run['id']} is in the queue")
        return jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_save(name_, body):
        path = new_profile(ws, name_, body)
        gr.Info(f"Saved {path.name}")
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
        return body + (f"\n\n{error}" if error else "") or "No log yet"

    def tick(job_id):
        return jobs_html(ws), show_log(job_id), gr.Dropdown(job_choices())

    @friendly
    def act(fn, job_id):
        if not job_id:
            raise SozoError("Choose a job first")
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
