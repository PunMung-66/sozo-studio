from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace, write_text
from ..dataset import Dataset, count_by
from ..jobs import KINDS, STATUS, Queue, preflight
from ..remote import Target
from ..runs import Runs, new_profile, parse_profile
from ..testsets import TestSets, parse_seeds
from ..vocab import Vocab
from .common import SHOW_QUESTION, banner, friendly, jobs_html

TESTS = [("Full test (every seed)", "full"), ("Quick test (first seed only)", "quick")]
PLAIN = ("Plain SDXL (new adapter)", "")


def build(ws: Workspace, demo: gr.Blocks) -> None:
    ds, runs, queue, sets = Dataset(ws), Runs(ws), Queue(ws), TestSets(ws)
    usual_seeds = ", ".join(map(str, ws.studio["generation"]["seeds"]))
    banner(ws)
    gr.Markdown("# Train")
    with gr.Tab("Train"):
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row():
                    profile = gr.Dropdown([], label="Config file")
                    previous = gr.Dropdown([], label="Or copy the config of an old run", value=None)
                text = gr.Code(language="yaml", label="Edit the config here. The file does not change until you save.", lines=24)
                with gr.Row():
                    save_here = gr.Button("Save changes to this file")
                    save_name = gr.Textbox(label="Or save as a new file named", placeholder="japandi-r32")
                    save = gr.Button("Save as a new file")
            with gr.Column(scale=2):
                version = gr.Dropdown([], label="Dataset version", info="Only versions marked Ready to train")
                start = gr.Dropdown([PLAIN], value="", label="Start from", info="Choose an old adapter to train it further. It becomes a new adapter, and the old one stays.")
                name = gr.Textbox(label="Run name (empty = the config name)")
                why = gr.Textbox(label="What are you trying in this run?", placeholder="Rank from 16 to 32")
                test_set = gr.Dropdown([], label="After training, run")
                with gr.Row():
                    test = gr.Radio(TESTS, value="full", label="Test type")
                    seeds = gr.Textbox(value=usual_seeds, label="Seeds", info="1 picture per seed for each test image")
                check = gr.Button("Check before training")
                result = gr.Markdown()
                go = gr.Button("Start training", variant="primary", size="lg")
    with gr.Tab("Test a finished run"):
        gr.Markdown("Test an adapter again or with another test set. Test **plain SDXL** once for each style too, so you can see if training really helps.")
        with gr.Row():
            what = gr.Dropdown([], label="Run")
            t_set = gr.Dropdown([], label="Test set")
        with gr.Row():
            t_test = gr.Radio(TESTS, value="full", label="Test type")
            t_seeds = gr.Textbox(value=usual_seeds, label="Seeds", info="1 picture per seed for each test image. Keep them the same to compare scores.")
        gr.Markdown("**Use holdout only once, at the end.** If you tune to it, it cannot show overfitting any more.")
        t_go = gr.Button("Start the test", variant="primary")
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
        remove = gr.Button("Delete the job", variant="stop")
    asked = gr.State("")
    with gr.Group(visible=False, elem_classes="sozo-question") as confirm:
        question = gr.Markdown(container=True)
        with gr.Row():
            cancel = gr.Button("Keep it")
            sure = gr.Button("Yes, delete the job", variant="stop")
    log = gr.Textbox(label="Latest log", lines=12, max_lines=12, interactive=False, autoscroll=True)

    def job_choices():
        return [(f"{KINDS[j['kind']]} {j.get('run') or ''} · {STATUS[j['status']]} · {j['created'][5:16]}", j["id"]) for j in reversed(queue.all())][:30]

    def first_load():
        profiles, versions = ws.profiles(), [v for v in reversed(ds.versions()) if v["status"] == "ready"]
        tests = [(t["name"], t["key"]) for t in sets.all()]
        first = next((t["key"] for t in sets.all() if t["use"] == "test"), "")
        adapters = [(r["id"], r["id"]) for r in reversed(runs.all()) if (runs.dir(r["id"]) / "adapter.safetensors").exists()]
        plain = [(f"Plain SDXL (no adapter), {s}", f"plain:{s}") for s in Vocab.load(ws).styles]
        value = profiles[0] if profiles else None
        cfg = ws.servers()
        jobs = job_choices()
        old = [r["id"] for r in reversed(runs.all()) if r["kind"] == "train"]
        return {test_set: gr.Dropdown([*tests, ("No test", "")], value=first), start: gr.Dropdown([PLAIN, *adapters], value=""),
                what: gr.Dropdown([*adapters, *plain], value=(adapters or plain)[0][1]), t_set: gr.Dropdown(tests, value=first or None),
                profile: gr.Dropdown(profiles, value=value), previous: gr.Dropdown(old, value=None),
                text: ws.profile_path(value).read_text(encoding="utf-8") if value else "",
                version: gr.Dropdown([(f"{v['name']} ({len(v['items'])} images) {v['note']}", v["name"]) for v in versions],
                                     value=versions[0]["name"] if versions else None),
                server: gr.Dropdown(list(cfg["servers"]), value=cfg["target"]), board: jobs_html(ws),
                job: gr.Dropdown(jobs, value=jobs[0][1] if jobs else None)}

    def on_previous(run_id):
        if not run_id:
            return gr.skip(), gr.skip(), gr.skip()
        r = runs.get(run_id)
        ready = [v["name"] for v in ds.versions() if v["status"] == "ready"]
        return ((runs.dir(run_id) / "profile.yaml").read_text(encoding="utf-8"), r["dataset"] if r["dataset"] in ready else gr.skip(),
                r["profile_name"] if r["profile_name"] in ws.profiles() else gr.skip())

    def checked(body, ver, from_, set_, seeds_):
        if not ver:
            raise SozoError("There is no version to choose yet. On the Dataset page, make one and mark it Ready to train.")
        p = parse_profile(ws, body)
        parse_seeds(seeds_, [])
        stops, warns = preflight(ws, p, ver, set_, from_)
        items = [i for i in ds.version(ver)["items"] if i["style"] == p["style"]]
        steps = -(-len(items) // p["train"]["batch_size"]) * p["train"]["epochs"]
        lines = [f"<span class=sozo-bad>Fix first: {s}</span>" for s in stops] + [f"Warning: {w}" for w in warns]
        lines.append(f"{len(items)} images ({', '.join(f'{f} {n}' for (f,), n in count_by(items, 'furniture').items())}) "
                     f"× {p['train']['epochs']} epoch = {steps} steps")
        if not stops:
            lines.append("<span class=sozo-ok>Ready to train</span>")
        return "\n\n".join(lines)

    @friendly
    def on_go(body, prof, ver, from_, name_, why_, set_, test_, seeds_):
        message = checked(body, ver, from_, set_, seeds_)
        if "Fix first" in message:
            gr.Warning("Cannot start yet. See what to fix under the check button.", title="Not ready")
            return message, gr.skip(), gr.skip()
        run = runs.create_training(body, prof or "custom", ver, name_, why_, from_)
        jobs = queue.add_training(run, set_, test_ == "quick", seeds_)
        gr.Info(f"{run['id']} is in the queue. You can close this page; the job keeps going.")
        return message, jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_test(run_id, set_, test_, seeds_):
        if not run_id or not set_:
            raise SozoError("Choose a run and a test set. You can make a test set on the Dataset page, Test images tab.")
        if stops := sets.problems(set_)[0]:
            raise SozoError(" ".join(stops))
        parse_seeds(seeds_, [])
        run = runs.baseline(run_id.split(":", 1)[1]) if run_id.startswith("plain:") else runs.get(run_id)
        jobs = queue.add_test(run, set_, test_ == "quick", seeds_)
        gr.Info(f"{run['id']} is in the queue")
        return jobs_html(ws), gr.Dropdown(job_choices(), value=jobs[0]["id"])

    @friendly
    def on_save(name_, body):
        path = new_profile(ws, name_, body)
        gr.Info(f"Saved {path.name}")
        return gr.Dropdown(ws.profiles(), value=path.stem)

    @friendly
    def on_save_here(name_, body):
        if not name_:
            raise SozoError("Choose a config file first, or save as a new file")
        parse_profile(ws, body)
        write_text(ws.profile_path(name_), body)
        gr.Info(f"Saved {name_}.yaml")

    @friendly
    def on_probe(name_):
        return "\n".join(f"- {'✓' if ok else '✗'} {t}" for ok, t in Target(ws, name_).check())

    def show_log(job_id):
        path = queue.log_path(job_id) if job_id else None
        if not path:
            return ""
        body = path.read_text(encoding="utf-8", errors="replace")[-6000:] if path.exists() else ""
        error = queue.get(job_id)["error"] if queue.exists(job_id) else ""
        return body + (f"\n\n{error}" if error else "") or "No log yet"

    @friendly
    def on_ask(job_id):
        if not job_id:
            raise SozoError("Choose a job first")
        jobs = queue.check_deletable(job_id)
        job_ = jobs[0]
        text = f"### Delete this job?\n{KINDS[job_['kind']]} {job_.get('run') or ''} · {STATUS[job_['status']]}\n\n"
        if len(jobs) > 1:
            text += f"The next steps cannot run without it, so they go too: {', '.join(KINDS[j['kind']] for j in jobs[1:])}.\n\n"
        if job_["kind"] == "play":
            text += "This also deletes its pictures from Playground."
        else:
            text += "This only takes it out of this list, with its log. The run, its adapter and its report stay."
        return gr.Group(visible=True), text, job_id

    @friendly
    def on_sure(job_id):
        n = queue.delete(job_id)
        gr.Info(f"Deleted {n} job{'s' if n > 1 else ''}")
        return gr.Group(visible=False), jobs_html(ws), gr.Dropdown(job_choices(), value=None), ""

    def tick(job_id):
        if job_id and not queue.exists(job_id):      # deleted on another page
            return jobs_html(ws), "", gr.Dropdown(job_choices(), value=None)
        return jobs_html(ws), show_log(job_id), gr.Dropdown(job_choices())

    @friendly
    def act(fn, job_id):
        if not job_id:
            raise SozoError("Choose a job first")
        fn(job_id)
        return jobs_html(ws)

    demo.load(first_load, None, [test_set, start, what, t_set, profile, previous, text, version, server, board, job], show_progress="hidden")
    profile.input(lambda n: ws.profile_path(n).read_text(encoding="utf-8"), profile, text)
    previous.input(on_previous, previous, [text, version, profile])
    save.click(on_save, [save_name, text], profile)
    save_here.click(on_save_here, [profile, text], None)
    check.click(friendly(checked), [text, version, start, test_set, seeds], result)
    go.click(on_go, [text, profile, version, start, name, why, test_set, test, seeds], [result, board, job])
    t_go.click(on_test, [what, t_set, t_test, t_seeds], [board, job])
    probe.click(on_probe, server, server_result)
    stop.click(lambda j: act(queue.cancel, j), job, board)
    again.click(lambda j: act(queue.retry, j), job, board)
    remove.click(on_ask, job, [confirm, question, asked]).then(None, js=SHOW_QUESTION)
    cancel.click(lambda: gr.Group(visible=False), None, confirm)
    sure.click(on_sure, asked, [confirm, board, job, log])
    job.change(show_log, job, log, show_progress="hidden")
    job.input(lambda: gr.Group(visible=False), None, confirm, show_progress="hidden")
    gr.Timer(3).tick(tick, job, [board, log, job], show_progress="hidden")
