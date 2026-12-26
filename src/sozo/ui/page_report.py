from __future__ import annotations

import gradio as gr

from .. import report
from ..config import SozoError, Workspace, read_json
from ..jobs import STATUS, Queue
from ..runs import Runs
from ..scoring import GROUPS, weakest
from ..vocab import Vocab
from .common import banner, friendly

ALL = "All styles"
SORTS = {"Lowest score first": False, "Highest score first": True}


def build(ws: Workspace, demo: gr.Blocks) -> None:
    runs = Runs(ws)
    banner(ws)
    gr.Markdown("# Report")
    style = gr.Radio([ALL, *Vocab.load(ws).styles], value=ALL, label="Style")
    table = gr.Dataframe(headers=["Run", "Score", "vs baseline", "Holdout", "Dataset", "Images", "Rank", "Epochs", "LR", "What was tried", "Status", "Test set"],
                         interactive=False, wrap=True, label="All runs")
    gr.Markdown("You can only compare scores between runs with the same **Test set** code")
    with gr.Row():
        run = gr.Dropdown([], label="Run", scale=3)
        which = gr.Radio([("Test", "test"), ("Holdout", "holdout")], value="test", label="Set", scale=1)
    headline = gr.Markdown()
    groups = gr.Dataframe(headers=["Group", "Item", "Score", "Baseline", "Difference", "Questions"], interactive=False, label="Scores by group", max_height=420)
    with gr.Row():
        order = gr.Radio(list(SORTS), value=list(SORTS)[0], label="Images")
        download = gr.DownloadButton("Download the HTML report")
    pics = gr.Gallery(columns=4, height="auto", label="Original room, then the generated images", object_fit="contain")
    with gr.Accordion("Holdout test (use once, at the end)", open=False):
        gr.Markdown("Holdout is for checking overfitting. If you look at it often and tune to it, it becomes just another test set. Use it only on the best run.")
        with gr.Row():
            confirm = gr.Textbox(label="Type the name of the chosen run to unlock")
            unlock = gr.Button("Run the holdout test", variant="stop")

    def rows(style_):
        out = []
        for r in reversed(runs.all()):
            if style_ not in (ALL, r["style"]):
                continue
            t, p = r.get("test"), r["profile"]
            base = runs.baseline_for(r) if r["kind"] == "train" else None
            score = f"{t['score']}%{' (quick)' if t['quick'] else ''}{' fake' if t['fake'] else ''}" if t else "-"
            out.append([r["id"], score, f"{t['score'] - base['test']['score']:+.1f}" if base else "-",
                        f"{r['holdout']['score']}%" if r.get("holdout") else "-", r["dataset"] or "-", r["images"] or "-",
                        *([p["lora"]["rank"], p["train"]["epochs"], p["train"]["learning_rate"]] if p else ["-"] * 3),
                        r["note"], STATUS[r["status"]], t["fingerprint"] if t else "-"])
        return out

    def refresh(style_):
        listed = [r for r in reversed(runs.all()) if style_ in (ALL, r["style"])]
        best = runs.best(style_) if style_ != ALL else None
        value = best["id"] if best else next((r["id"] for r in listed if r.get("test")), listed[0]["id"] if listed else None)
        return rows(style_), gr.Dropdown([r["id"] for r in listed], value=value)

    @friendly
    def show(run_id, set_, order_):
        nothing = [], [], gr.DownloadButton(interactive=False)
        if not run_id:
            return "No runs yet. Start on the Train page.", *nothing
        r, folder = runs.get(run_id), runs.dir(run_id) / set_
        s = read_json(folder / "scores.json")
        if not s or not r.get(set_):
            return f"### {run_id}\nNo score for this set yet (status: {STATUS[r['status']]})", *nothing
        base = runs.baseline_for(r, set_) if r["kind"] == "train" else None
        b = read_json(runs.dir(base["id"]) / set_ / "scores.json") if base else None
        text = f"### {run_id}: {s['score']}%"
        if base:
            text += f" ({s['score'] - b['score']:+.1f} vs {base['id']})"
        text += f"  \nAverage per prompt with the best seed: {s['best_of_seeds']}% · {s['images']} images · {s['questions']} questions"
        if s["unclear"]:
            text += f" · unclear Qwen answers: {s['unclear']}"
        if r[set_]["fake"]:
            text += "  \n<span class=sozo-bad>This score comes from a fake checker. It is only for trying the system.</span>"
        if weak := weakest(s):
            text += "  \nWeak points, collect more images for these: " + ", ".join(f"**{k}** {v}%" for k, v, _ in weak)
        body = []
        for g, title in GROUPS.items():
            for k, v in s["groups"].get(g, {}).items():
                x = b["groups"].get(g, {}).get(k) if b else None
                body.append([title, k, v["score"], x["score"] if x else None, round(v["score"] - x["score"], 1) if x else None, v["n"]])
        tasks = {t["id"]: t for t in read_json(folder / "tasks.json")}
        gallery, seen = [], set()
        for image_id, i in sorted(s["per_image"].items(), key=lambda kv: kv[1]["score"], reverse=SORTS[order_])[:24]:
            if tasks[image_id]["image"] not in seen:
                seen.add(tasks[image_id]["image"])
                gallery.append((str(ws.data / tasks[image_id]["image"]), "Original room"))
            wrong = " Failed: " + " / ".join(i["wrong"]) if i["wrong"] else ""
            gallery.append((str(folder / "images" / f"{image_id}.png"), f"{i['score']}% {i['prompt']}{wrong}"))
        return text, body, gallery, gr.DownloadButton(value=str(report.write(ws, run_id)), interactive=True)

    @friendly
    def on_unlock(run_id, typed):
        if not run_id or typed.strip() != run_id:
            raise SozoError(f"Type the exact run name first: {run_id}")
        r = runs.get(run_id)
        if r["kind"] == "train" and not r.get("adapter_sha"):
            raise SozoError("This run has not finished training")
        Queue(ws).add_test(r, "holdout")
        gr.Info("Holdout test added to the queue. Follow it on the Train page.")
        return ""

    views = [headline, groups, pics, download]
    demo.load(refresh, style, [table, run], show_progress="hidden")
    style.change(refresh, style, [table, run], show_progress="hidden")
    gr.on([run.change, which.change, order.change], show, [run, which, order], views, show_progress="hidden")
    demo.load(lambda: None, None, None).then(show, [run, which, order], views, show_progress="hidden")
    unlock.click(on_unlock, [run, confirm], confirm)
