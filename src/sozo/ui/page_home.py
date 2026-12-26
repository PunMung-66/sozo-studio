from __future__ import annotations

from html import escape

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import STAGES, Dataset, stage
from ..runs import Runs
from ..testsets import TestSets
from ..vocab import Vocab
from .common import banner, jobs_html


def next_steps(ws: Workspace) -> list[str]:
    """What to do next, in pipeline order"""
    ds, runs = Dataset(ws), Runs(ws)
    items, versions, sets, out = ds.items(), ds.versions(), TestSets(ws).all(), []
    stages = [stage(i) for i in items]
    if not items:
        out.append("[Add images](/dataset): start with room photos that show furniture in the style you want")
    for key, verb in (("mask", "Draw boxes"), ("caption", "Write captions"), ("review", "Check captions")):
        if n := stages.count(key):
            out.append(f"[{verb}](/dataset): {n} left")
    if n := sum(not i.get("folder") for i in items):
        out.append(f"[Put images in folders](/dataset): {n} have no folder yet")
    if items and not any(t["images"] for t in sets):
        out.append("[Choose your test images](/dataset): make a test folder and a test set before the first training, because an image the model has trained on cannot be a test image")
    if any(stage(i) == "ready" and not ds.is_test(i) for i in items) and not any(v["status"] == "ready" for v in versions):
        out.append("[Make a version and mark it Ready to train](/dataset)")
    done = runs.all()
    if any(t["images"] for t in sets) and not any(r["kind"] == "baseline" and r["tests"] for r in done):
        out.append("[Test plain SDXL](/train) so you have a score to compare with")
    if any(v["status"] == "ready" for v in versions) and not any(r["kind"] == "train" for r in done):
        out.append("[Start your first training run](/train)")
    return out or ["Look at the [report](/report) to see where the last run is weak, then collect more images for that"]


def cards(ws: Workspace) -> str:
    ds, runs = Dataset(ws), Runs(ws)
    items, versions, done = ds.items(), ds.versions(), runs.all()
    ready = sum(stage(i) == "ready" for i in items)
    out = [("Images approved", f"{ready}/{len(items)}", " · ".join(f"{STAGES[s]}: {n}" for s in ("mask", "caption", "review")
                                                       if (n := sum(stage(i) == s for i in items))) or "All done"),
           ("Newest dataset", versions[-1]["name"] if versions else "-", f"{len(versions[-1]['items'])} images" if versions else "Not saved yet")]
    for style in Vocab.load(ws).styles:
        if best := runs.best(style):
            run, key = best
            t = run["tests"][key]
            base = runs.baseline_for(run, t)
            diff = f"{t['score'] - base[0]['tests'][base[1]]['score']:+.1f} vs plain SDXL" if base else "plain SDXL not tested yet"
            out.append((f"Best {style} run", f"{t['score']}%", f"{run['id']} · {t['name']} · {diff}"))
    out.append(("Training runs", str(sum(r["kind"] == "train" for r in done)), ""))
    return "<div class=sozo-cards>" + "".join(
        f"<div class=sozo-card><span>{escape(a)}</span><b>{escape(b)}</b><span>{escape(c)}</span></div>" for a, b, c in out) + "</div>"


def servers_md(ws: Workspace) -> str:
    try:
        name, s = ws.server()
        where = "this computer" if s.get("type", "ssh") != "ssh" else f"{s.get('user')}@{s['host']}" if s.get("host") else "no IP set yet"
        return f"Training server: **{name}** ({where}). Change it in `{ws.cfg('servers.yaml')}`."
    except SozoError as exc:
        return f"Training server: {exc}"


def build(ws: Workspace, demo: gr.Blocks) -> None:
    banner(ws)
    gr.Markdown("# Sozo Studio")
    top = gr.HTML()
    gr.Markdown("### What to do next")
    steps = gr.Markdown(elem_classes="sozo-next")
    gr.Markdown("### Latest jobs")
    jobs = gr.HTML()
    server = gr.Markdown()

    def refresh():
        return cards(ws), "\n".join(f"{n}. {s}" for n, s in enumerate(next_steps(ws), 1)), jobs_html(ws, 6), servers_md(ws)

    out = [top, steps, jobs, server]
    demo.load(refresh, None, out, show_progress="hidden")
    gr.Timer(5).tick(refresh, None, out, show_progress="hidden")
