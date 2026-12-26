from __future__ import annotations

import gradio as gr

from .. import report
from ..config import SozoError, Workspace
from ..jobs import STATUS
from ..runs import Runs
from ..scoring import METRICS
from ..vocab import Vocab
from .common import banner, friendly

ALL = "All styles"


def build(ws: Workspace, demo: gr.Blocks) -> None:
    runs = Runs(ws)
    banner(ws)
    gr.Markdown("# Report\nEvery run and test, newest first. Click one to download its adapter or report.")
    with gr.Row(equal_height=True):
        style = gr.Radio([ALL, *Vocab.load(ws).styles], value=ALL, label="Style", scale=3)
        everything = gr.DownloadButton("Download all as CSV", scale=1)
    chosen, keys = gr.State(None), gr.State([])
    table = gr.Dataframe(headers=["Job", "Prompt match", "SSIM", "LPIPS", "Test set", "Images", "Config", "Version", "Test code", "Date"],
                         interactive=False, wrap=True, label="Click a row to open it", show_label=True, max_height=560,
                         column_widths=["16%", "13%", "7%", "7%", "12%", "8%", "11%", "8%", "9%", "9%"])
    gr.Markdown("**Prompt match** and **SSIM**: higher is better. **LPIPS**: lower is better.  \nCompare scores only between jobs with the same **test code**. It changes when the test images, questions, seeds or picture settings change.")
    with gr.Column(visible=False) as detail:
        title = gr.Markdown()
        big = gr.HTML()
        with gr.Row():
            adapter = gr.DownloadButton("Download adapter", variant="primary")
            html = gr.DownloadButton("Download HTML")
            csv = gr.DownloadButton("Download CSV")
        gr.Markdown("The HTML file has every picture next to the original room, so people can judge the quality by eye. The CSV file has one row per picture.")
        with gr.Accordion("Config used for training", open=False):
            config = gr.Code(language="yaml", show_label=False, interactive=False)

    def number(v, digits=3):
        return f"{v:.{digits}f}" if v is not None else "-"

    def refresh(style_):
        rows, names = [], []
        for r in runs.all():
            if style_ not in (ALL, r["style"]):
                continue
            about = [report.config_name(r), r["dataset"] or "-"]
            for k, t in r["tests"].items():
                score = f"{t['score']}%{' (quick)' if t['quick'] else ''}{' fake' if t['fake'] else ''}"
                rows.append([r["id"], score, number(t["ssim"]), number(t["lpips"]), t["name"], t["images"], *about, t["fingerprint"], t["time"][:16]])
                names.append([r["id"], k])
            if not r["tests"]:
                rows.append([r["id"], "Not tested" if r["status"] == "done" else STATUS[r["status"]], "-", "-", "-", "-", *about, "-", r["created"][:16]])
                names.append([r["id"], ""])
        order = sorted(range(len(rows)), key=lambda n: rows[n][-1], reverse=True)
        return {table: [rows[n] for n in order], keys: [names[n] for n in order], detail: gr.Column(visible=False),
                everything: gr.DownloadButton(value=str(report.csv_all(ws)))}

    @friendly
    def on_open(names, evt: gr.SelectData):
        row = evt.row_value         # the table may be sorted by the reader, so find the row by what it says
        for run_id, key in names:
            r = runs.get(run_id)
            t = r["tests"].get(key)
            if run_id == row[0] and (t is None or (t["name"], t["fingerprint"], t["time"][:16]) == (row[4], row[8], row[9])):
                return show(r, key, t)
        raise SozoError("Open the page again to see the newest list")

    def show(r, key, t):
        text = f"## {r['id']}\n"
        cards = []
        if t:
            base = runs.baseline_for(r, t)
            text += f"{t['name']} · {t['rooms'] or '-'} test images, {t['images']} pictures · seeds {', '.join(map(str, t.get('seeds', []))) or '-'}"
            diff = f"{t['score'] - base[0]['tests'][base[1]]['score']:+.1f} vs plain SDXL" if base else "Qwen answers the questions about each picture"
            cards = [("Prompt match", f"{t['score']}%", diff), (METRICS["ssim"], number(t["ssim"]), "How much the room outside the box looks the same. Higher is better."),
                     (METRICS["lpips"], number(t["lpips"]), "How different the room outside the box looks to a person. Lower is better.")]
            if t["fake"]:
                text += "  \n<span class=sozo-bad>This score comes from a fake checker. It is only for trying the system.</span>"
            if t.get("metrics_error"):
                text += f"  \n<span class=sozo-bad>SSIM and LPIPS could not be measured: {t['metrics_error']}</span>"
        else:
            text += "Not tested yet. You can test it on the Train page."
        if r["profile"]:
            text += (f"  \nConfig: **{report.config_name(r)}** · dataset {r['dataset']} ({r['images']} images) · started from {r.get('start_from') or 'plain SDXL'}"
                     + (f"  \n{r['note']}" if r["note"] else ""))
        body = "".join(f"<div class=sozo-card><span>{a}</span><b>{b}</b><span>{c}</span></div>" for a, b, c in cards)
        file = runs.dir(r["id"]) / "adapter.safetensors"
        path = runs.dir(r["id"]) / "profile.yaml"
        return {detail: gr.Column(visible=True), chosen: [r["id"], key], title: text, big: f"<div class=sozo-cards>{body}</div>",
                adapter: gr.DownloadButton(value=str(runs.download(r)), interactive=True) if file.exists() else gr.DownloadButton(interactive=False),
                html: gr.DownloadButton(value=str(report.write(ws, r["id"], key))),
                csv: gr.DownloadButton(value=str(report.csv_test(ws, r["id"], key)), interactive=True) if t else gr.DownloadButton(interactive=False),
                config: path.read_text(encoding="utf-8") if path.exists() else "# Plain SDXL has no training config"}

    first = [table, keys, detail, everything]
    demo.load(refresh, style, first, show_progress="hidden")
    style.change(refresh, style, first, show_progress="hidden")
    table.select(on_open, keys, [detail, chosen, title, big, adapter, html, csv, config])
