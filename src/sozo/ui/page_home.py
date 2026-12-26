from __future__ import annotations

from html import escape

import gradio as gr

from .. import evalset
from ..config import SozoError, Workspace
from ..dataset import STAGES, Dataset, stage
from ..runs import Runs
from ..vocab import Vocab
from .common import banner, jobs_html


def next_steps(ws: Workspace) -> list[str]:
    """สิ่งที่ควรทำต่อ เรียงตามลำดับ pipeline"""
    ds, runs = Dataset(ws), Runs(ws)
    items, versions, out = ds.items(), ds.versions(), []
    stages = [stage(i) for i in items]
    if not items:
        out.append("[เพิ่มภาพเทรน](/dataset) เริ่มจากภาพห้องที่มีเฟอร์นิเจอร์ในสไตล์ที่ต้องการ")
    for key, verb in (("mask", "วาดกรอบ"), ("caption", "ทำ caption"), ("review", "ตรวจ caption")):
        if n := stages.count(key):
            out.append(f"[{verb}](/dataset) ยังเหลือ {n} ภาพ")
    if miss := evalset.missing_rooms(ws):
        out.append(f"[เพิ่มภาพห้องสำหรับเทส](/dataset) ยังขาด {len(miss)} ห้อง")
    ready = [i for i in items if stage(i) == "ready"]
    if ready and (not versions or ds._key(versions[-1]["items"]) != ds._key(ready)):
        out.append(f"[บันทึก dataset เป็นเวอร์ชันใหม่](/dataset) มี {len(ready)} ภาพพร้อมเทรน")
    done = runs.all()
    if versions and not miss and not any(r["kind"] == "baseline" and r.get("test") for r in done):
        out.append("[เทส baseline](/train) เพื่อให้มีคะแนนไว้เทียบ")
    if versions and not any(r["kind"] == "train" for r in done):
        out.append("[เริ่มเทรนรอบแรก](/train)")
    return out or ["ดู[รีพอร์ต](/report)ว่ารอบล่าสุดอ่อนตรงไหน แล้วเก็บภาพเรื่องนั้นเพิ่ม"]


def cards(ws: Workspace) -> str:
    ds, runs = Dataset(ws), Runs(ws)
    items, versions, done = ds.items(), ds.versions(), runs.all()
    ready = sum(stage(i) == "ready" for i in items)
    out = [("ภาพพร้อมเทรน", f"{ready}/{len(items)}", " · ".join(f"{STAGES[s]} {n}" for s in ("mask", "caption", "review")
                                                       if (n := sum(stage(i) == s for i in items))) or "ครบแล้ว"),
           ("dataset ล่าสุด", versions[-1]["name"] if versions else "-", f"{len(versions[-1]['items'])} ภาพ" if versions else "ยังไม่ได้บันทึก")]
    for style in Vocab.load(ws).styles:
        if best := runs.best(style):
            base = runs.baseline_for(best)
            diff = f"{best['test']['score'] - base['test']['score']:+.1f} จาก baseline" if base else "ยังไม่มี baseline"
            out.append((f"ดีที่สุดของ {style}", f"{best['test']['score']}%", f"{best['id']} · {diff}"))
    out.append(("รอบเทรนทั้งหมด", str(sum(r["kind"] == "train" for r in done)), ""))
    return "<div class=sozo-cards>" + "".join(
        f"<div class=sozo-card><span>{escape(a)}</span><b>{escape(b)}</b><span>{escape(c)}</span></div>" for a, b, c in out) + "</div>"


def servers_md(ws: Workspace) -> str:
    try:
        name, s = ws.server()
        where = f"{s.get('user')}@{s.get('host')}" if s.get("type", "ssh") == "ssh" else "เครื่องนี้"
        return f"เครื่องเทรนตอนนี้: **{name}** ({where}) เปลี่ยนได้ที่ `{ws.cfg('servers.yaml')}`"
    except SozoError as exc:
        return f"เครื่องเทรน: {exc}"


def build(ws: Workspace, demo: gr.Blocks) -> None:
    banner(ws)
    gr.Markdown("# Sozo Studio")
    top = gr.HTML()
    gr.Markdown("### ทำอะไรต่อ")
    steps = gr.Markdown(elem_classes="sozo-next")
    gr.Markdown("### งานล่าสุด")
    jobs = gr.HTML()
    server = gr.Markdown()

    def refresh():
        return cards(ws), "\n".join(f"{n}. {s}" for n, s in enumerate(next_steps(ws), 1)), jobs_html(ws, 6), servers_md(ws)

    out = [top, steps, jobs, server]
    demo.load(refresh, None, out, show_progress="hidden")
    gr.Timer(5).tick(refresh, None, out, show_progress="hidden")
