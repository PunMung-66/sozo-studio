"""Things every page uses"""

from __future__ import annotations

import functools
from html import escape

import gradio as gr

from ..config import SozoError, Workspace
from ..jobs import ACTIVE, KINDS, STATUS, Queue

CSS = """
.gradio-container{max-width:1240px!important;width:100%!important;margin:auto!important}
.gradio-container main{width:100%!important;max-width:100%!important}
.sozo-banner{background:#fdf0d5;color:#5b3a00;border:1px solid #e8c98a;border-radius:8px;padding:8px 14px}
.sozo-banner strong{color:inherit!important}
.sozo-banner ul{margin:6px 0 6px 18px;list-style:disc}.sozo-banner b{color:inherit!important}
.sozo-good{background:#ddf3e7;color:#1f6b4a;border-radius:8px;padding:8px 14px}
.sozo-list .wrap{flex-direction:column;align-items:stretch}
.sozo-3 .grid-container{grid-template-columns:repeat(3,minmax(0,1fr))!important}.sozo-4 .grid-container{grid-template-columns:repeat(4,minmax(0,1fr))!important}.sozo-6 .grid-container{grid-template-columns:repeat(6,minmax(0,1fr))!important}
.sozo-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
.sozo-card{border:1px solid var(--border-color-primary);border-radius:10px;padding:14px 16px;background:var(--block-background-fill)}
.sozo-card b{display:block;font-size:28px;line-height:1.25;font-variant-numeric:tabular-nums}
.sozo-card span{color:var(--body-text-color-subdued);font-size:14px}
.sozo-next{border-left:0;font-size:16px;line-height:1.7}
.sozo-job{display:grid;grid-template-columns:minmax(200px,1.3fr) 90px 2fr;gap:12px;padding:8px 0;border-bottom:1px solid var(--border-color-primary);align-items:center}
.sozo-job progress{width:100%;height:8px;accent-color:#f97316}
.sozo-bad{color:#c0392b}.dark .sozo-bad{color:#ff8a7a}
.sozo-about{background:var(--block-background-fill)!important;font-size:14px;line-height:1.5;overflow-wrap:anywhere}.sozo-about p{margin:0 0 4px}.sozo-about b{color:var(--body-text-color-subdued);font-weight:500}
.sozo-4 .thumbnail-item.selected{border-color:var(--border-color-primary)!important;box-shadow:none!important}
.sozo-ok{color:#2e7d5b}.dark .sozo-ok{color:#7fd1ae}
@media(max-width:640px){.sozo-job{grid-template-columns:1fr}}
footer{display:none!important}
"""
THEME = gr.themes.Soft(primary_hue="orange", neutral_hue="stone",
                       font=["Noto Sans Thai", "Leelawadee UI", "system-ui", "sans-serif"],
                       font_mono=["ui-monospace", "Consolas", "monospace"])


def friendly(fn):
    """Show our own errors as a clear message, and leave the page as it is (a raised error would cover every output with 'Error').

    Only for functions that a button calls. A function that another one calls must raise, or the caller goes on.
    """
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SozoError as exc:
            gr.Warning(str(exc), title="That did not work", duration=15)
            return gr.skip()
    return inner


def megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 1e5 else f"{size / 1e3:.0f} KB"


# A question can open below the part of the page you see. Then it looks as if the button did nothing.
SHOW_QUESTION = "() => setTimeout(() => document.querySelector('.sozo-question:not(.hide)')?.scrollIntoView({block: 'center', behavior: 'smooth'}), 150)"


def banner(ws: Workspace) -> None:
    if ws.is_example:
        gr.HTML("<div class=sozo-banner><strong>EXAMPLE</strong> Example data, kept apart from your real data. "
                "Only for trying things out.</div>")


def jobs_html(ws: Workspace, limit: int = 8, only_active: bool = False) -> str:
    jobs = Queue(ws).all()
    active = [j for j in jobs if j["status"] in ACTIVE]
    rest = [] if only_active else [j for j in reversed(jobs) if j["status"] not in ACTIVE]
    rows = ""
    for j in (active + rest)[:limit]:
        bar = f"<progress max={j['total']} value={j['done']}></progress>{j['done']}/{j['total']}" if j["status"] == "running" and j["total"] else ""
        text = f"<span class=sozo-bad>{escape(j['error'])}</span>" if j["error"] else escape(j["stage"]) if j["status"] == "running" else ""
        kind = KINDS[j["kind"]] + (f" ({escape(j['set_name'])}{', quick' if j['quick'] else ''})" if j.get("set_name") else "")
        rows += (f"<div class=sozo-job><div><strong>{kind}</strong> {escape(j.get('run') or '')}</div>"
                 f"<div>{STATUS[j['status']]}</div><div>{text} {bar}</div></div>")
    return rows or "<p>No jobs in the queue</p>"
