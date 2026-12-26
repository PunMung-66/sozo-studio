"""The Sozo Studio web page: one place that leads to every page"""

from __future__ import annotations

import gradio as gr

from ..config import SozoError, Workspace
from ..jobs import Queue
from . import page_dataset, page_home, page_play, page_report, page_train
from .common import CSS, THEME


def build(ws: Workspace) -> gr.Blocks:
    with gr.Blocks(title="Sozo Studio") as demo:
        page_home.build(ws, demo)
    for name, path, page in (("Dataset", "/dataset", page_dataset), ("Train", "/train", page_train),
                             ("Playground", "/playground", page_play), ("Report", "/report", page_report)):
        with demo.route(name, path):
            page.build(ws, demo)
    return demo


def launch(ws: Workspace, host: str | None = None, port: int | None = None) -> None:
    web = ws.studio["web"]
    host, port = host or web["host"], port or web["port"]
    stop = Queue(ws).start_background()
    print(f"Open http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}  (Ctrl+C to stop)")
    if host == "0.0.0.0":
        print("Anyone on the same network can open this page, and it has no password")
    try:
        build(ws).launch(server_name=host, server_port=port, theme=THEME, css=CSS, allowed_paths=[str(ws.root)],
                         ssr_mode=False, quiet=True, footer_links=[], show_error=True)
    except OSError as exc:
        raise SozoError(f"Cannot use port {port} ({exc}). Try --port 7861.") from None
    finally:
        stop.set()
