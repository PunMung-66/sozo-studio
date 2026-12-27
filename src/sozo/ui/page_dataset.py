from __future__ import annotations

import gradio as gr

from ..config import Workspace
from . import tab_folders, tab_images, tab_tests, tab_versions, tab_words
from .common import banner


def build(ws: Workspace, demo: gr.Blocks) -> None:
    """Every tab reads the newest data when it is opened, because the other tabs change it."""
    banner(ws)
    gr.Markdown("# Dataset")
    for name, part in (("Clean dataset images", tab_images), ("Folders", tab_folders), ("Versions", tab_versions), ("Test images", tab_tests),
                       ("Word list", tab_words)):
        with gr.Tab(name) as tab:
            part.build(ws, demo, tab)
