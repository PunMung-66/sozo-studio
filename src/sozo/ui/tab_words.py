"""Word list: edit vocab.yaml, and see which words Qwen may use"""

from __future__ import annotations

from html import escape

import gradio as gr

from .. import wordlist
from ..config import SozoError, Workspace
from ..qwen import allowed_words
from .common import friendly

HELP = """
| Part of the file | What it does |
|---|---|
| `colors` | Every color you can use |
| `materials` | Every material, and the colors that go with it. `[]` = never write a color with it, `any` = every color |
| `plural_parts` | Parts that need "are" in a question: "**Are** the handles gold?" |
| `furniture` | The parts of each piece of furniture. One part has `main: true`. `optional: true` = some do not have this part |
| `styles` | Words that are common in a style. The report uses them to split the score |

To add a color, put it in `colors` first. Then add it to the materials and parts that can have it (`any` already includes it).
"""


def build(ws: Workspace, demo: gr.Blocks, tab: gr.Tab) -> None:
    opened = gr.State("")
    gr.Markdown("This one file has every word for captions. Qwen looks at the picture and **chooses only from these words** when it drafts a caption. "
                "The same words are used for the caption check, the test questions and the list of styles and furniture.")
    with gr.Row():
        with gr.Column(scale=3, min_width=420):
            text = gr.Code(language="yaml", label="Word list (vocab.yaml)", lines=30, max_lines=30)
            state = gr.Markdown(container=True)
            with gr.Row():
                save = gr.Button("Save the word list", variant="primary")
                reload = gr.Button("Open the saved list again")
                first = gr.Button("Put back the original list")
        with gr.Column(scale=2, min_width=320):
            furniture = gr.Dropdown([], label="What Qwen can choose for")
            words = gr.Code(label="Words sent to Qwen with the picture", interactive=False, lines=8, wrap_lines=True)
            with gr.Accordion("How to read the file", open=True):
                gr.Markdown(HELP)
    out = [state, furniture, words]

    def look(body, chosen, before):
        try:
            vocab, odd = wordlist.check(ws, body)
        except SozoError as exc:
            return {state: f"<span class=sozo-bad>{escape(str(exc))}</span>"}
        chosen = chosen if chosen in vocab.furniture else next(iter(vocab.furniture))
        lines = ["<span class=sozo-ok>The word list is fine.</span> " + ("Saved." if body.rstrip() == before.rstrip() else "**Not saved yet.**")]
        if odd:
            lines.append(f"<span class=sozo-bad>{len(odd)} captions will have a word outside the list: {', '.join(odd[:8])}{' ...' if len(odd) > 8 else ''}.</span> They do not change by themselves.")
        return {state: "<br>".join(lines), furniture: gr.Dropdown(list(vocab.furniture), value=chosen), words: allowed_words(vocab, chosen)}

    def on_open(chosen):
        body = wordlist.read(ws)
        return {text: body, opened: body, **look(body, chosen, body)}

    def on_tab(body, before, chosen):
        """Coming back to this tab must not throw away what was typed."""
        return on_open(chosen) if body.rstrip() == before.rstrip() else look(body, chosen, before)

    @friendly
    def on_save(body, before, chosen):
        wordlist.save(ws, body, before)
        gr.Info("Saved. The next caption that Qwen drafts uses these words.")
        return on_open(chosen)

    def on_first(before, chosen):
        body = wordlist.original(ws)
        return {text: body, **look(body, chosen, before)}

    demo.load(on_open, furniture, [text, opened, *out], show_progress="hidden")
    tab.select(on_tab, [text, opened, furniture], [text, opened, *out], show_progress="hidden")
    gr.on([text.input, furniture.input], look, [text, furniture, opened], out, show_progress="hidden", trigger_mode="always_last")
    save.click(on_save, [text, opened, furniture], [text, opened, *out])
    reload.click(on_open, furniture, [text, opened, *out])
    first.click(on_first, [opened, furniture], [text, *out])
