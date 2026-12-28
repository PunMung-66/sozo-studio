"""Clean dataset images: size check -> add images -> choose the part to keep -> box and caption"""

from __future__ import annotations

from html import escape

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import NO_FOLDER, STAGES, Dataset, now, short_id, split_id, stage, training_caption
from ..images import crop_preview, crop_square, load_object, open_photo, thumbnail
from ..qwen import Qwen
from ..vocab import Vocab
from .common import friendly
from .mask_editor import drawn_mask, editor_value, mask_editor

ALL = "All"


def mark(item: dict) -> str:
    """Which image is open. The ID alone is not enough: it can go to another image after a delete or a change of ID."""
    return f"{item['id']}|{item['raw']}|{item['created']}"


def build(ws: Workspace, demo: gr.Blocks, tab: gr.Tab) -> None:
    ds, size = Dataset(ws), ws.studio["dataset"]["size"]

    alerts = gr.HTML()
    with gr.Group():
        with gr.Row():
            files = gr.File(label="Add images: drop them here, any size or shape, more than one is fine", file_count="multiple", file_types=["image"], height=250, scale=3)
            with gr.Column(scale=1):
                new_style = gr.Dropdown([], label="Style")
                letter = gr.Dropdown([], value="", label="Letters in front of the ID", allow_custom_value=True,
                                     info="T gives T0001, T0002, ... You can type others.")
                add = gr.Button("Add images", variant="primary")
    with gr.Row():
        with gr.Column(scale=2, min_width=280):
            show = gr.Dropdown([(ALL, ALL), *[(v, k) for k, v in STAGES.items()]], value=ALL, label="Show")
            gallery = gr.Gallery(columns=2, height=860, label="Choose an image", allow_preview=False, object_fit="cover")
            draft_all = gr.Button("Draft captions with Qwen for every image without one")
        with gr.Column(scale=5, min_width=420):
            current, ids = gr.State(""), gr.State([])
            title = gr.Markdown("Choose an image on the left to start")
            with gr.Column(visible=False) as editor:
                gr.Markdown("### Choose the part to keep")
                with gr.Row():
                    whole = gr.Image(label="Only the bright square is kept", interactive=False, height=300, buttons=[], scale=3)
                    square = gr.Image(label=f"Result: 1:1, {size} × {size}", interactive=False, height=300, buttons=[], scale=2)
                with gr.Row(equal_height=True):
                    position = gr.Slider(0, 1, 0.5, step=0.01, label="Position (0 left/top, 1 right/bottom)")
                    zoom = gr.Slider(1, 3, 1, step=0.05, label="Zoom")
                    recrop = gr.Button("Save this part")
                gr.Markdown("If the part changes, draw the box again.")
                gr.Markdown("### Box and caption\nDrag a box around the furniture. Erase the part that is wrong. Every change is saved at once.")
                canvas = mask_editor()
                with gr.Row():
                    kind = gr.Dropdown([], value=None, label="Furniture", scale=1)
                    caption = gr.Textbox(label="Caption (also the test prompt if this image is in a test set)", lines=2,
                                         placeholder="nightstand, dark wood body, gold metal handles", scale=3)
                check = gr.Markdown(container=True)
                with gr.Row():
                    draft = gr.Button("Draft with Qwen")
                    keep = gr.Button("Save for now")
                    approve = gr.Button("Approve and go to the next image", variant="primary")
                with gr.Accordion("More: teach another piece of furniture", open=False):
                    with gr.Row(equal_height=True):
                        other = gr.Dropdown([], value=None, label="Use this image to teach another piece of furniture")
                        duplicate = gr.Button("Make a new item from this image")

    def opened(marked):
        """The image that is open here, if it still is the same one"""
        name = marked.split("|")[0]
        try:
            if mark(item := ds.get(name)) == marked:
                return item
        except SozoError:
            pass
        raise SozoError(f"{name} was deleted or got another ID. Choose the image again on the left.")

    def letter_list(value):
        return gr.Dropdown([("No letters (0001)", ""), *[(x, x) for x in ds.letters()]], value=value or "")

    def alerts_html():
        found, newest = ds.size_alerts()
        if not newest:
            return ""
        images = {i["id"] for i, _ in found}
        if not found:
            return f"<div class=sozo-good>Size check: your {newest} newest image{'s are' if newest > 1 else ' is'} fine. Every image is saved as 1:1, {size} × {size}.</div>"
        fine = newest - len(images)
        lines = "".join(f"<li><b>{i['id']}</b> ({escape(i['source'])}) {escape(text)}</li>" for i, text in found[:12])
        more = f"<p>and {len(found) - 12} more</p>" if len(found) > 12 else ""
        return (f"<div class=sozo-banner><strong>Size check: {len(images)} of your {newest} newest images need{'s' if len(images) == 1 else ''} a look</strong>"
                f"<ul>{lines}</ul>{more}{f'The other {fine} are fine. ' if fine > 1 else 'The other one is fine. ' if fine else ''}"
                f"Every image is saved as 1:1, {size} × {size}.</div>")

    def listing(filter_):
        items = [i for i in reversed(ds.items()) if filter_ == ALL or stage(i) == filter_]
        pics = [(thumbnail(ws, i["image"], i["mask"]), f"{short_id(i)} · {STAGES[stage(i)]}") for i in items]
        return {gallery: pics, ids: [i["id"] for i in items], alerts: alerts_html()}

    def caption_note(item, furn, text):
        if not furn:
            return "<span class=sozo-bad>Choose the furniture first</span>"
        lines = [f"<span class=sozo-bad>{escape(w)}</span>" for w in Vocab.load(ws).parse(furn, text)[1]] or ["<span class=sozo-ok>Every word is in the word list</span>"]
        return "<br>".join(lines) + f"<br>Text used in training: `{training_caption({**item, 'caption': text})}`"

    def crop_view(item, pos, zoom_):
        photo = open_photo(ws.data / item["raw"])
        return crop_preview(photo, pos, zoom_), crop_square(photo, 512, pos, zoom_)

    def heading(item):
        w, h = item["raw_size"]
        where = item.get("folder") or NO_FOLDER
        return f"### {item['id']}  \n{item['style']} · {STAGES[stage(item)]} · folder: {where} · from {item['source']} ({w} × {h})"

    def view(item):
        im = load_object(ws, item["image"])
        mask = load_object(ws, item["mask"]) if item["mask"] else None
        big, small = crop_view(item, item["crop"]["position"], item["crop"]["zoom"])
        furn = item["furniture"] or None
        return {title: heading(item), editor: gr.Column(visible=True), canvas: editor_value(mark(item), im, mask), kind: furn, caption: item["caption"],
                check: caption_note(item, furn, item["caption"]), whole: big, square: small, position: item["crop"]["position"],
                zoom: item["crop"]["zoom"], current: mark(item)}

    screen = [title, editor, canvas, kind, caption, check, whole, square, position, zoom, current]
    both = [gallery, ids, alerts]

    def closed(text="Choose an image on the left to start"):
        return {title: text, editor: gr.Column(visible=False), current: ""}

    @friendly
    def on_add(paths, style, front, filter_):
        if not paths:
            raise SozoError("Choose image files first")
        front, number = split_id(front or "")
        if number is not None:
            raise SozoError("Write only letters here. The numbers run by themselves.")
        added, bad, batch = [], [], now()
        for p in paths:
            try:
                added.append(ds.import_photo(p, style, batch=batch, letter=front))
            except SozoError as exc:
                bad.append(str(exc))
        if bad:
            gr.Warning("<br>".join(escape(b) for b in bad), title=f"Files skipped: {len(bad)}")
        if added:
            gr.Info(f"Images added: {len(added)} ({', '.join(i['id'] for i in added[:4])}{', ...' if len(added) > 4 else ''}). They are in All images on the Folders tab.")
        return {**listing(filter_), files: None, letter: letter_list(front), **(view(added[0]) if added else {})}

    @friendly
    def on_select(names, evt: gr.SelectData):
        return view(ds.get(names[evt.index]))

    @friendly
    def on_crop(item_id, pos, zoom_):
        return crop_view(opened(item_id), pos, zoom_) if item_id else (gr.skip(), gr.skip())

    @friendly
    def on_draw(item_id, filter_, evt: gr.EventData):
        """Save the mask to the image it was drawn on. Only the title changes, so what is being typed stays."""
        item = ds.set_mask(opened(evt.key)["id"], drawn_mask(evt.mask))
        return {**({title: heading(item)} if evt.key == item_id else {}), **listing(filter_)}

    @friendly
    def on_type(item_id, furn, text):
        return caption_note(opened(item_id), furn, text) if item_id else ""

    @friendly
    def on_draft(item_id, furn):
        item = {**opened(item_id), "furniture": furn}
        if not item["mask"] or not furn:
            raise SozoError("Choose the furniture and draw the box first, so Qwen knows what to look at")
        text = Qwen(ws).draft_caption(ws, item)       # shown in the text box first; the old caption stays until you save
        return text, caption_note(item, furn, text)

    @friendly
    def on_save(item_id, furn, text, filter_):
        item = ds.set_caption(opened(item_id)["id"], text, furniture=furn)
        gr.Info("Saved")
        shown = view(item)
        shown.pop(canvas)       # it is saved already, and Undo must go on working
        return {**shown, **listing(filter_)}

    @friendly
    def on_approve(item_id, furn, text, filter_):
        name = opened(item_id)["id"]
        ds.set_caption(name, text, approve=True, furniture=furn)
        left = [i["id"] for i in reversed(ds.items()) if stage(i) != "ready"]
        after = [i for i in left if i < name] or left
        done = closed("### All images are approved  \nPut them in folders on the Folders tab, then make a version")
        return {**listing(filter_), **(view(ds.get(after[0])) if after else done)}

    @friendly
    def on_recrop(item_id, pos, zoom_, filter_):
        old = opened(item_id)
        item = ds.recrop(old["id"], pos, zoom_)
        gr.Info("Saved. Draw the box again." if old["mask"] and not item["mask"] else "Saved")
        return {**view(item), **listing(filter_)}

    @friendly
    def on_duplicate(item_id, furn, filter_):
        if not furn:
            raise SozoError("Choose the furniture first")
        return {**view(ds.copy_for(opened(item_id)["id"], furn)), **listing(filter_)}

    @friendly
    def on_draft_all(filter_, progress=gr.Progress()):
        todo = [i for i in ds.items() if i["mask"] and i["furniture"] and not i["caption"]]
        if not todo:
            raise SozoError("There are no images with a box and furniture but no caption")
        qwen = Qwen(ws)
        for n, item in enumerate(todo):
            progress((n, len(todo)), desc=item["id"])
            text = qwen.draft_caption(ws, item)
            if not opened(mark(item))["caption"]:       # someone typed one while we waited: keep it
                ds.set_caption(item["id"], text, draft=True)
        gr.Info(f"Captions drafted: {len(todo)}. Check and approve them one by one.")
        return listing(filter_)

    def on_open(filter_, item_id, style, front):
        """The open image may have been moved or deleted on another tab, and the word list may have changed."""
        words = Vocab.load(ws)
        lists = {new_style: gr.Dropdown(list(words.styles), value=style if style in words.styles else next(iter(words.styles))),
                 kind: gr.Dropdown(list(words.furniture)), other: gr.Dropdown(list(words.furniture)), letter: letter_list(front)}
        try:
            return {**lists, **listing(filter_), **({title: heading(opened(item_id))} if item_id else {})}
        except SozoError:
            return {**lists, **listing(filter_), **closed()}

    show.change(listing, show, both, show_progress="hidden")
    gr.on([demo.load, tab.select], on_open, [show, current, new_style, letter], [*both, *screen, new_style, other, letter], show_progress="hidden")
    add.click(on_add, [files, new_style, letter, show], [*both, files, letter, *screen])
    gallery.select(on_select, ids, screen, show_progress="hidden")
    gr.on([position.release, zoom.release], on_crop, [current, position, zoom], [whole, square], show_progress="hidden")
    # these change the same image, so they wait for each other: a mask drawn just before a click is saved first
    in_turn = {"concurrency_id": "edit-image", "concurrency_limit": 1}
    recrop.click(on_recrop, [current, position, zoom, show], [*screen, *both], **in_turn)
    canvas.draw(on_draw, [current, show], [title, *both], show_progress="hidden", trigger_mode="multiple", **in_turn)
    gr.on([caption.input, kind.input], on_type, [current, kind, caption], check, show_progress="hidden", trigger_mode="always_last")
    draft.click(on_draft, [current, kind], [caption, check])
    keep.click(on_save, [current, kind, caption, show], [*screen, *both], **in_turn)
    approve.click(on_approve, [current, kind, caption, show], [*screen, *both], **in_turn)
    duplicate.click(on_duplicate, [current, other, show], [*screen, *both])
    draft_all.click(on_draft_all, show, both)
