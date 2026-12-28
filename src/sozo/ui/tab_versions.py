"""Versions: choose folders, leave out single images, say if it can be used for training, copy or delete"""

from __future__ import annotations

import threading

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import NO_FOLDER, STATUSES, Dataset, count_by, short_id, stage
from ..images import thumbnail
from ..remote import Target
from .common import SHOW_QUESTION, friendly, megabytes


def build(ws: Workspace, demo: gr.Blocks, tab: gr.Tab) -> None:
    ds = Dataset(ws)
    current, ids, out = gr.State(""), gr.State([]), gr.State([])
    with gr.Row(equal_height=True):
        gr.Markdown("A version is the list of images you train on. Only versions marked **Ready to train** show on the Train page.")
        new = gr.Button("New version", variant="primary", scale=0, min_width=170)
    table = gr.Dataframe(headers=["Version", "Status", "Images", "Used by", "Note", "Can you edit it?"], interactive=False, wrap=True,
                         label="Click a version to open it", show_label=True)
    with gr.Column(visible=False) as editor:
        title = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=1, min_width=230):
                folders = gr.CheckboxGroup([], label="1. Choose folders", elem_classes="sozo-list")
            with gr.Column(scale=4, min_width=420):
                gallery = gr.Gallery(columns=6, height=420, elem_classes="sozo-6", label="2. Click an image to leave it out or put it back", allow_preview=False, object_fit="cover")
        with gr.Row(equal_height=True):
            status = gr.Radio([(v, k) for k, v in STATUSES.items()], label="3. Can it be used for training?", scale=2)
            note = gr.Textbox(label="Note", placeholder="What did you add or change? Or why is it not for training?", scale=2)
        with gr.Row():
            save = gr.Button("Save", variant="primary")
            copy = gr.Button("Copy to a new version")
            ask = gr.Button("Delete", variant="stop")
    with gr.Group(visible=False, elem_classes="sozo-question") as confirm:
        question = gr.Markdown(container=True)
        with gr.Row(equal_height=True):
            typed = gr.Textbox(label="Type the version name to confirm")
            cancel = gr.Button("Cancel")
            sure = gr.Button("Delete the version for good", variant="stop")

    def rows():
        out_ = []
        for v in reversed(ds.versions()):
            used = ds.used_by(v["name"])
            out_.append([v["name"], STATUSES[v["status"]], len(v["items"]), f"{len(used)} run{'s' if len(used) > 1 else ''}" if used else "No run", v["note"],
                         "Locked, a run used it" if used else "Yes"])
        return out_

    def pictures(items, left_out):
        return [(thumbnail(ws, i["image"], i["mask"]), f"{short_id(i)} · {'OUT' if i['id'] in left_out else 'in'}") for i in items]

    def view(name=""):
        try:
            v = ds.version(name)
        except SozoError:
            return {table: rows(), current: "", editor: gr.Column(visible=False), confirm: gr.Group(visible=False)}
        used = ds.used_by(name)
        types = ds.folders()
        ready = [i for i in ds.items() if stage(i) == "ready"]
        names = [*[f for f, k in types.items() if k != "test"], NO_FOLDER]
        choices = [(f"{f} ({sum((i.get('folder') or NO_FOLDER) == f for i in ready)})", f) for f in names]
        items = v["items"] if used else ds.candidates(v["folders"]) or v["items"]
        left = [] if used else v["left_out"]
        about = ", ".join(f"{s} {f} {n}" for (s, f), n in sorted(count_by(v["items"], "style", "furniture").items()))
        text = f"### {name}  \n{len(v['items'])} images" + (f" ({about})" if about else "")
        if used:
            text += f"  \nLocked, because {', '.join(used[:4])} used it, so old results stay true. You can still change the status and note, copy it or delete it."
        else:
            text += "  \nOnly approved images are here. Saving takes the box and caption each image has now."
        return {table: rows(), current: name, editor: gr.Column(visible=True), title: text, ids: [i["id"] for i in items], out: left,
                folders: gr.CheckboxGroup(choices, value=[f for f in v["folders"] if f in names], interactive=not used),
                gallery: pictures(items, set(left)), status: v["status"], note: v["note"], confirm: gr.Group(visible=False), typed: ""}

    screen = [table, current, editor, title, ids, out, folders, gallery, status, note, confirm, typed]

    def on_table(evt: gr.SelectData):
        return view(evt.row_value[0])

    def on_folders(chosen, left):
        items = ds.candidates(chosen)
        return [i["id"] for i in items], pictures(items, set(left))

    def on_toggle(name, chosen, names, left, evt: gr.SelectData):
        if ds.used_by(name):
            gr.Warning("This version is locked. Copy it to make changes.", title="Locked")
            return gr.skip(), gr.skip()
        one = names[evt.index]
        left = [i for i in left if i != one] if one in left else [*left, one]
        items = ds.candidates(chosen)
        if not items:
            gr.Warning("Choose the folders first", title="No folder")
            return gr.skip(), gr.skip()
        return left, pictures(items, set(left))

    @friendly
    def on_new():
        v = ds.create_version()
        return view(v["name"])

    @friendly
    def on_save(name, chosen, left, status_, note_):
        v = ds.version(name)
        if not chosen and v["items"] and not ds.used_by(name) and not v["folders"]:        # made before folders existed, or a copy of one
            v = ds.save_details(name, status_, note_)
        else:
            v = ds.save_version(name, chosen, [i for i in left if i in {c["id"] for c in ds.candidates(chosen)}], status_, note_)
        gr.Info(f"Saved {name} with {len(v['items'])} images")
        return view(name)

    @friendly
    def on_copy(name):
        v = ds.copy_version(name)
        gr.Info(f"Made {v['name']}")
        return view(v["name"])

    @friendly
    def on_ask(name):
        files, n = ds.version_files(name)
        size, total, used = ds.size_of(files), len(ds.version(name)["items"]), ds.used_by(name)
        text = (f"### Delete {name}?\n<span class=sozo-ok>Your original photos are never deleted here. Images that something else uses stay too.</span>\n\n"
                f"- Deleted: the cropped images and masks that only {name} uses ({n} of its {total} images, {megabytes(size)}), "
                "and the same files on the training server\n"
                f"- Kept: everything that another version, Clean dataset images or a test uses\n\n<span class=sozo-bad>You cannot undo this.</span>")
        if used:
            text += f"\n\n**{', '.join(used)}** used {name}. The adapter, config, scores and list of captions stay, but you cannot train on {name} again."
        return gr.Group(visible=True), text, ""

    def clean_server(files):
        try:
            Target(ws).erase_objects(files)
        except SozoError:
            pass            # the server is off. The files there are only copies, and are not used again.

    @friendly
    def on_sure(name, text):
        if text.strip() != name:
            raise SozoError(f"Type {name} to confirm")
        files, freed = ds.delete_version(name)
        threading.Thread(target=clean_server, args=(files,), daemon=True).start()
        gr.Info(f"Deleted {name} and got back {megabytes(freed)}")
        return view()

    demo.load(view, None, screen, show_progress="hidden")
    tab.select(view, current, screen, show_progress="hidden")
    table.select(on_table, None, screen, show_progress="hidden")
    folders.input(on_folders, [folders, out], [ids, gallery], show_progress="hidden")
    gallery.select(on_toggle, [current, folders, ids, out], [out, gallery], show_progress="hidden")
    new.click(on_new, None, screen)
    save.click(on_save, [current, folders, out, status, note], screen)
    copy.click(on_copy, current, screen)
    ask.click(on_ask, current, [confirm, question, typed]).then(None, js=SHOW_QUESTION)
    cancel.click(lambda: gr.Group(visible=False), None, confirm)
    sure.click(on_sure, [current, typed], screen)
