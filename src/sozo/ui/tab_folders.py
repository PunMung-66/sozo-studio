"""Folders: put images in folders, move them, take them out, delete them"""

from __future__ import annotations

from html import escape

import gradio as gr

from ..config import SozoError, Workspace
from ..dataset import FOLDER_TYPES, NO_FOLDER, STAGES, Dataset, short_id, stage
from ..images import thumbnail
from .common import SHOW_QUESTION, friendly, megabytes

ALL = "All images"


def build(ws: Workspace, demo: gr.Blocks, tab: gr.Tab) -> None:
    ds = Dataset(ws)
    ids, picked = gr.State([]), gr.State([])
    with gr.Row():
        with gr.Column(scale=1, min_width=230):
            folder = gr.Radio([ALL], value=ALL, label="Folder", elem_classes="sozo-list")
            with gr.Accordion("New folder", open=False):
                new_name = gr.Textbox(label="Name", placeholder="nightstand")
                is_test = gr.Checkbox(label="This folder is for test images", info="Its photos cannot be in any other folder, and versions never use them")
                create = gr.Button("Make the folder", variant="primary")
            with gr.Accordion("Rename or delete this folder", open=False, visible=False) as change:
                rename_to = gr.Textbox(label="New name")
                rename = gr.Button("Rename")
                remove = gr.Button("Delete the folder", variant="stop")
                gr.Markdown("Deleting a folder keeps its images.")
        with gr.Column(scale=4, min_width=420):
            with gr.Row(equal_height=True):
                heading = gr.Markdown("### All images")
                pick_all = gr.Button("Pick all", size="sm", scale=0, min_width=100)
                clear = gr.Button("Clear", size="sm", scale=0, min_width=100)
            gallery = gr.Gallery(columns=4, height=640, elem_classes="sozo-4", label="Click images to pick them", allow_preview=False, object_fit="cover")
        with gr.Column(scale=1, min_width=250):
            count = gr.Markdown("### Nothing picked")
            with gr.Group(visible=False) as details:
                photo = gr.Image(show_label=False, interactive=False, height=220, buttons=[])
                new_id = gr.Textbox(label="Image ID", info="For example T0012. Type only T to get the next free number.", max_lines=1)
                save_id = gr.Button("Save the ID", variant="primary")
                about = gr.HTML(padding=True, elem_classes="sozo-about")
            target = gr.Dropdown([], label="Move to folder")
            move = gr.Button("Move", variant="primary")
            take_out = gr.Button("Take out of the folder")
            ask = gr.Button("Delete images", variant="stop")
            with gr.Group(visible=False, elem_classes="sozo-question") as confirm:
                question = gr.Markdown(container=True)
                sure = gr.Button("Yes, delete them for good", variant="stop")
                cancel = gr.Button("Cancel")

    def folder_choices(items, folders):
        counts = {}
        for i in items:
            counts[i.get("folder")] = counts.get(i.get("folder"), 0) + 1
        return [(f"{ALL} ({len(items)})", ALL), (f"{NO_FOLDER} ({counts.get(None, 0)})", NO_FOLDER),
                *[(f"{n} ({counts.get(n, 0)}){' · test' if k == 'test' else ''}", n) for n, k in folders.items()]]

    def pictures(items, chosen, sets):
        return [(thumbnail(ws, i["image"], i["mask"]),
                 f"{'✓ ' if i['id'] in chosen else ''}{short_id(i)} · {sets[i['id']][0][0] if i['id'] in sets else i.get('folder') or 'no folder'}") for i in items]

    def details_view(chosen, items, sets):
        """Everything about the picked image. Hidden while more than one is picked, so the buttons below stay close."""
        if len(chosen) != 1:
            return {details: gr.Group(visible=False)}
        i = next(x for x in items if x["id"] == chosen[0])
        w, h = i["raw_size"]
        used = ", ".join(v["name"] for v in ds.versions() if any(x["id"] == i["id"] for x in v["items"]))
        rows = [("Style", i["style"]), ("Furniture", i["furniture"] or "-"), ("Caption", i["caption"] or "-"), ("Status", STAGES[stage(i)]),
                ("Folder", i.get("folder") or NO_FOLDER), ("Test set", ", ".join(n for n, _ in sets.get(i["id"], [])) or "-"),
                ("Versions", used or "-"), ("Photo", f"{i['source']} ({w} × {h})"), ("Added", i["created"][:16])]
        return {details: gr.Group(visible=True), photo: thumbnail(ws, i["image"], i["mask"]), new_id: short_id(i),
                about: "".join(f"<p><b>{k}</b> {escape(v)}</p>" for k, v in rows)}

    def view(where=ALL, chosen=()):
        items, folders, sets = ds.items(), ds.folders(), ds.in_test_sets()
        where = where if where in (ALL, NO_FOLDER, *folders) else ALL
        shown = [i for i in reversed(items) if where == ALL or (i.get("folder") or NO_FOLDER) == where]
        names = [i["id"] for i in shown]
        chosen = [i for i in chosen if i in names]
        n = len(chosen)
        real = where in folders
        kind = f"  \n{FOLDER_TYPES[folders[where]]}" if real else ""
        return {folder: gr.Radio(folder_choices(items, folders), value=where), heading: f"### {where}{kind}", ids: names, picked: chosen,
                gallery: pictures(shown, set(chosen), sets), count: f"### {n} image{'s' if n != 1 else ''} picked" if n else "### Nothing picked",
                target: gr.Dropdown([(f"{f}{' (test)' if k == 'test' else ''}", f) for f, k in folders.items()]),
                change: gr.Accordion(visible=real), rename_to: where if real else "", confirm: gr.Group(visible=False),
                **details_view(chosen, items, sets)}

    screen = [folder, heading, ids, picked, gallery, count, target, change, rename_to, confirm, details, photo, new_id, about]

    def on_pick(where, names, chosen, evt: gr.SelectData):
        name = names[evt.index]
        return view(where, [i for i in chosen if i != name] if name in chosen else [*chosen, name])

    @friendly
    def on_save_id(where, chosen, text):
        if len(chosen) != 1:
            raise SozoError("Pick one image first")
        item = ds.change_id(chosen[0], text)
        if item["id"] == chosen[0]:
            gr.Info(f"The ID is still {short_id(item)}")
        else:
            gr.Info(f"{chosen[0]} is now {item['id']}")
        return view(where, [item["id"]])

    @friendly
    def on_create(name, test):
        made = ds.create_folder(name, "test" if test else "train")
        gr.Info(f"Made the folder {made}")
        return {**view(ALL), new_name: "", is_test: False, target: gr.Dropdown(list(ds.folders()), value=made)}

    @friendly
    def on_rename(where, name):
        return view(ds.rename_folder(where, name))

    @friendly
    def on_remove(where):
        ds.delete_folder(where)
        gr.Info(f"Deleted the folder {where}. Its images are in {NO_FOLDER}.")
        return view(NO_FOLDER)

    @friendly
    def on_move(where, chosen, to):
        if not to:
            raise SozoError("Choose the folder to move to")
        touched = ds.move(chosen, to)
        gr.Info(f"Moved {len(chosen)} to {to}")
        if touched:
            gr.Warning(f"These are test images now, so they were taken out of {', '.join(touched)}.", title="Versions changed")
        return view(where)

    @friendly
    def on_take_out(where, chosen):
        ds.move(chosen, None)
        gr.Info(f"{len(chosen)} now in {NO_FOLDER}")
        return view(where)

    @friendly
    def on_ask(chosen):
        if not chosen:
            raise SozoError("Pick some images first")
        ds.check_deletable(chosen)
        in_versions = {i["id"] for v in ds.versions() for i in v["items"]} & set(chosen)
        text = (f"### Delete {len(chosen)} image{'s' if len(chosen) > 1 else ''}?\n{', '.join(chosen[:12])}{' ...' if len(chosen) > 12 else ''}\n\n"
                f"This deletes the **original photos**, the cropped images, the masks and the captions. You get back {megabytes(ds.images_size(chosen))}. "
                "<span class=sozo-bad>You cannot undo this.</span>")
        if shared := ds.shares_photo(chosen):
            text += f"\n\n{', '.join(shared[:5])}: another image uses the same original photo, so that photo stays."
        if in_versions:
            text += f"\n\n{len(in_versions)} of them are in a version. The version keeps its own cropped image, so it still works."
        return gr.Group(visible=True), text

    @friendly
    def on_sure(where, chosen):
        freed = ds.delete_images(chosen)
        gr.Info(f"Deleted {len(chosen)} and got back {megabytes(freed)}")
        return view(where)

    demo.load(view, None, screen, show_progress="hidden")
    tab.select(view, [folder, picked], screen, show_progress="hidden")
    folder.input(lambda f: view(f), folder, screen, show_progress="hidden")
    gallery.select(on_pick, [folder, ids, picked], screen, show_progress="hidden")
    pick_all.click(lambda f, names: view(f, names), [folder, ids], screen, show_progress="hidden")
    clear.click(lambda f: view(f), folder, screen, show_progress="hidden")
    gr.on([save_id.click, new_id.submit], on_save_id, [folder, picked, new_id], screen, concurrency_id="edit-image", concurrency_limit=1)
    create.click(on_create, [new_name, is_test], [*screen, new_name, is_test])
    rename.click(on_rename, [folder, rename_to], screen)
    remove.click(on_remove, folder, screen)
    move.click(on_move, [folder, picked, target], screen)
    take_out.click(on_take_out, [folder, picked], screen)
    ask.click(on_ask, picked, [confirm, question]).then(None, js=SHOW_QUESTION)
    cancel.click(lambda: gr.Group(visible=False), None, confirm)
    sure.click(on_sure, [folder, picked], screen)
