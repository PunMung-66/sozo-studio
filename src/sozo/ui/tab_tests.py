"""Test images: named test sets, the images in them, and the questions Qwen answers about each image"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from ..config import SozoError, Workspace, write_text
from ..dataset import Dataset, short_id, stage
from ..images import thumbnail
from ..testsets import USES, TestSets, check_questions
from .common import friendly

ALL = "All test folders"


def to_rows(questions):
    return [[q["id"], q["text"], ", ".join(map(str, q["depends_on"]))] for q in questions]


def from_rows(rows, old):
    """Rows of the table -> questions. Rows without a number get the next free one."""
    known, out = {q["id"]: q for q in old}, []

    def whole(x):
        try:
            return int(float(x))
        except (TypeError, ValueError):
            return None

    top = max([whole(r[0]) or 0 for r in rows], default=0)
    for number, text, parents in rows:
        if not str(text or "").strip():
            continue
        if (qid := whole(number)) is None:
            qid = top = top + 1
        words = str(parents if parents is not None else "").replace(",", " ").split()
        if any(whole(w) is None for w in words if w.lower() not in ("none", "nan")):
            raise SozoError(f"Question {qid}: write the number of the question it depends on, or leave it empty")
        same = known.get(qid, {})
        keep = {k: same.get(k) for k in ("type", "part", "value")} if same.get("text") == str(text).strip() else {}
        out.append({"id": qid, "text": str(text).strip(), **keep, "depends_on": [whole(w) for w in words if w.lower() not in ("none", "nan")]})
    return out


def to_text(questions):
    """JSON with one question per block and short lists"""
    lines = ",\n".join("  " + json.dumps(q, ensure_ascii=False) for q in questions)
    return f"[\n{lines}\n]"


def build(ws: Workspace, demo: gr.Blocks, tab: gr.Tab) -> None:
    ds, sets = Dataset(ws), TestSets(ws)
    from_ids, from_picked, in_ids, image = gr.State([]), gr.State([]), gr.State([]), gr.State("")
    gr.Markdown("A test set is a list of test images. Make one for each style, and choose which one to run on the Train page. "
                "The images come from folders of the type **Test images** (Folders tab). The caption of each image is its test prompt.")
    with gr.Row():
        current = gr.Radio([], label="Test set", elem_classes="sozo-list", scale=2)
        with gr.Column(scale=1, min_width=260):
            with gr.Accordion("New test set", open=False):
                new_name = gr.Textbox(label="Name", placeholder="test japandi")
                new_use = gr.Radio([(f"Test: {USES['test'].lower()}", "test"), (f"Holdout: {USES['holdout'].lower()}", "holdout")], value="test", label="Use it for")
                create = gr.Button("Make the test set", variant="primary")
            with gr.Accordion("Rename, copy or delete", open=False):
                other_name = gr.Textbox(label="New name")
                with gr.Row():
                    rename = gr.Button("Rename", min_width=80)
                    copy = gr.Button("Copy", min_width=80)
                remove = gr.Button("Delete the test set", variant="stop")
                gr.Markdown("Its images stay in their folder, and old scores stay in the report.")
            with gr.Accordion("The whole set as JSON", open=False):
                download = gr.DownloadButton("Download JSON")
                upload = gr.File(label="Upload JSON (replaces the images and questions)", file_types=[".json"], height=110)
    notes = gr.Markdown()
    with gr.Row():
        with gr.Column(min_width=360):
            source = gr.Dropdown([ALL], value=ALL, label="Pick images from")
            pool = gr.Gallery(columns=3, height=420, elem_classes="sozo-3", label="Click images to pick them", allow_preview=False, object_fit="cover")
            add = gr.Button("Add the picked images", variant="primary")
        with gr.Column(min_width=360):
            heading = gr.Markdown("### Images in this set")
            inside = gr.Gallery(columns=3, height=420, elem_classes="sozo-3", label="Click an image to see its questions", allow_preview=False, object_fit="cover")
            take_out = gr.Button("Take the open image out of the set")
    with gr.Column(visible=False) as editor:
        about = gr.Markdown()
        with gr.Row():
            table = gr.Dataframe(headers=["No.", "Question", "Depends on"], datatype=["number", "str", "str"], type="array", interactive=True, wrap=True,
                                 column_widths=["12%", "64%", "24%"], label="Questions. Empty \"Depends on\" means independent.", scale=1)
            code = gr.Code(language="json", label="The same questions as JSON", lines=16, max_lines=22, scale=1, wrap_lines=True)
        state = gr.Markdown()
        with gr.Row():
            again = gr.Button("Make again from the caption")
            save = gr.Button("Save the questions", variant="primary")

    def pool_view(key, where, chosen=()):
        """Approved and unapproved images in test folders that are not in this set yet"""
        have = {i["image"] for i in sets.get(key)["images"]} if key else set()
        items = [i for i in ds.items() if ds.is_test(i) and i["id"] not in have and where in (ALL, i["folder"])]
        chosen = [i for i in chosen if i in {x["id"] for x in items}]
        pics = [(thumbnail(ws, i["image"], i["mask"]), f"{'✓ ' if i['id'] in chosen else ''}{short_id(i)}{'' if stage(i) == 'ready' else ' · not approved'}") for i in items]
        return {pool: pics, from_ids: [i["id"] for i in items], from_picked: chosen,
                add: gr.Button(f"Add {len(chosen)} image{'s' if len(chosen) > 1 else ''}" if chosen else "Add the picked images")}

    def view(key=None, where=ALL):
        all_ = sets.all()
        folders = [f for f, k in ds.folders().items() if k == "test"]
        where = where if where in folders else ALL
        choices = [(f"{t['name']} · {len(t['images'])} images, {sum(len(i['questions']) for i in t['images'])} questions · {USES[t['use']]}", t["key"]) for t in all_]
        key = key if key in {t["key"] for t in all_} else all_[0]["key"] if all_ else None
        out = {current: gr.Radio(choices, value=key), source: gr.Dropdown([ALL, *folders], value=where), image: "", editor: gr.Column(visible=False),
               **pool_view(key, where)}
        text = []
        if not folders:
            text.append("There is no test folder yet. On the **Folders** tab, make a folder, tick **This folder is for test images**, and move images there.")
        if not key:
            return {**out, notes: "\n\n".join([*text, "There is no test set yet. Open **New test set** to make one."]), heading: "### Images in this set", inside: [], in_ids: [],
                    download: gr.DownloadButton(interactive=False)}
        t, items = sets.get(key), {i["id"]: i for i in ds.items()}
        rows = [(e, items[e["image"]]) for e in t["images"] if e["image"] in items]
        stops, warns = sets.problems(key) if t["images"] else ([], [])
        text += [f"<span class=sozo-bad>{x}</span>" for x in stops] + warns
        path = ws.root / "exports" / f"{key}.json"
        write_text(path, sets.to_json(key))
        return {**out, notes: "\n\n".join(text), heading: f"### Images in {t['name']}", in_ids: [e["image"] for e, _ in rows],
                inside: [(thumbnail(ws, i["image"], i["mask"]), f"{short_id(i)} · {len(e['questions'])} questions{'' if e['caption'] == i['caption'] else ' · caption changed'}") for e, i in rows],
                download: gr.DownloadButton(value=str(path), interactive=True)}

    def questions_view(key, name):
        entry, item = sets.entry(key, name), ds.get(name)
        text = f"### {name}  \nTest prompt: **{item['caption']}**  \nThis is the caption from the Clean dataset images tab. Change it there."
        if entry["caption"] != item["caption"]:
            text += f"  \n<span class=sozo-bad>The caption changed after these questions were made (it was: {entry['caption']}). Edit them, or make them again.</span>"
        return {image: name, editor: gr.Column(visible=True), about: text, table: to_rows(entry["questions"]), code: to_text(entry["questions"]),
                state: "If a question gets \"no\", the questions that depend on it are not asked and count as \"no\"."}

    out = [current, source, image, editor, pool, from_ids, from_picked, add, notes, heading, inside, in_ids, download]
    detail = [image, editor, about, table, code, state]
    pool_out = [pool, from_ids, from_picked, add]

    def need(key):
        if not key:
            raise SozoError("Make a test set first")

    @friendly
    def on_create(name, use):
        t = sets.create(name, use)
        gr.Info(f"Made {t['name']}")
        return {**view(t["key"]), new_name: ""}

    @friendly
    def on_rename(key, name, where):
        need(key)
        sets.rename(key, name)
        return {**view(key, where), other_name: ""}

    @friendly
    def on_copy(key, name, where):
        need(key)
        return {**view(sets.copy(key, name)["key"], where), other_name: ""}

    @friendly
    def on_remove(key, where):
        need(key)
        sets.delete(key)
        return view(None, where)

    def on_pool(key, where, names, chosen, evt: gr.SelectData):
        one = names[evt.index]
        return pool_view(key, where, [i for i in chosen if i != one] if one in chosen else [*chosen, one])

    @friendly
    def on_add(key, chosen, where):
        need(key)
        sets.add(key, chosen)
        gr.Info(f"Added {len(chosen)}. Studio made their questions from the captions.")
        return view(key, where)

    @friendly
    def on_open(key, names, evt: gr.SelectData):
        return questions_view(key, names[evt.index])

    @friendly
    def on_take_out(key, name, where):
        if not name:
            raise SozoError("Click an image in the set first")
        sets.remove(key, [name])
        return view(key, where)

    def report(fn):
        """Check while typing, and keep the other side as it is until the text is right."""
        try:
            questions = check_questions(fn())
            return questions, f"<span class=sozo-ok>{len(questions)} questions. Every question depends only on questions above it. Not saved yet.</span>"
        except (SozoError, ValueError) as exc:
            return None, f"<span class=sozo-bad>{'This is not valid JSON yet' if isinstance(exc, ValueError) else exc}</span>"

    def parse(text):
        try:
            return json.loads(text)
        except ValueError:
            raise SozoError("This is not valid JSON") from None

    def on_table(rows, text):
        def read():
            try:
                old = check_questions(json.loads(text))
            except (SozoError, ValueError):
                old = []
            return from_rows(rows, old)
        questions, message = report(read)
        return to_text(questions) if questions else gr.skip(), message

    def on_code(text):
        questions, message = report(lambda: json.loads(text))
        return to_rows(questions) if questions else gr.skip(), message

    @friendly
    def on_save(key, name, rows, text, where):
        questions = check_questions(parse(text))
        shown = [[r[0], r[1]] for r in to_rows(questions)]
        if shown != [[r[0], r[1]] for r in to_rows(check_questions(from_rows(rows, questions)))]:
            raise SozoError("The table and the JSON are not the same. Fix the one with the red message first.")
        sets.set_questions(key, name, questions)
        gr.Info("Saved")
        return {**view(key, where), **questions_view(key, name)}

    @friendly
    def on_again(key, name, where):
        sets.set_questions(key, name, None)
        return {**view(key, where), **questions_view(key, name)}

    @friendly
    def on_upload(key, path, where):
        need(key)
        if path:
            sets.load_json(key, Path(path).read_text(encoding="utf-8-sig"))
            gr.Info("The set now has the images and questions from the file")
        return {**view(key, where), upload: None}

    demo.load(view, None, out, show_progress="hidden")
    tab.select(view, [current, source], out, show_progress="hidden")
    current.input(view, [current, source], out, show_progress="hidden")
    source.input(lambda k, w: pool_view(k, w), [current, source], pool_out, show_progress="hidden")
    create.click(on_create, [new_name, new_use], [*out, new_name])
    rename.click(on_rename, [current, other_name, source], [*out, other_name])
    copy.click(on_copy, [current, other_name, source], [*out, other_name])
    remove.click(on_remove, [current, source], out)
    pool.select(on_pool, [current, source, from_ids, from_picked], pool_out, show_progress="hidden")
    add.click(on_add, [current, from_picked, source], out)
    inside.select(on_open, [current, in_ids], detail, show_progress="hidden")
    take_out.click(on_take_out, [current, image, source], out)
    table.input(on_table, [table, code], [code, state], show_progress="hidden")
    code.input(on_code, code, [table, state], show_progress="hidden")
    again.click(on_again, [current, image, source], [*out, *[d for d in detail if d not in out]])
    save.click(on_save, [current, image, table, code, source], [*out, *[d for d in detail if d not in out]])
    upload.upload(on_upload, [current, upload, source], [*out, upload])
