from __future__ import annotations

import gradio as gr

from .. import evalset
from ..config import SozoError, Workspace
from ..dataset import STAGES, Dataset, count_by, stage, training_caption
from ..images import box_mask, clean_box, load_object, overlay, thumbnail
from ..qwen import Qwen
from ..vocab import Vocab
from .common import banner, friendly

ALL = "ทั้งหมด"


def build(ws: Workspace, demo: gr.Blocks) -> None:
    ds, vocab = Dataset(ws), Vocab.load(ws)
    styles, furniture = list(vocab.styles), list(vocab.furniture)
    banner(ws)
    gr.Markdown("# Dataset")

    # ================================================= ภาพเทรน
    with gr.Tab("ภาพเทรน"):
        with gr.Accordion("เพิ่มภาพ", open=False):
            with gr.Row():
                files = gr.File(label="ลากภาพมาวางได้หลายไฟล์", file_count="multiple", file_types=["image"], height=140)
                with gr.Column():
                    new_style = gr.Dropdown(styles, value=styles[0], label="สไตล์")
                    new_furniture = gr.Dropdown(furniture, value=furniture[0], label="เฟอร์นิเจอร์ที่จะสอน")
                    add = gr.Button("เพิ่มภาพ (ครอป 1:1 ให้เอง)", variant="primary")
        with gr.Row():
            with gr.Column(scale=2, min_width=300):
                show = gr.Radio([(ALL, ALL), *[(v, k) for k, v in STAGES.items()]], value=ALL, label="แสดง")
                gallery = gr.Gallery(columns=2, height=640, label="เลือกภาพ", allow_preview=False, object_fit="cover")
            with gr.Column(scale=4, min_width=420):
                current, ids, corner = gr.State(""), gr.State([]), gr.State(None)
                title = gr.Markdown("เลือกภาพทางซ้ายเพื่อเริ่ม")
                with gr.Column(visible=False) as editor:
                    canvas = gr.Image(label="คลิก 2 มุมตรงข้ามเพื่อวาดกรอบรอบเฟอร์นิเจอร์", type="pil", interactive=False,
                                      height=560, buttons=[])
                    caption = gr.Textbox(label="caption", lines=2, placeholder="nightstand, dark wood body, gold metal handles")
                    check = gr.Markdown(container=True)
                    with gr.Row():
                        draft = gr.Button("ให้ Qwen ร่าง")
                        keep = gr.Button("บันทึกไว้ก่อน")
                        approve = gr.Button("ยืนยัน แล้วไปภาพถัดไป", variant="primary")
                with gr.Accordion("ครอปใหม่ ระบายเอง หรือลบ", open=False, visible=False) as more:
                    with gr.Row():
                        position = gr.Slider(0, 1, 0.5, step=0.01, label="ตำแหน่งครอป (0 ซ้าย/บน, 1 ขวา/ล่าง)")
                        zoom = gr.Slider(1, 3, 1, step=0.05, label="ซูม")
                        recrop = gr.Button("ครอปใหม่")
                    gr.Markdown("ครอปใหม่แล้วต้องวาดกรอบอีกครั้ง")
                    with gr.Row():
                        other = gr.Dropdown(furniture, label="ใช้ภาพนี้สอนเฟอร์นิเจอร์อีกชิ้น")
                        duplicate = gr.Button("สร้างรายการใหม่จากภาพนี้")
                    paint_open = gr.Button("ระบาย mask ด้วยแปรง (แทนกรอบสี่เหลี่ยม)")
                    with gr.Column(visible=False) as painter:
                        brush = gr.ImageEditor(label="ระบายทับเฟอร์นิเจอร์", type="pil", height=520, transforms=[], sources=[],
                                               brush=gr.Brush(colors=["#eb5728"], default_size=60, color_mode="fixed"), layers=False)
                        paint_save = gr.Button("ใช้ mask ที่ระบาย")
                    remove = gr.Button("เอาภาพนี้ออก (ย้ายไป trash)", variant="stop")
        with gr.Row():
            draft_all = gr.Button("ให้ Qwen ร่าง caption ทุกภาพที่ยังว่าง")

    # ================================================= เวอร์ชัน
    with gr.Tab("เวอร์ชัน"):
        overview = gr.Markdown()
        with gr.Row():
            note = gr.Textbox(label="รอบนี้เพิ่มหรือแก้อะไร", placeholder="เพิ่มโคมไฟหวาย 20 ภาพ", scale=4)
            snapshot = gr.Button("บันทึกเป็นเวอร์ชันใหม่", variant="primary", scale=1)
        table = gr.Dataframe(headers=["เวอร์ชัน", "ภาพ", "สไตล์และเฟอร์นิเจอร์", "หมายเหตุ", "สร้างเมื่อ"], interactive=False, wrap=True)
        with gr.Row():
            pick = gr.Dropdown([], label="ดูเวอร์ชัน")
            versus = gr.Dropdown([], label="เทียบกับ")
        detail = gr.Markdown()
        pictures = gr.Gallery(columns=6, height=380, allow_preview=False, show_label=False)
        with gr.Accordion("เอาเวอร์ชันนี้กลับมาแก้ต่อ", open=False):
            gr.Markdown("รายการในแท็บภาพเทรนจะถูกแทนด้วยเวอร์ชันที่เลือก ของปัจจุบันถูกสำรองไว้ก่อน การเลือกเวอร์ชันไปเทรนไม่ต้องกดปุ่มนี้")
            restore = gr.Button("เอากลับมา")

    # ================================================= ห้องสำหรับเทส
    with gr.Tab("ภาพเทส"):
        rooms_md = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=2):
                room = gr.Dropdown([], label="ห้อง")
                room_file = gr.Image(label="ภาพห้อง (ต้องไม่ซ้ำกับภาพเทรน)", type="filepath", sources=["upload"], height=220)
            with gr.Column(scale=4):
                room_corner = gr.State(None)
                room_canvas = gr.Image(label="คลิก 2 มุมเพื่อบอกว่าจะให้วาดเฟอร์นิเจอร์ตรงไหน", type="pil", interactive=False,
                                       height=520, buttons=[])

    # ------------------------------------------------- ภาพเทรน: ทำงาน
    def listing(filter_):
        items = [i for i in ds.items() if filter_ == ALL or stage(i) == filter_]
        return [(thumbnail(ws, i["image"], i["mask"]), f"{i['id'][:4]} {STAGES[stage(i)]}") for i in items], [i["id"] for i in items]

    def caption_note(item, text):
        warnings = vocab.parse(item["furniture"], text)[1]
        lines = [f"<span class=sozo-bad>{w}</span>" for w in warnings] or ["<span class=sozo-ok>ตรงคลังคำ</span>"]
        return "<br>".join(lines) + f"<br>ข้อความที่ใช้เทรน: `{training_caption({**item, 'caption': text})}`"

    def view(item):
        im = load_object(ws, item["image"])
        mask = load_object(ws, item["mask"]) if item["mask"] else None
        side = min(item["raw_size"])
        info = f"### {item['id']}  \n{item['style']} · {STAGES[stage(item)]} · จาก {item['source']} ({item['raw_size'][0]}×{item['raw_size'][1]})"
        if side < ws.studio["dataset"]["size"]:
            info += f"  \n<span class=sozo-bad>ภาพเล็กกว่า {ws.studio['dataset']['size']} พิกเซล ถูกขยาย อาจไม่คม</span>"
        if same := ds.similar_to(item, evalset.rooms(ws)):
            info += f"  \n<span class=sozo-bad>ภาพนี้คล้ายภาพเทส {', '.join(same)} ห้ามใช้เทรน คะแนนจะสูงเกินจริง</span>"
        return {title: info, editor: gr.Column(visible=True), more: gr.Accordion(visible=True), canvas: overlay(im, mask),
                caption: item["caption"], check: caption_note(item, item["caption"]), position: item["crop"]["position"],
                zoom: item["crop"]["zoom"], current: item["id"], corner: None, painter: gr.Column(visible=False)}

    screen = [title, editor, more, canvas, caption, check, position, zoom, current, corner, painter]

    def closed(text="เลือกภาพทางซ้ายเพื่อเริ่ม"):
        return {title: text, editor: gr.Column(visible=False), more: gr.Accordion(visible=False), current: "", corner: None}

    @friendly
    def on_add(paths, style, furn, filter_):
        if not paths:
            raise SozoError("เลือกไฟล์ภาพก่อน")
        added, bad = [], []
        for p in paths:
            try:
                added.append(ds.import_photo(p, style, furn))
            except SozoError as exc:
                bad.append(str(exc))
        if bad:
            gr.Warning("<br>".join(bad), title=f"ข้าม {len(bad)} ไฟล์")
        if added:
            gr.Info(f"เพิ่มแล้ว {len(added)} ภาพ")
        pics, names = listing(filter_)
        return {gallery: pics, ids: names, files: None, **(view(added[0]) if added else {})}

    @friendly
    def on_select(names, evt: gr.SelectData):
        return view(ds.get(names[evt.index]))

    def two_clicks(im, first, point):
        """คลิกแรกจำมุมไว้ คลิกที่สองได้กรอบ"""
        return (point, None) if first is None else (None, clean_box(first, point, im.width))

    @friendly
    def on_canvas(item_id, first, filter_, evt: gr.SelectData):
        item = ds.get(item_id)
        im = load_object(ws, item["image"])
        first, box = two_clicks(im, first, evt.index)
        if box is None:
            return {canvas: overlay(im, point=first), corner: first}
        item = ds.set_box(item_id, box)
        pics, names = listing(filter_)
        shown = view(item)
        shown.pop(caption), shown.pop(check)
        return {**shown, gallery: pics, ids: names}

    @friendly
    def on_type(item_id, text):
        return caption_note(ds.get(item_id), text) if item_id else ""

    @friendly
    def on_draft(item_id):
        item = ds.get(item_id)
        if not item["mask"]:
            raise SozoError("วาดกรอบก่อน Qwen จะได้รู้ว่าต้องดูชิ้นไหน")
        text = Qwen(ws).draft_caption(ws, item)       # ใส่ในช่องให้ดูก่อน ยังไม่ทับของเดิมจนกว่าจะกดบันทึก
        return text, caption_note(item, text)

    @friendly
    def on_save(item_id, text, filter_):
        item = ds.set_caption(item_id, text)
        pics, names = listing(filter_)
        gr.Info("บันทึกแล้ว")
        return {**view(item), gallery: pics, ids: names}

    @friendly
    def on_approve(item_id, text, filter_):
        ds.set_caption(item_id, text, approve=True)
        left = [i["id"] for i in ds.items() if stage(i) != "ready"]
        after = [i for i in left if i > item_id] or left
        pics, names = listing(filter_)
        return {gallery: pics, ids: names, **(view(ds.get(after[0])) if after else closed("### ตรวจครบทุกภาพแล้ว  \nไปแท็บเวอร์ชันเพื่อบันทึก"))}

    @friendly
    def on_recrop(item_id, pos, zoom_, filter_):
        item = ds.recrop(item_id, pos, zoom_)
        pics, names = listing(filter_)
        return {**view(item), gallery: pics, ids: names}

    @friendly
    def on_duplicate(item_id, furn, filter_):
        if not furn:
            raise SozoError("เลือกเฟอร์นิเจอร์ก่อน")
        item = ds.copy_for(item_id, furn)
        pics, names = listing(filter_)
        return {**view(item), gallery: pics, ids: names}

    @friendly
    def on_paint_open(item_id):
        return gr.Column(visible=True), load_object(ws, ds.get(item_id)["image"])

    @friendly
    def on_paint_save(item_id, value, filter_):
        layers = (value or {}).get("layers") or []
        if not layers:
            raise SozoError("ยังไม่ได้ระบาย")
        item = ds.set_mask(item_id, layers[0].convert("RGBA").getchannel("A"))
        pics, names = listing(filter_)
        return {**view(item), gallery: pics, ids: names}

    @friendly
    def on_remove(item_id, filter_):
        ds.delete(item_id)
        pics, names = listing(filter_)
        return {**closed(f"เอา {item_id} ออกแล้ว"), gallery: pics, ids: names}

    @friendly
    def on_draft_all(filter_, progress=gr.Progress()):
        todo = [i for i in ds.items() if stage(i) == "caption"]
        if not todo:
            raise SozoError("ไม่มีภาพที่วาดกรอบแล้วแต่ยังไม่มี caption")
        qwen = Qwen(ws)
        for n, item in enumerate(todo):
            progress((n, len(todo)), desc=item["id"])
            text = qwen.draft_caption(ws, item)
            if not ds.get(item["id"])["caption"]:       # ระหว่างรอมีคนพิมพ์เอง ไม่ทับ
                ds.set_caption(item["id"], text, draft=True)
        gr.Info(f"ร่างแล้ว {len(todo)} ภาพ ตรวจแล้วกดยืนยันทีละภาพ")
        return listing(filter_)

    both = [gallery, ids]
    show.change(listing, show, both, show_progress="hidden")
    demo.load(listing, show, both, show_progress="hidden")
    add.click(on_add, [files, new_style, new_furniture, show], [*both, files, *screen])
    gallery.select(on_select, ids, screen, show_progress="hidden")
    canvas.select(on_canvas, [current, corner, show], [*screen, *both], show_progress="hidden")
    caption.input(on_type, [current, caption], check, show_progress="hidden")
    draft.click(on_draft, current, [caption, check])
    keep.click(on_save, [current, caption, show], [*screen, *both])
    approve.click(on_approve, [current, caption, show], [*screen, *both])
    recrop.click(on_recrop, [current, position, zoom, show], [*screen, *both])
    duplicate.click(on_duplicate, [current, other, show], [*screen, *both])
    paint_open.click(on_paint_open, current, [painter, brush])
    paint_save.click(on_paint_save, [current, brush, show], [*screen, *both])
    remove.click(on_remove, [current, show], [*screen, *both])
    draft_all.click(on_draft_all, show, both)

    # ------------------------------------------------- เวอร์ชัน: ทำงาน
    def summary(items):
        return ", ".join(f"{s} {f} {n}" for (s, f), n in sorted(count_by(items, "style", "furniture").items()))

    def versions_view(selected=None):
        all_ = list(reversed(ds.versions()))
        names = [v["name"] for v in all_]
        ready = [i for i in ds.items() if stage(i) == "ready"]
        value = selected if selected in names else (names[0] if names else None)
        text = f"ตอนนี้พร้อมเทรน **{len(ready)}** ภาพ" + (f" ({summary(ready)})" if ready else "") + " เฉพาะภาพที่กดยืนยันแล้วเท่านั้นที่เข้าเวอร์ชัน"
        return {overview: text, table: [[v["name"], len(v["items"]), summary(v["items"]), v["note"], v["created"]] for v in all_],
                pick: gr.Dropdown(names, value=value), versus: gr.Dropdown([("ไม่เทียบ", ""), *names], value="")}

    @friendly
    def on_snapshot(text):
        v = ds.create_version(text)
        gr.Info(f"บันทึก {v['name']} แล้ว {len(v['items'])} ภาพ")
        return {**versions_view(v["name"]), note: ""}

    @friendly
    def on_pick(name, other_):
        if not name:
            return "", []
        items = ds.version(name)["items"]
        text = ""
        if other_:
            text = f"จาก {other_} ไป {name}: " + ", ".join(f"{k} {len(v)}" + (f" ({', '.join(v[:6])}{' ...' if len(v) > 6 else ''})" if v else "")
                                                         for k, v in ds.diff(other_, name).items())
        return text, [(thumbnail(ws, i["image"], i["mask"]), training_caption(i)) for i in items]

    @friendly
    def on_restore(name, filter_):
        if not name:
            raise SozoError("เลือกเวอร์ชันก่อน")
        ds.restore(name)
        gr.Info(f"เอา {name} กลับมาแล้ว")
        pics, names = listing(filter_)
        return {**closed(), gallery: pics, ids: names, **versions_view(name)}

    ver = [overview, table, pick, versus]
    demo.load(versions_view, None, ver, show_progress="hidden")
    approve.click(lambda: versions_view(), None, ver, show_progress="hidden")
    snapshot.click(on_snapshot, note, [*ver, note])
    gr.on([pick.change, versus.change], on_pick, [pick, versus], [detail, pictures], show_progress="hidden")
    restore.click(on_restore, [pick, show], [*screen, *both, *ver])

    # ------------------------------------------------- ภาพเทส: ทำงาน
    def room_view(name):
        r = evalset.rooms(ws).get(name or "")
        if not r:
            return None
        im = load_object(ws, r["image"])
        return overlay(im, box_mask(im.size, r["box"]) if r["box"] else None)

    def rooms_view(name=None):
        need, have = evalset.room_names(ws), evalset.rooms(ws)
        done = [n for n in need if have.get(n, {}).get("box")]
        choices = [(f"{'✓' if n in done else '○'} {n} ({f})", n) for n, f in need.items()]
        value = name or next((n for n in need if n not in done), next(iter(need), None))
        text = (f"ชุดเทสใช้ **{len(need)}** ห้อง พร้อมแล้ว **{len(done)}** ห้อง  \n"
                "ภาพห้องต้องไม่ใช่ภาพเดียวกับที่ใช้เทรน และหลังเทส baseline แล้วไม่ควรเปลี่ยน เพราะคะแนนเก่าจะเทียบไม่ได้")
        return {rooms_md: text, room: gr.Dropdown(choices, value=value), room_canvas: room_view(value), room_corner: None}

    @friendly
    def on_room_file(name, path):
        if not path:
            return {}
        evalset.set_room(ws, name, path)
        return {**rooms_view(name), room_file: None}

    @friendly
    def on_room_canvas(name, first, evt: gr.SelectData):
        r = evalset.rooms(ws)[name]
        im = load_object(ws, r["image"])
        first, box = two_clicks(im, first, evt.index)
        if box is None:
            return {room_canvas: overlay(im, point=first), room_corner: first}
        evalset.set_room_box(ws, name, box)
        return rooms_view(name)

    room_out = [rooms_md, room, room_canvas, room_corner]
    demo.load(rooms_view, None, room_out, show_progress="hidden")
    room.input(lambda n: (room_view(n), None), room, [room_canvas, room_corner], show_progress="hidden")
    room_file.upload(on_room_file, [room, room_file], [*room_out, room_file])
    room_canvas.select(on_room_canvas, [room, room_corner], room_out, show_progress="hidden")
