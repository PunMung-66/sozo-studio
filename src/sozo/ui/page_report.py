from __future__ import annotations

import gradio as gr

from .. import report
from ..config import SozoError, Workspace, read_json
from ..jobs import STATUS, Queue
from ..runs import Runs
from ..scoring import GROUPS, weakest
from ..vocab import Vocab
from .common import banner, friendly

ALL = "ทุกสไตล์"
SORTS = {"คะแนนต่ำสุดก่อน": False, "คะแนนสูงสุดก่อน": True}


def build(ws: Workspace, demo: gr.Blocks) -> None:
    runs = Runs(ws)
    banner(ws)
    gr.Markdown("# Report")
    style = gr.Radio([ALL, *Vocab.load(ws).styles], value=ALL, label="สไตล์")
    table = gr.Dataframe(headers=["รอบ", "คะแนน", "เทียบ baseline", "holdout", "dataset", "ภาพ", "rank", "epochs", "lr", "ลองอะไร", "สถานะ", "ชุดเทส"],
                         interactive=False, wrap=True, label="ทุกรอบ")
    gr.Markdown("คะแนนเทียบกันได้เฉพาะรอบที่ **ชุดเทส** เป็นรหัสเดียวกัน")
    with gr.Row():
        run = gr.Dropdown([], label="ดูรอบ", scale=3)
        which = gr.Radio([("เทส", "test"), ("holdout", "holdout")], value="test", label="ชุด", scale=1)
    headline = gr.Markdown()
    groups = gr.Dataframe(headers=["กลุ่ม", "รายการ", "คะแนน", "baseline", "ต่าง", "คำถาม"], interactive=False, label="แยกตามกลุ่ม", max_height=420)
    with gr.Row():
        order = gr.Radio(list(SORTS), value=list(SORTS)[0], label="ภาพ")
        download = gr.DownloadButton("โหลดรีพอร์ต HTML")
    pics = gr.Gallery(columns=4, height="auto", label="ห้องเดิม แล้วตามด้วยภาพที่สร้าง", object_fit="contain")
    with gr.Accordion("เทส holdout (ใช้ครั้งเดียวตอนจบ)", open=False):
        gr.Markdown("holdout มีไว้เช็ก overfit ถ้าดูบ่อยแล้วกลับไปปรับตาม มันจะกลายเป็นชุดเทสธรรมดา ใช้กับรอบที่ดีที่สุดเท่านั้น")
        with gr.Row():
            confirm = gr.Textbox(label="พิมพ์ชื่อรอบที่เลือกเพื่อปลดล็อก")
            unlock = gr.Button("เทส holdout", variant="stop")

    def rows(style_):
        out = []
        for r in reversed(runs.all()):
            if style_ not in (ALL, r["style"]):
                continue
            t, p = r.get("test"), r["profile"]
            base = runs.baseline_for(r) if r["kind"] == "train" else None
            score = f"{t['score']}%{' (เร็ว)' if t['quick'] else ''}{' ปลอม' if t['fake'] else ''}" if t else "-"
            out.append([r["id"], score, f"{t['score'] - base['test']['score']:+.1f}" if base else "-",
                        f"{r['holdout']['score']}%" if r.get("holdout") else "-", r["dataset"] or "-", r["images"] or "-",
                        *([p["lora"]["rank"], p["train"]["epochs"], p["train"]["learning_rate"]] if p else ["-"] * 3),
                        r["note"], STATUS[r["status"]], t["fingerprint"] if t else "-"])
        return out

    def refresh(style_):
        listed = [r for r in reversed(runs.all()) if style_ in (ALL, r["style"])]
        best = runs.best(style_) if style_ != ALL else None
        value = best["id"] if best else next((r["id"] for r in listed if r.get("test")), listed[0]["id"] if listed else None)
        return rows(style_), gr.Dropdown([r["id"] for r in listed], value=value)

    @friendly
    def show(run_id, set_, order_):
        nothing = [], [], gr.DownloadButton(interactive=False)
        if not run_id:
            return "ยังไม่มีรอบเทรน เริ่มที่หน้า Train", *nothing
        r, folder = runs.get(run_id), runs.dir(run_id) / set_
        s = read_json(folder / "scores.json")
        if not s or not r.get(set_):
            return f"### {run_id}\nยังไม่มีคะแนนชุดนี้ (สถานะ: {STATUS[r['status']]})", *nothing
        base = runs.baseline_for(r, set_) if r["kind"] == "train" else None
        b = read_json(runs.dir(base["id"]) / set_ / "scores.json") if base else None
        text = f"### {run_id}: {s['score']}%"
        if base:
            text += f" ({s['score'] - b['score']:+.1f} จาก {base['id']})"
        text += f"  \nเฉลี่ยต่อ prompt เมื่อเลือก seed ที่ดีที่สุด {s['best_of_seeds']}% · {s['images']} ภาพ · {s['questions']} คำถาม"
        if s["unclear"]:
            text += f" · Qwen ตอบไม่ชัด {s['unclear']} ข้อ"
        if r[set_]["fake"]:
            text += "  \n<span class=sozo-bad>คะแนนนี้มาจากตัวตรวจปลอม ใช้ลองระบบเท่านั้น</span>"
        if weak := weakest(s):
            text += "  \nจุดที่อ่อน ควรเก็บภาพเพิ่ม: " + ", ".join(f"**{k}** {v}%" for k, v, _ in weak)
        body = []
        for g, title in GROUPS.items():
            for k, v in s["groups"].get(g, {}).items():
                x = b["groups"].get(g, {}).get(k) if b else None
                body.append([title, k, v["score"], x["score"] if x else None, round(v["score"] - x["score"], 1) if x else None, v["n"]])
        tasks = {t["id"]: t for t in read_json(folder / "tasks.json")}
        gallery, seen = [], set()
        for image_id, i in sorted(s["per_image"].items(), key=lambda kv: kv[1]["score"], reverse=SORTS[order_])[:24]:
            if tasks[image_id]["image"] not in seen:
                seen.add(tasks[image_id]["image"])
                gallery.append((str(ws.data / tasks[image_id]["image"]), "ห้องเดิม"))
            wrong = " ไม่ผ่าน: " + " / ".join(i["wrong"]) if i["wrong"] else ""
            gallery.append((str(folder / "images" / f"{image_id}.png"), f"{i['score']}% {i['prompt']}{wrong}"))
        return text, body, gallery, gr.DownloadButton(value=str(report.write(ws, run_id)), interactive=True)

    @friendly
    def on_unlock(run_id, typed):
        if not run_id or typed.strip() != run_id:
            raise SozoError(f"พิมพ์ชื่อรอบให้ตรงก่อน: {run_id}")
        r = runs.get(run_id)
        if r["kind"] == "train" and not r.get("adapter_sha"):
            raise SozoError("รอบนี้ยังเทรนไม่เสร็จ")
        Queue(ws).add_test(r, "holdout")
        gr.Info("ส่ง holdout เข้าคิวแล้ว ดูความคืบหน้าที่หน้า Train")
        return ""

    views = [headline, groups, pics, download]
    demo.load(refresh, style, [table, run], show_progress="hidden")
    style.change(refresh, style, [table, run], show_progress="hidden")
    gr.on([run.change, which.change, order.change], show, [run, which, order], views, show_progress="hidden")
    demo.load(lambda: None, None, None).then(show, [run, which, order], views, show_progress="hidden")
    unlock.click(on_unlock, [run, confirm], confirm)
