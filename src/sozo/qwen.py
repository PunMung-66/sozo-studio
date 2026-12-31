"""Talk to Qwen2.5-VL through Ollama: score test images (yes/no) and draft captions"""

from __future__ import annotations

import base64
import io
import json

import httpx

from .config import SozoError, Workspace
from .images import crop_around, load_object
from .vocab import Vocab

ASK = ("Look at the furniture in this picture and answer the question with only one word: yes or no.\n"
       "Question: {question}")


def parse_yes_no(raw: str) -> bool | None:
    text = raw.strip().lower().lstrip("*\"' ")
    return True if text.startswith("yes") else False if text.startswith("no") else None


def allowed_words(vocab: Vocab, furniture: str) -> str:
    """The words Qwen may choose from when it drafts a caption"""
    return "\n".join(f"- {p}: colors {s['colors']}; materials {s['materials']}" + (" (skip if not there)" if s["optional"] else "")
                     for p, s in vocab.parts(furniture).items())


class Qwen:
    def __init__(self, ws: Workspace):
        self.cfg = ws.studio["qwen"]
        self.fake = self.cfg["backend"] == "fake"

    def _post(self, content: str, image, schema: dict | None = None) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        body = {"model": self.cfg["model"], "stream": False, "options": {"temperature": self.cfg["temperature"]},
                "messages": [{"role": "user", "content": content, "images": [base64.b64encode(buf.getvalue()).decode()]}]}
        if schema:
            body["format"] = schema
        try:
            r = httpx.post(f"{self.cfg['host']}/api/chat", json=body, timeout=300)
        except httpx.HTTPError as exc:
            raise SozoError(f"Cannot reach Ollama at {self.cfg['host']} ({type(exc).__name__}). Try `ollama serve`.") from None
        if r.status_code != 200:
            raise SozoError(f"Ollama returned an error ({r.status_code}): {r.text[:200]}")
        return r.json()["message"]["content"]

    def problem(self) -> str | None:
        """None = ready to use"""
        if self.fake:
            return None
        try:
            r = httpx.get(f"{self.cfg['host']}/api/tags", timeout=3)
            names = {m["name"] for m in r.json().get("models", [])}
        except (httpx.HTTPError, ValueError):
            return f"Cannot reach Ollama at {self.cfg['host']}. Try `ollama serve`."
        if self.cfg["model"] not in names and f"{self.cfg['model']}:latest" not in names:
            return f"The model is not in Ollama yet. Run `ollama pull {self.cfg['model']}`."
        return None

    # ------------------------------------------------ scoring
    def yes_no(self, image, question: str) -> tuple[bool | None, str]:
        raw = "yes" if self.fake and sum(question.encode()) % 3 else "no" if self.fake else \
            self._post(ASK.format(question=question), image)
        return parse_yes_no(raw), raw

    def wording(self, q: dict) -> str:
        """Add other names to "Is there a nightstand in the image?", because Qwen says no when it would call it a cabinet"""
        name = q.get("value")
        also = (self.cfg.get("also_called") or {}).get(name) if q.get("type") == "furniture" else None
        return q["text"].replace(f" {name} ", f" {name} ({also}) ", 1) if also else q["text"]

    def answer_all(self, image, questions: list[dict]) -> list[dict]:
        """If a main question is answered no, its follow-up questions are not asked and count as no."""
        done: dict[int, dict] = {}
        for q in questions:
            if any(done[p]["answer"] is not True for p in q["depends_on"]):
                done[q["id"]] = {**q, "answer": False, "raw": "", "skipped": True}
            else:
                value, raw = self.yes_no(image, self.wording(q))
                done[q["id"]] = {**q, "answer": value, "raw": raw, "skipped": False}
        return list(done.values())

    # ------------------------------------------------ draft captions
    def draft_caption(self, ws: Workspace, item: dict) -> str:
        vocab, furniture = Vocab.load(ws), item["furniture"]
        parts = vocab.parts(furniture)
        if self.fake:
            return vocab.caption(furniture, [{"part": vocab.main_part(furniture), "color": "white", "material": None}])
        image = crop_around(load_object(ws, item["image"]), item["box"], self.cfg["crop_margin"], self.cfg["min_crop_size"])
        prompt = (f"This photo shows a {furniture}. List only the parts of the {furniture} you can clearly see, "
                  f"with their color and material. Ignore everything else in the photo. "
                  f"Use null when you are not sure.\nAllowed parts and words:\n{allowed_words(vocab, furniture)}")
        schema = {"type": "object", "required": ["parts"], "properties": {"parts": {"type": "array", "items": {
            "type": "object", "required": ["part", "color", "material"], "properties": {
                "part": {"type": "string", "enum": list(parts)},
                "color": {"enum": [*vocab.colors, None]}, "material": {"enum": [*vocab.materials, None]}}}}}}
        try:
            found = json.loads(self._post(prompt, image, schema))["parts"]
        except (ValueError, KeyError, TypeError):
            raise SozoError("Qwen's answer was not in the right format. Try the draft again, or write it yourself.") from None
        attrs = []
        for a in found:
            if a.get("part") not in parts or any(x["part"] == a["part"] for x in attrs):
                continue
            color, mat = a.get("color"), a.get("material")
            mat = mat if mat in parts[a["part"]]["materials"] else None
            color = color if color in parts[a["part"]]["colors"] and (not mat or color in vocab.pairing[mat]) else None
            if color or mat:
                attrs.append({"part": a["part"], "color": color, "material": mat})
        order = list(parts)
        return vocab.caption(furniture, sorted(attrs, key=lambda a: order.index(a["part"])))
