"""The word list: build and check captions, and turn test prompts into DSG questions"""

from __future__ import annotations

import re

from .config import SozoError, Workspace, read_yaml

_SUBJECT = {"bedding": "the bedding", "pillows": "the pillows"}
_WORD = re.compile(r"[a-z0-9]+([ -][a-z0-9]+)*")


def check_words(raw) -> dict:
    """Stop at the first mistake in the word list, with a message that says where it is."""
    def fail(text):
        raise SozoError(f"Word list: {text}")

    def table(value, where):
        if not isinstance(value, dict) or not value:
            fail(f"{where} must be a list of `name:` lines, and it cannot be empty")
        for name in value:
            word(name, where)
        return value

    def word(value, where):
        if not isinstance(value, str) or not _WORD.fullmatch(value):
            fail(f"'{value}' in {where} is not a word it can use. Use small English letters, numbers, single spaces and '-'. Put quotes around yes, no, on, off and numbers.")

    def words(value, where, known=None, name=""):
        if not isinstance(value, list):
            fail(f"{where} must be a list like [white, black]")
        for w in value:
            word(w, where)
            if known is not None and w not in known:
                fail(f"'{w}' in {where} is not in {name}. Add it there first, or fix the spelling.")
        if twice := [w for w in value if value.count(w) > 1]:
            fail(f"'{twice[0]}' is in {where} twice")

    def keys(value, where, needed, extra=()):
        if missing := [k for k in needed if k not in value]:
            fail(f"{where} needs `{missing[0]}:`")
        if unknown := [k for k in value if k not in (*needed, *extra)]:
            fail(f"{where} has `{unknown[0]}:`, which is not a setting. You can use: {', '.join((*needed, *extra))}")

    if not isinstance(raw, dict):
        fail("the file must start with `colors:`")
    keys(raw, "the file", ("colors", "materials", "plural_parts", "furniture", "styles"))
    words(raw["colors"], "colors")
    for name, colors in table(raw["materials"], "materials").items():
        if colors not in ("any", None):
            words(colors, f"materials > {name}", raw["colors"], "colors")
    words(raw["plural_parts"], "plural_parts")
    for furniture, parts in table(raw["furniture"], "furniture").items():
        for part, s in table(parts, f"furniture > {furniture}").items():
            where = f"furniture > {furniture} > {part}"
            if not isinstance(s, dict):
                fail(f"{where} needs `colors:` and `materials:` under it")
            keys(s, where, ("colors", "materials"), ("main", "optional"))
            for k in ("main", "optional"):
                if not isinstance(s.get(k, False), bool):
                    fail(f"{where} > {k} must be true or false")
            if s["colors"] != "any":
                words(s["colors"], f"{where} > colors", raw["colors"], "colors")
            words(s["materials"], f"{where} > materials", raw["materials"], "materials")
        if (n := sum(s.get("main", False) for s in parts.values())) != 1:
            fail(f"furniture > {furniture} must have `main: true` on exactly one part (now {n})")
    for style, s in table(raw["styles"], "styles").items():
        if not isinstance(s, dict):
            fail(f"styles > {style} needs `colors:` and `materials:` under it")
        keys(s, f"styles > {style}", ("colors", "materials"))
        words(s["colors"], f"styles > {style} > colors", raw["colors"], "colors")
        words(s["materials"], f"styles > {style} > materials", raw["materials"], "materials")
    return raw


class Vocab:
    def __init__(self, raw: dict):
        self.colors: list[str] = raw["colors"]
        self.materials: list[str] = list(raw["materials"])
        self.pairing = {m: self._colors(c) for m, c in raw["materials"].items()}
        self.plural = set(raw["plural_parts"])
        self.styles: dict = raw["styles"]
        self.furniture = {
            f: {p: {"main": s.get("main", False), "optional": s.get("optional", False),
                    "colors": self._colors(s["colors"]), "materials": s["materials"]} for p, s in parts.items()}
            for f, parts in raw["furniture"].items()}

    def _colors(self, value) -> list[str]:
        return list(self.colors) if value == "any" else list(value or [])

    @classmethod
    def load(cls, ws: Workspace) -> Vocab:
        return cls(check_words(read_yaml(ws.cfg("vocab.yaml"))))

    def parts(self, furniture: str) -> dict:
        if furniture not in self.furniture:
            raise SozoError(f"'{furniture}' is not in the word list (found: {', '.join(self.furniture)})")
        return self.furniture[furniture]

    def main_part(self, furniture: str) -> str:
        return next(p for p, s in self.parts(furniture).items() if s["main"])

    # ------------------------------------------------ caption
    def caption(self, furniture: str, attributes: list[dict]) -> str:
        """[{part, color, material}] -> 'nightstand, dark wood body, gold metal handles'"""
        tags = [" ".join(x for x in (a.get("color"), a.get("material"), a["part"]) if x) for a in attributes]
        return ", ".join([furniture, *tags])

    def check_attribute(self, furniture: str, a: dict) -> str | None:
        parts, part, color, mat = self.parts(furniture), a["part"], a.get("color"), a.get("material")
        if part not in parts:
            return f"{furniture} has no part called '{part}' in the word list"
        if color and color not in parts[part]["colors"]:
            return f"{part} cannot have the color '{color}'"
        if mat and mat not in parts[part]["materials"]:
            return f"{part} cannot have the material '{mat}'"
        if mat and color and color not in self.pairing[mat]:
            return f"'{color}' does not go with '{mat}'"
        return None

    def parse(self, furniture: str, text: str) -> tuple[list[dict], list[str]]:
        """Read a caption back into a list of parts, with warnings for words outside the word list."""
        attrs, warnings = [], []
        tags = [" ".join(t.lower().split()) for t in text.split(",") if t.strip()]
        if not tags:
            return [], ["There is no caption yet"]
        if tags[0] != furniture:
            warnings.append(f"The first word should be '{furniture}'")
        else:
            tags = tags[1:]
        if not tags:
            warnings.append("No part has a color or material yet")
        for tag in tags:
            part = next((p for p in sorted(self.parts(furniture), key=len, reverse=True)
                         if tag == p or tag.endswith(" " + p)), None)
            if part is None:
                warnings.append(f"'{tag}' does not end with a part of the {furniture} ({', '.join(self.parts(furniture))})")
                continue
            rest = tag[: -len(part)].strip()
            mat = next((m for m in sorted(self.materials, key=len, reverse=True)
                        if rest == m or rest.endswith(" " + m)), None)
            color = (rest[: -len(mat)].strip() if mat else rest) or None
            if color and color not in self.colors:
                warnings.append(f"'{color}' is not in the word list")
                continue
            attr = {"part": part, "color": color, "material": mat}
            if problem := self.check_attribute(furniture, attr):
                warnings.append(problem)
            if any(a["part"] == part for a in attrs):
                warnings.append(f"'{part}' is there twice")
            attrs.append(attr)
        return attrs, warnings

    # ------------------------------------------------ DSG questions (same rules as the old autocheck)
    def questions(self, furniture: str, attributes: list[dict]) -> list[dict]:
        qs: list[dict] = []
        main = self.main_part(furniture)

        def add(kind, part, value, text, parents):
            qs.append({"id": len(qs) + 1, "type": kind, "part": part, "value": value, "text": text,
                       "depends_on": parents})
            return len(qs)

        article = "an" if furniture[0] in "aeiou" else "a"
        root = add("furniture", None, furniture, f"Is there {article} {furniture} in the image?", [])
        others = any(a["part"] != main for a in attributes)
        for a in attributes:
            part, parent = a["part"], root
            if self.parts(furniture)[part]["optional"]:
                name = part if part in self.plural else ("an " if part[0] in "aeiou" else "a ") + part
                parent = add("part", part, part, f"Does the {furniture} have {name}?", [root])
            whole = part == main and not others
            subject = f"the {furniture}" if whole else _SUBJECT.get(part, f"the {furniture} {part}")
            be = "Are" if part in self.plural and part != main else "Is"
            if a.get("color"):
                add("color", part, a["color"], f"{be} {subject} {a['color']}?", [parent])
            if a.get("material"):
                add("material", part, a["material"], f"{be} {subject} made of {a['material']}?", [parent])
        return qs

    def style_group(self, style: str, answer: dict) -> str | None:
        if style not in self.styles or answer["type"] not in ("color", "material"):
            return None
        common = self.styles[style]["colors" if answer["type"] == "color" else "materials"]
        return "Words in this style" if answer["value"] in common else "Words outside this style"
