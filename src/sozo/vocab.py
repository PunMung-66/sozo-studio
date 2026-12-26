"""The word list: build and check captions, and turn test prompts into DSG questions"""

from __future__ import annotations

from .config import SozoError, Workspace, read_yaml

_SUBJECT = {"bedding": "the bedding", "pillows": "the pillows"}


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
        return cls(read_yaml(ws.cfg("vocab.yaml")))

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

    def style_group(self, style: str, prompt_style: str, answer: dict) -> str | None:
        if prompt_style != "all":
            return "Prompts for this style" if prompt_style == style else None
        if style not in self.styles or answer["type"] not in ("color", "material"):
            return None
        common = self.styles[style]["colors" if answer["type"] == "color" else "materials"]
        return "Words in this style" if answer["value"] in common else "Words outside this style"
