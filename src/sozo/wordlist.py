"""Edit the word list: read the file, say what a change does, and save it

The edited file is saved in the workspace, so an update from GitHub never overwrites it.
"""

from __future__ import annotations

import yaml

from .config import ROOT, SozoError, Workspace, read_yaml, write_text
from .dataset import Dataset
from .vocab import Vocab, check_words

NAME = "vocab.yaml"


def read(ws: Workspace) -> str:
    return ws.cfg(NAME).read_text(encoding="utf-8")


def original(ws: Workspace) -> str:
    """The word list that comes with Sozo Studio"""
    return (ROOT / ("examples/demo" if ws.is_example else "configs") / NAME).read_text(encoding="utf-8")


def _no_name_twice(node) -> None:
    """YAML quietly keeps only the last of two equal names, so half of the work would disappear."""
    if isinstance(node, yaml.MappingNode):
        seen = set()
        for key, value in node.value:
            if key.value in seen:
                raise SozoError(f"Word list: `{key.value}:` is there twice in the same place (line {key.start_mark.line + 1})")
            seen.add(key.value)
            _no_name_twice(value)


def parse(text: str) -> Vocab:
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        raise SozoError(f"Word list: {f'line {mark.line + 1} cannot be read' if mark else 'the file cannot be read'} "
                        f"({getattr(exc, 'problem', None) or exc}). Check the spaces, `:` and brackets.") from None
    _no_name_twice(node)
    return Vocab(check_words(raw))


def check(ws: Workspace, text: str) -> tuple[Vocab, list[str]]:
    """(the new word list, captions that no longer fit it). Raises if the list is wrong or something still needs a removed name."""
    new, ds = parse(text), Dataset(ws)
    items = ds.items()
    used = [*items, *(i for v in ds.versions() for i in v["items"])]      # a version keeps its own copy of each image
    for kind, key, names in (("furniture", "furniture", new.furniture), ("style", "style", new.styles)):
        if gone := sorted({i[key] for i in used if i[key]} - set(names)):
            ids = sorted({i["id"] for i in used if i[key] == gone[0]})
            raise SozoError(f"You cannot remove or rename the {kind} '{gone[0]}', because images or versions still use it ({', '.join(ids[:5])}{' ...' if len(ids) > 5 else ''})")
    for name in ws.profiles():
        if (style := read_yaml(ws.profile_path(name)).get("style")) not in new.styles:
            raise SozoError(f"You cannot remove or rename the style '{style}', because the config file {name}.yaml uses it")
    try:
        old = Vocab.load(ws)
    except SozoError:       # the file was broken by hand, and this repairs it
        old = None

    def odd(vocab, i):
        return vocab is not None and i["furniture"] in vocab.furniture and bool(vocab.parse(i["furniture"], i["caption"])[1])
    return new, [i["id"] for i in items if i["caption"] and i["furniture"] and odd(new, i) and not odd(old, i)]


def save(ws: Workspace, text: str, opened: str) -> None:
    """`opened` is the text the editor started from, so two people do not overwrite each other."""
    check(ws, text)
    if read(ws) != opened:
        raise SozoError("Someone else changed the word list after you opened it. Copy your changes, press \"Open the saved list again\", and add them there.")
    write_text(ws.root / NAME, text.rstrip() + "\n")
