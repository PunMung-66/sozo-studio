"""จัดการภาพ: ครอป 1:1, ย่อ 1024, mask และหาภาพซ้ำ"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image, ImageCms, ImageDraw, ImageOps

from .config import SozoError, Workspace


def open_photo(path: str | Path) -> Image.Image:
    """เปิดภาพ หมุนตาม EXIF และแปลงสีเป็น sRGB"""
    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:
        raise SozoError(f"เปิดภาพ {Path(path).name} ไม่ได้: {exc}") from None
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    if icc:
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass
    if im.mode in ("RGBA", "LA", "PA"):
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A"))
        im = bg
    return im.convert("RGB")


def crop_square(im: Image.Image, size: int, position: float = 0.5, zoom: float = 1.0) -> Image.Image:
    """position 0 = ซ้าย/บน, 1 = ขวา/ล่าง; zoom 1 = กว้างที่สุดเท่าที่ภาพให้ได้"""
    side = min(im.size) / max(1.0, zoom)
    if im.width >= im.height:
        x, y = (im.width - side) * position, (im.height - side) * 0.5
    else:
        x, y = (im.width - side) * 0.5, (im.height - side) * position
    return im.resize((size, size), Image.LANCZOS, box=(x, y, x + side, y + side))


def box_mask(size: tuple[int, int], box) -> Image.Image:
    m = Image.new("L", size, 0)
    m.paste(255, tuple(box))
    return m


def mask_box(mask: Image.Image) -> list[int] | None:
    b = mask.convert("L").point(lambda v: 255 if v > 127 else 0).getbbox()
    return list(b) if b else None


def clean_box(a, b, size: int) -> list[int]:
    (x1, x2), (y1, y2) = sorted((a[0], b[0])), sorted((a[1], b[1]))
    box = [max(0, int(x1)), max(0, int(y1)), min(size, int(x2)), min(size, int(y2))]
    if box[2] - box[0] < 16 or box[3] - box[1] < 16:
        raise SozoError("กรอบเล็กเกินไป คลิกมุมตรงข้ามให้ห่างกว่านี้")
    return box


def overlay(im: Image.Image, mask: Image.Image | None = None, point=None) -> Image.Image:
    out = im.convert("RGB")
    if mask is not None:
        tint = Image.blend(out, Image.new("RGB", out.size, (235, 87, 40)), 0.42)
        out = Image.composite(tint, out, mask.convert("L"))
        if b := mask_box(mask):
            ImageDraw.Draw(out).rectangle(b, outline=(235, 87, 40), width=max(2, out.width // 256))
    if point:
        r, (x, y) = max(4, out.width // 128), point
        ImageDraw.Draw(out).ellipse((x - r, y - r, x + r, y + r), fill=(235, 87, 40), outline="white", width=2)
    return out


def crop_around(im: Image.Image, box, margin: float, min_size: int) -> Image.Image:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    c = im.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(im.width, int(x2 + dx)), min(im.height, int(y2 + dy))))
    if min(c.size) < min_size:
        s = min_size / min(c.size)
        c = c.resize((round(c.width * s), round(c.height * s)), Image.LANCZOS)
    return c


def dhash(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.LANCZOS)
    px = list(g.tobytes())
    bits = "".join("1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))
    return f"{int(bits, 2):016x}"


def hash_distance(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


SIMILAR = 6     # ต่างกันไม่เกินนี้ถือว่าน่าจะเป็นภาพเดียวกัน


def save_object(ws: Workspace, im: Image.Image) -> str:
    """เก็บภาพตามแฮชของเนื้อหา: ภาพเดิมไม่ถูกเก็บซ้ำ และทุกเวอร์ชันของ dataset ชี้มาที่ไฟล์เดียวกันได้"""
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    sha = hashlib.sha256(buf.getvalue()).hexdigest()[:32]
    rel = f"objects/{sha[:2]}/{sha}.png"
    path = ws.data / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(buf.getvalue())
        tmp.replace(path)
    return rel


def load_object(ws: Workspace, rel: str) -> Image.Image:
    with Image.open(ws.data / rel) as im:
        im.load()
        return im


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def thumbnail(ws: Workspace, image: str, mask: str | None) -> str:
    """ภาพย่อสำหรับหน้าเว็บ (ภาพจริงใบละกว่า 1 MB เปิดทีละหลายร้อยใบไม่ไหว)"""
    path = ws.data / "thumbs" / f"{Path(image).stem}-{Path(mask).stem[:12] if mask else 'x'}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        size = (320, 320)
        im = load_object(ws, image).convert("RGB").resize(size, Image.LANCZOS)
        im = overlay(im, load_object(ws, mask).convert("L").resize(size, Image.NEAREST)) if mask else im
        tmp = path.with_suffix(".tmp")
        im.save(tmp, "JPEG", quality=82)
        tmp.replace(path)
    return str(path)
