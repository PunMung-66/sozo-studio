"""The canvas where you mark the furniture: drag a box or paint, and erase what is wrong

The browser holds the mask while you draw. After every change it sends the whole mask here with the event "draw".
"""

from __future__ import annotations

import base64
import binascii
import io

import gradio as gr
from PIL import Image

from ..config import SozoError

TEMPLATE = """
<div class="tools">
  <button type="button" data-tool="box" title="Hold the mouse button and drag over the furniture">▭ Add box</button>
  <button type="button" data-tool="brush" title="Paint over the furniture">● Add with brush</button>
  <span class="gap"></span>
  <button type="button" data-tool="unbox" title="Drag a box over the part to remove">▭ Erase box</button>
  <button type="button" data-tool="eraser" title="Rub out the part to remove">● Erase with brush</button>
</div>
<div class="tools">
  <button type="button" data-do="undo">↶ Undo</button>
  <button type="button" data-do="clear">✕ Clear all</button>
  <span class="gap"></span>
  <label class="size">Brush size <input type="range" min="10" max="240" value="70"></label>
</div>
<canvas></canvas>
<p class="hint"></p>
"""

STYLE = """
.tools{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px}
.tools .gap{width:8px}
.tools button{padding:6px 12px;border:1px solid var(--border-color-primary);border-radius:8px;background:var(--button-secondary-background-fill);color:var(--body-text-color);cursor:pointer}
.tools button.on{background:#c2410c;border-color:#c2410c;color:#fff}
.tools button:disabled{opacity:.4;cursor:default}
.size{display:flex;gap:8px;align-items:center;font-size:14px}
.size.off{visibility:hidden}
canvas{display:block;width:100%;max-width:620px;margin:auto;border-radius:8px;touch-action:none;cursor:crosshair;user-select:none}
.hint{margin:6px 0 0;text-align:center;font-size:14px;color:var(--body-text-color-subdued)}
"""

SCRIPT = r"""
const HINTS = {
  box: 'Press at one corner, drag to the other corner, then let go. You can add more than one box.',
  brush: 'Hold and paint over the furniture.',
  unbox: 'Drag a box over the part you do not want in the mask.',
  eraser: 'Hold and rub out the part you do not want in the mask.',
};
const COLOR = '#eb5728', MIN_BOX = 8, MAX_UNDO = 20;
const $ = (q) => element.querySelector(q);
const canvas = $('canvas'), ctx = canvas.getContext('2d'), slider = $('input'), hint = $('.hint');
const undoButton = $('[data-do=undo]'), clearButton = $('[data-do=clear]');
let photo = null, mask = null, key = '', tool = 'box', history = [], start = null, last = null, hover = null, before = null, loading = 0;

const sheet = (from) => {
  const c = document.createElement('canvas');
  c.width = canvas.width; c.height = canvas.height;
  if (from) c.getContext('2d').drawImage(from, 0, 0, c.width, c.height);
  return c;
};
const erasing = () => tool === 'unbox' || tool === 'eraser';
const boxTool = () => tool === 'box' || tool === 'unbox';
const picture = (src) => new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = src; });
const isEmpty = () => {
  const d = mask.getContext('2d').getImageData(0, 0, mask.width, mask.height).data;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 127) return false;
  return true;
};

function draw() {
  if (!photo) return;
  ctx.drawImage(photo, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 0.5; ctx.drawImage(mask, 0, 0); ctx.globalAlpha = 1;
  const unit = canvas.width / (canvas.clientWidth || canvas.width);      // one pixel on the screen
  const line = (path) => {      // white under color, so it shows on every photo
    for (const [color, width] of [['#fff', 4], [erasing() ? '#1d4ed8' : COLOR, 2]]) {
      ctx.strokeStyle = color; ctx.lineWidth = width * unit; ctx.beginPath(); path(); ctx.stroke();
    }
  };
  if (start && boxTool()) {
    ctx.fillStyle = erasing() ? 'rgba(29,78,216,.25)' : 'rgba(235,87,40,.35)';
    ctx.fillRect(start.x, start.y, last.x - start.x, last.y - start.y);
    line(() => ctx.rect(start.x, start.y, last.x - start.x, last.y - start.y));
  } else if (hover && !boxTool()) line(() => ctx.arc(hover.x, hover.y, slider.value / 2, 0, 7));
}

function buttons() {
  element.querySelectorAll('[data-tool]').forEach((b) => {
    b.classList.toggle('on', b.dataset.tool === tool);
    b.setAttribute('aria-pressed', b.dataset.tool === tool);
  });
  $('.size').classList.toggle('off', boxTool());
  hint.textContent = HINTS[tool];
  undoButton.disabled = !history.length;
  clearButton.disabled = !mask || isEmpty();
}

function send() {
  const out = sheet(), c = out.getContext('2d');
  c.fillStyle = '#fff'; c.fillRect(0, 0, out.width, out.height);
  c.globalCompositeOperation = 'destination-in'; c.drawImage(mask, 0, 0);
  c.globalCompositeOperation = 'destination-over'; c.fillStyle = '#000'; c.fillRect(0, 0, out.width, out.height);
  trigger('draw', { key, mask: out.toDataURL('image/png') });
}

function changed(old) {
  history.push(old);
  if (history.length > MAX_UNDO) history.shift();
  buttons(); draw(); send();
}

// a pointer that leaves the picture stays on its edge, so a box can reach the border without aiming
const at = (e) => {
  const r = canvas.getBoundingClientRect(), fit = (v, max) => Math.min(max, Math.max(0, v));
  return { x: fit((e.clientX - r.left) / r.width * canvas.width, canvas.width), y: fit((e.clientY - r.top) / r.height * canvas.height, canvas.height) };
};

function paint(from, to) {
  const c = mask.getContext('2d');
  c.globalCompositeOperation = erasing() ? 'destination-out' : 'source-over';
  c.strokeStyle = COLOR; c.lineWidth = +slider.value; c.lineCap = 'round';
  c.beginPath(); c.moveTo(from.x, from.y); c.lineTo(to.x, to.y + 0.01); c.stroke();
}

canvas.addEventListener('pointerdown', (e) => {
  if (!photo || e.button || start) return;
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  start = last = at(e); before = sheet(mask);
  if (!boxTool()) paint(start, start);
  draw();
});
canvas.addEventListener('pointermove', (e) => {
  hover = at(e);
  if (start) { if (!boxTool()) paint(last, hover); last = hover; }
  draw();
});
canvas.addEventListener('pointerleave', () => { hover = null; draw(); });
canvas.addEventListener('pointerup', () => {
  if (!start) return;
  const [a, b, old] = [start, last, before];
  start = before = null;
  if (boxTool()) {
    const x = Math.round(Math.min(a.x, b.x)), y = Math.round(Math.min(a.y, b.y));
    const w = Math.round(Math.max(a.x, b.x)) - x, h = Math.round(Math.max(a.y, b.y)) - y;
    if (w < MIN_BOX || h < MIN_BOX) { draw(); hint.textContent = 'That was only a click. Hold the button down and drag to make a box.'; return; }
    const c = mask.getContext('2d');
    c.globalCompositeOperation = 'source-over'; c.fillStyle = COLOR;
    if (erasing()) c.clearRect(x, y, w, h); else c.fillRect(x, y, w, h);
  }
  changed(old);
});
canvas.addEventListener('pointercancel', () => {
  if (!start) return;
  mask = before; start = before = null; draw();
});

element.querySelectorAll('[data-tool]').forEach((b) => b.addEventListener('click', () => { tool = b.dataset.tool; buttons(); draw(); }));
undoButton.addEventListener('click', () => { if (history.length && !start) { mask = history.pop(); buttons(); draw(); send(); } });
clearButton.addEventListener('click', () => { if (mask && !start) { const old = mask; mask = sheet(); changed(old); } });

async function open() {
  const v = props.value, turn = ++loading;
  photo = start = before = null;
  if (!v || !v.image) return;
  const [im, old] = await Promise.all([picture(v.image), v.mask ? picture(v.mask) : null]);
  if (turn !== loading) return;       // another image was opened while this one was loading
  canvas.width = im.naturalWidth; canvas.height = im.naturalHeight;
  photo = im; key = v.key; mask = sheet(old); history = [];
  buttons(); draw();
}
watch('value', open);
buttons(); open();
"""


def mask_editor() -> gr.HTML:
    return gr.HTML(None, html_template=TEMPLATE, css_template=STYLE, js_on_load=SCRIPT)


def _url(im: Image.Image, kind: str) -> str:
    buf = io.BytesIO()
    im.save(buf, kind, **({"quality": 92} if kind == "JPEG" else {}))
    return f"data:image/{kind.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def editor_value(key: str, im: Image.Image, mask: Image.Image | None = None) -> dict:
    """What the canvas shows. The key comes back with every change, so a late change never lands on another image."""
    clear = None
    if mask is not None:
        clear = Image.new("RGBA", mask.size, (235, 87, 40, 0))
        clear.putalpha(mask.convert("L"))
    return {"key": key, "image": _url(im.convert("RGB"), "JPEG"), "mask": _url(clear, "PNG") if clear else None}


def drawn_mask(url: str) -> Image.Image:
    """The mask the browser sent: white is furniture, black is everything else"""
    try:
        im = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2], validate=True)), formats=["PNG"])
        return im.convert("L").point(lambda v: 255 if v > 127 else 0)
    except (OSError, ValueError, binascii.Error, Image.DecompressionBombError):
        raise SozoError("The mask did not arrive. Draw it again.") from None
