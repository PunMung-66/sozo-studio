"""Runs on the training server (target). A single file, sent with every job, so there is nothing to install.

    python sozo_worker.py <job folder>

Reads job.json in the job folder, then does one of these
    train     make a dataset folder for OneTrainer and train -> out/adapter.safetensors, out/loss.json
    generate  load SDXL Inpainting once, then make every image in the list -> out/images/*.png

Must run with the Python in OneTrainer's venv (it already has torch, diffusers and peft)
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class Progress:
    def __init__(self, path: Path):
        self.path, self.last = path, 0.0

    def __call__(self, stage: str, done: int = 0, total: int = 0, force: bool = False) -> None:
        if force or time.time() - self.last > 1:
            self.last = time.time()
            write_json(self.path, {"stage": stage, "done": done, "total": total, "time": time.time()})


def gpu_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu"}
    p = torch.cuda.get_device_properties(0)
    return {"device": p.name, "vram_gb": round(p.total_memory / 1024**3, 1), "torch": torch.__version__}


# ------------------------------------------------------------------ train
def link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_dataset(job: dict, store: Path, out: Path) -> None:
    """The format OneTrainer reads: a.png + a-masklabel.png (white = furniture) + a.txt (caption)"""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for it in job["items"]:
        link(store / it["image"], out / f"{it['id']}.png")
        link(store / it["mask"], out / f"{it['id']}-masklabel.png")
        (out / f"{it['id']}.txt").write_text(it["caption"], encoding="utf-8")


def read_losses(tb_dir: Path) -> list:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    points = {}
    for f in sorted(tb_dir.rglob("events.out.tfevents.*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        if "smooth_loss/train_step" in acc.Tags().get("scalars", []):
            points.update({e.step: round(e.value, 6) for e in acc.Scalars("smooth_loss/train_step")})
    return sorted(points.items())


def train(job: dict, job_dir: Path, store: Path, progress: Progress) -> None:
    ot = Path(os.path.expanduser(job["onetrainer_dir"]))
    ot = ot if ot.is_absolute() else store.parent / ot
    if not (ot / "scripts/train.py").exists():
        raise SystemExit(f"OneTrainer not found at {ot}. Run `uv run sozo server setup` first.")
    out = job_dir / "out"
    build_dataset(job, store, job_dir / "dataset")
    config = json.loads(json.dumps(job["config"]).replace("{JOB}", str(job_dir)).replace("{STORE}", str(store)))
    write_json(job_dir / "onetrainer.json", config)
    progress("Loading the model", force=True)
    started = time.time()
    # --preset-path tells OneTrainer the config is in the current format; our values go on top of the preset
    proc = subprocess.Popen(
        [sys.executable, "-u", "scripts/train.py", "--preset-path", job["preset"],
         "--config-path", str(job_dir / "onetrainer.json")],
        cwd=ot, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    pattern = re.compile(rb"epoch:\s+\d+%.*?(\d+)/(\d+)")
    buf = b""
    while chunk := proc.stdout.read1(4096):
        sys.stdout.buffer.write(chunk.replace(b"\r", b"\n"))
        sys.stdout.flush()
        buf = (buf + chunk)[-4000:]
        if found := pattern.findall(buf):
            progress("Training (epoch)", int(found[-1][0]), int(found[-1][1]))
    code = proc.wait()
    final = out / "adapter.safetensors"
    if code != 0 or not final.exists():
        raise SystemExit(f"OneTrainer ended with code {code} and {'an' if final.exists() else 'no'} adapter file. See the log above for the reason.")
    saves = sorted((job_dir / "workspace/save").glob("*.safetensors")) if (job_dir / "workspace/save").exists() else []
    for f in saves:
        m = re.search(r"-save-(\d+)-(\d+)-(\d+)", f.name)      # step - epoch - step within the epoch
        (out / "checkpoints").mkdir(exist_ok=True)
        shutil.move(str(f), out / "checkpoints" / (f"epoch{int(m[2]):04d}.safetensors" if m else f.name))
    losses = read_losses(job_dir / "workspace/tensorboard")
    write_json(out / "loss.json", losses)
    write_json(out / "info.json", {"seconds": round(time.time() - started), "steps": losses[-1][0] + 1 if losses else None,
                                   "gpu": gpu_info(), "onetrainer_commit": git_head(ot)})
    shutil.rmtree(job_dir / "dataset", ignore_errors=True)
    shutil.rmtree(job_dir / "cache", ignore_errors=True)


def git_head(path: Path) -> str:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


# ------------------------------------------------------------------ generate
def load_pipe(model: str):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    cuda = torch.cuda.is_available()
    kw = {"torch_dtype": torch.float16 if cuda else torch.float32, "use_safetensors": True}
    try:
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(model, variant="fp16" if cuda else None, **kw)
    except (ValueError, OSError) as exc:
        if "variant" not in str(exc) and "fp16" not in str(exc):
            raise
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(model, **kw)
    if not cuda:
        print("No GPU found. This will be very slow.", flush=True)
        return pipe, "cpu"
    if torch.cuda.mem_get_info()[0] < 12 * 1024**3:
        print("Less than 12 GB of free VRAM, so using CPU offload (slower)", flush=True)
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, "cuda"


def zoom_box(mask, zoom: float) -> tuple:
    """The square part of the photo to work on: the mask box with room around it, so small furniture gets enough pixels.
    zoom 2 = a square twice as wide as the longest side of the box. 0 = always the whole photo."""
    w, h = mask.size
    box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if not zoom or not box:
        return 0, 0, w, h
    x1, y1, x2, y2 = box
    side = round(max(x2 - x1, y2 - y1, min(w, h) / 4) * zoom)
    if side >= min(w, h):
        return 0, 0, w, h
    x = min(max(0, (x1 + x2 - side) // 2), w - side)
    y = min(max(0, (y1 + y2 - side) // 2), h - side)
    return x, y, x + side, y + side


def put_back(room, mask, img, part: tuple, keep_room: bool):
    """Put the new part into the photo. keep_room = everything outside the mask stays exactly as in the original."""
    from PIL import Image, ImageChops, ImageFilter

    out = room.copy()
    out.paste(img.convert("RGB").resize((part[2] - part[0], part[3] - part[1]), Image.LANCZOS), part[:2])
    if not keep_room:
        return out
    hard = mask.point(lambda v: 255 if v > 127 else 0)
    # soft edge, only on the inside of the mask, so nothing outside it changes
    soft = ImageChops.multiply(hard, hard.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.GaussianBlur(4)))
    return Image.composite(out, room, soft)


def generate(job: dict, job_dir: Path, store: Path, progress: Progress) -> None:
    import torch
    from PIL import Image

    g, images = job["generation"], job_dir / "out/images"
    images.mkdir(parents=True, exist_ok=True)
    todo = [t for t in job["tasks"] if not (images / f"{t['id']}.png").exists()]
    todo.sort(key=lambda t: t["adapter"] or "")
    total, done = len(job["tasks"]), len(job["tasks"]) - len(todo)
    progress("Loading the model", done, total, force=True)
    started = time.time()
    if todo:
        pipe, device = load_pipe(g["model"])
        current = None
        for t in todo:
            if t["adapter"] != current:
                if current is not None:
                    pipe.unload_lora_weights()
                if t["adapter"]:
                    a = job["adapters"][t["adapter"]]
                    pipe.load_lora_weights(str(store / a["path"]), adapter_name="sozo")
                    pipe.set_adapters(["sozo"], adapter_weights=[a["scale"]])
                current = t["adapter"]
                print("adapter:", current or "none (baseline)", flush=True)
            room = Image.open(store / t["image"]).convert("RGB")
            mask = Image.open(store / t["mask"]).convert("L")
            part = zoom_box(mask, g.get("zoom") or 0)
            small_room, small_mask = (im.crop(part).resize(room.size, how) for im, how in ((room, Image.LANCZOS), (mask, Image.NEAREST)))
            img = pipe(prompt=t["prompt"], negative_prompt=g.get("negative_prompt") or None, image=small_room, mask_image=small_mask,
                       width=room.width, height=room.height, strength=g["strength"], num_inference_steps=g["steps"],
                       guidance_scale=g["guidance"],
                       generator=torch.Generator(device).manual_seed(t["seed"])).images[0]
            img = put_back(room, mask, img, part, g.get("keep_room", False))
            img.save(images / f"{t['id']}.tmp.png")
            os.replace(images / f"{t['id']}.tmp.png", images / f"{t['id']}.png")
            done += 1
            progress("Generating images", done, total)
            print(f"[{done}/{total}] {t['id']}", flush=True)
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()
    if job.get("metrics"):
        write_json(job_dir / "out/metrics.json", measure_rooms(job["tasks"], images, store, progress))
    progress("Images done", done, total, force=True)
    write_json(job_dir / "out/info.json", {"seconds": round(time.time() - started), "gpu": gpu_info()})


# ------------------------------------------------------------------ how well the room was kept
def measure_rooms(tasks: list, images: Path, store: Path, progress: Progress) -> dict:
    """SSIM and LPIPS of the area outside the mask (from the team's metrics.py). Returns {"images": {id: {ssim, lpips}}, "error": ""}

    A problem here must not lose the generated images, so it is only written down.
    """
    try:
        import lpips
        import numpy as np
        import torch
        from PIL import Image
        from skimage.metrics import structural_similarity

        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()

        def tensor(a):
            return torch.from_numpy(np.array(a)).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1

        out = {}
        for n, t in enumerate(tasks, 1):
            made = Image.open(images / f"{t['id']}.png").convert("RGB")
            room = np.asarray(Image.open(store / t["image"]).convert("RGB").resize(made.size, Image.LANCZOS))
            mask = np.asarray(Image.open(store / t["mask"]).convert("L").resize(made.size, Image.NEAREST)) > 127
            # put the original back inside the mask, so the new furniture does not count as a change of the room
            outside = np.where(mask[..., None], room, np.asarray(made))
            _, same = structural_similarity(room, outside, channel_axis=-1, data_range=255, full=True)
            with torch.no_grad():
                far = net(tensor(room), tensor(outside))[0, 0].cpu().numpy()
            keep = ~mask
            if keep.any():
                out[t["id"]] = {"ssim": round(float(same.mean(-1)[keep].mean()), 4), "lpips": round(float(far[keep].mean()), 4)}
            progress("Measuring the rooms (SSIM, LPIPS)", n, len(tasks))
        return {"images": out, "error": ""}
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        print("SSIM and LPIPS could not be measured:", text, flush=True)
        return {"images": {}, "error": text[:300]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    job_dir = Path(sys.argv[1]).resolve()
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    (job_dir / "out").mkdir(exist_ok=True)
    store = job_dir.parent.parent / "store"
    {"train": train, "generate": generate}[job["kind"]](job, job_dir, store, Progress(job_dir / "progress.json"))


if __name__ == "__main__":
    main()
