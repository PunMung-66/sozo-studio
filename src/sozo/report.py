"""The report for each test: one HTML file with every picture, for people to judge the quality by eye, and CSV files for spreadsheets"""

from __future__ import annotations

import base64
import csv
import io
from html import escape
from pathlib import Path

from PIL import Image

from .config import Workspace, read_json, write_text
from .runs import Runs
from .scoring import GROUPS, METRICS, weakest

CSS = """
:root{--ink:#1f2421;--soft:#5d665f;--line:#dfe3de;--bg:#f7f8f5;--card:#fff;--accent:#c4501f;--bar:#3f7d6b}
@media(prefers-color-scheme:dark){:root{--ink:#eceeea;--soft:#a3ada5;--line:#363c38;--bg:#171a18;--card:#202422;--accent:#f0834f;--bar:#6fb8a2}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Noto Sans Thai","Leelawadee UI",system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:32px 20px 64px}h1{font-size:26px;margin:0}h2{font-size:18px;margin:36px 0 10px}
p{margin:4px 0;color:var(--soft)}.big{display:flex;flex-wrap:wrap;gap:36px;margin:22px 0}.big b{display:block;font-size:34px;line-height:1.2}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--line)}
.bar{display:inline-block;height:8px;border-radius:4px;background:var(--bar);vertical-align:middle}.warn{color:var(--accent)}
.scroll{overflow-x:auto}svg{width:100%;height:auto}
.room{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:0 0 18px}.room p{color:var(--ink)}
.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:10px;font-size:13px}.shots img{width:100%;max-width:460px;display:block;border-radius:4px;margin-bottom:6px}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;overflow-x:auto;font-size:13px}main{max-width:1240px!important}
"""


def _img(path: Path, size: int = 460) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return f'<img alt="" src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def loss_svg(points: list) -> str:
    if len(points) < 2:
        return ""
    step = max(1, len(points) // 400)
    pts = points[::step]
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    span, last = (hi - lo) or 1, pts[-1][0] or 1
    line = " ".join(f"{50 + 740 * x / last:.1f},{10 + 150 * (hi - y) / span:.1f}" for x, y in pts)
    return (f'<svg viewBox="0 0 800 190" role="img" aria-label="loss"><g fill="var(--soft)" font-size="12">'
            f'<text x="0" y="16">{hi:.3f}</text><text x="0" y="162">{lo:.3f}</text><text x="50" y="184">step 0</text>'
            f'<text x="790" y="184" text-anchor="end">step {last}</text></g>'
            f'<polyline points="{line}" fill="none" stroke="var(--bar)" stroke-width="2"/></svg>')


def pictures(ws: Workspace, folder: Path, scores: dict) -> str:
    """Every test image: the original room, then one picture per seed. The lowest scores come first."""
    tasks, rooms = {t["id"]: t for t in read_json(folder / "tasks.json")}, {}
    for image_id, r in scores["per_image"].items():
        rooms.setdefault(r["prompt_id"], []).append((image_id, r))
    out = ""
    for name, shots in sorted(rooms.items(), key=lambda kv: sum(r["score"] for _, r in kv[1]) / len(kv[1])):
        original = ws.data / tasks[shots[0][0]]["image"]
        cells = f"<div>{_img(original) if original.exists() else ''}Original room</div>"
        for image_id, r in shots:
            wrong = "<br>".join(escape(q) for q in r["wrong"])
            room = "".join(f" · {m.upper()} {r[m]:.2f}" for m in METRICS if r.get(m) is not None)
            cells += f"<div>{_img(folder / 'images' / f'{image_id}.png')}<b>{r['score']}%</b> seed {r['seed']}{room}<br><span class=warn>{wrong}</span></div>"
        out += f"<div class=room><p><b>{escape(name)}</b> {escape(shots[0][1]['prompt'])}</p><div class=shots>{cells}</div></div>"
    return ("<h2>All pictures</h2><p>Look at the quality with your own eyes: shape, light, shadows and edges. The lowest scores come first. "
            f"Orange text shows the questions Qwen answered no to.</p>{out}")


def section(ws: Workspace, folder: Path, base_folder: Path | None) -> str:
    s = read_json(folder / "scores.json")
    base = read_json(base_folder / "scores.json") if base_folder else None
    out = [pictures(ws, folder, s)]
    if weak := weakest(s):
        out.append("<h2>Weakest points</h2><p>Collect more training images for these</p><table>" + "".join(
            f"<tr><td>{escape(k)}</td><td>{v}%</td><td>{n} questions</td></tr>" for k, v, n in weak) + "</table>")
    for g, title in GROUPS.items():
        rows = s["groups"].get(g)
        if not rows:
            continue
        head = "<th>plain SDXL</th><th>difference</th>" if base else ""
        body = ""
        for k, v in rows.items():
            b = base["groups"].get(g, {}).get(k) if base else None
            extra = f"<td>{b['score']}%</td><td>{v['score'] - b['score']:+.1f}</td>" if b else ("<td></td><td></td>" if base else "")
            body += (f"<tr><td>{escape(k)}</td><td>{v['score']}% <span class=bar style='width:{v['score'] * 1.2:.0f}px'></span></td>"
                     f"{extra}<td>{v['n']}</td></tr>")
        out.append(f"<h2>By {title.lower()}</h2><div class=scroll><table><tr><th></th><th>score</th>{head}<th>questions</th></tr>{body}</table></div>")
    return "".join(out)


def config_name(run: dict) -> str:
    return f"{run['profile_name']}{' (edited)' if run.get('profile_edited') else ''}" if run["profile"] else "-"


def write(ws: Workspace, run_id: str, key: str = "") -> Path:
    """key = which test of the run. Without it, the report has only the training."""
    runs = Runs(ws)
    run, folder = runs.get(run_id), runs.dir(run_id)
    big, body, title = "", "", run["id"]
    if key:
        r, folder = run["tests"][key], runs.test_dir(run_id, key)
        title = f"{run['id']}, {r['name']}"
        base = runs.baseline_for(run, r)
        diff = f"{r['score'] - base[0]['tests'][base[1]]['score']:+.1f} vs plain SDXL" if base else "plain SDXL not tested yet" if run["kind"] == "train" else ""
        big += f"<div>Prompt match<b>{r['score']}%</b><span>{diff}{' (quick test)' if r['quick'] else ''}</span></div>"
        for m, label in METRICS.items():
            if r.get(m) is not None:
                big += f"<div>{label}<b>{r[m]:.3f}</b><span>{'higher' if m == 'ssim' else 'lower'} is better</span></div>"
        if r["fake"]:
            body += "<p class=warn>This score comes from a fake checker. It is only for trying the system.</p>"
        if r.get("metrics_error"):
            body += f"<p class=warn>SSIM and LPIPS could not be measured: {escape(r['metrics_error'])}</p>"
        body += section(ws, folder, runs.test_dir(base[0]["id"], base[1]) if base else None)
    if t := run.get("train"):
        big += f"<div>Training time<b>{t['seconds'] / 60:.0f} min</b><span>{escape(str(t['gpu'].get('device', '')))}</span></div>"
        body += "<h2>loss</h2>" + loss_svg(read_json(runs.dir(run_id) / "loss.json", []))
    if run["profile"]:
        rows = [("config file", config_name(run)), ("dataset", f"{run['dataset']} ({run['images']} images)"), ("started from", run.get("start_from") or "plain SDXL")]
        rows += [(f"{s}.{k}", v) for s in ("lora", "train", "mask", "advanced") for k, v in run["profile"][s].items()]
        text = (runs.dir(run_id) / "profile.yaml").read_text(encoding="utf-8")
        body += ("<h2>Training config</h2><table>" + "".join(f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>" for k, v in rows) + "</table>"
                 f"<h2>The config file as it was written</h2><pre>{escape(text)}</pre>")
    html = (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{escape(title)}</title><style>{CSS}</style><main><h1>{escape(title)}</h1>"
            f"<p>Style {escape(run['style'])} · {escape(run['created'])} · {escape(run['note'] or '')}</p><div class=big>{big}</div>{body}</main></html>")
    path = folder / f"{run_id}{'_' + key if key else ''}.html"
    write_text(path, html)
    return path


# ---------------------------------------------------- CSV
def _write_csv(path: Path, rows: list[dict]) -> Path:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, list(rows[0]))
        w.writeheader()
        w.writerows({k: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@" else v for k, v in r.items()} for r in rows)    # text must not run as a formula in Excel
    write_text(path, "\ufeff" + buf.getvalue())      # the mark at the start makes Excel read Thai letters correctly
    return path


def csv_test(ws: Workspace, run_id: str, key: str) -> Path:
    """One row per picture"""
    runs = Runs(ws)
    run, folder = runs.get(run_id), runs.test_dir(run_id, key)
    rows = [{"run": run_id, "config": config_name(run), "test_set": run["tests"][key]["name"], "image": r["prompt_id"], "seed": r["seed"], "prompt": r["prompt"],
             "prompt_match": r["score"], "ssim": r.get("ssim"), "lpips": r.get("lpips"), "failed_questions": " | ".join(r["wrong"])}
            for r in read_json(folder / "scores.json")["per_image"].values()]
    return _write_csv(folder / f"{run_id}_{key}.csv", rows)


def csv_all(ws: Workspace) -> Path:
    """One row per test. A run without a test has one row with empty scores."""
    rows = []
    for run in Runs(ws).all():
        p = run["profile"]
        about = {"run": run["id"], "style": run["style"], "config": config_name(run), "dataset": run["dataset"], "training_images": run["images"],
                 "start_from": run.get("start_from"), "rank": p["lora"]["rank"] if p else None, "epochs": p["train"]["epochs"] if p else None,
                 "learning_rate": p["train"]["learning_rate"] if p else None, "note": run["note"], "status": run["status"]}
        for t in list(run["tests"].values()) or [{}]:
            rows.append({**about, "test_set": t.get("name"), "test_type": ("quick" if t["quick"] else "full") if t else None,
                         "seeds": " ".join(map(str, t.get("seeds", []))), "pictures": t.get("images"), "prompt_match": t.get("score"),
                         "ssim": t.get("ssim"), "lpips": t.get("lpips"), "test_code": t.get("fingerprint"), "time": t.get("time") or run["created"]})
    return _write_csv(ws.root / "sozo-all-tests.csv", rows)
