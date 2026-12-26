"""The sozo commands. Everything can also be done on the web page; these are for people who like the terminal."""

from __future__ import annotations

import argparse
import re
import sys
import time

from .config import SozoError, load_env, workspace


def ws_from(args):
    return workspace(args.example)


def follow(ws, jobs: list[dict]) -> int:
    """Run the queue until these jobs finish. If the web page is already running the queue, just watch."""
    from .jobs import ACTIVE, STATUS, Queue
    import threading
    q, stop, ids = Queue(ws), threading.Event(), [j["id"] for j in jobs]
    threading.Thread(target=lambda: q.serve(stop, log=print), daemon=True).start()
    shown = ""
    try:
        while True:
            now = [q.get(i) for i in ids]
            text = " | ".join(f"{j['kind']}: {STATUS[j['status']]} {j['stage'] if j['status'] == 'running' else ''}"
                              f"{' %d/%d' % (j['done'], j['total']) if j['status'] == 'running' and j['total'] else ''}" for j in now)
            if text != shown:
                print(text, flush=True)
                shown = text
            if not any(j["status"] in ACTIVE for j in now):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped watching. The job on the training server keeps running. Open `uv run sozo studio` to follow it.")
        return 130
    finally:
        stop.set()
    for j in now:
        if j["error"]:
            print("Reason:", j["error"], file=sys.stderr)
    return 0 if all(j["status"] == "done" for j in now) else 1


def cmd_studio(args) -> int:
    from .ui.app import launch
    launch(ws_from(args), args.host, args.port)
    return 0


def cmd_train(args) -> int:
    from .dataset import Dataset
    from .jobs import Queue, preflight
    from .runs import Runs, load_profile
    ws = ws_from(args)
    versions = Dataset(ws).versions()
    if not versions and not args.data:
        raise SozoError("There is no dataset version yet. Create one on the Dataset page first.")
    version = args.data or versions[-1]["name"]
    test = "none" if args.no_test else "quick" if args.quick else "full"
    stops, warns = preflight(ws, load_profile(ws, args.profile), version, test)
    for w in warns:
        print("Warning:", w)
    if stops:
        raise SozoError("\n".join(stops))
    run = Runs(ws).create_training(ws.profile_path(args.profile).read_text(encoding="utf-8"), args.profile, version, args.name)
    print(f"Run {run['id']} uses dataset {version} ({run['images']} images)")
    return follow(ws, Queue(ws).add_training(run, test)) or show(ws, run["id"])


def cmd_baseline(args) -> int:
    from .jobs import Queue
    from .runs import Runs
    ws = ws_from(args)
    run = Runs(ws).create_baseline(args.style)
    return follow(ws, Queue(ws).add_test(run, quick=args.quick)) or show(ws, run["id"])


def cmd_test(args) -> int:
    from .jobs import Queue
    from .runs import Runs
    ws = ws_from(args)
    run = Runs(ws).get(args.run)
    if args.holdout and input("Use holdout only once, on the best run. Type the run name to confirm: ").strip() != run["id"]:
        raise SozoError("Cancelled")
    return follow(ws, Queue(ws).add_test(run, "holdout" if args.holdout else "test", args.quick)) or show(ws, run["id"])


def show(ws, run_id: str) -> int:
    from .runs import Runs
    runs = Runs(ws)
    r = runs.get(run_id)
    for which in ("test", "holdout"):
        if r.get(which):
            base = runs.baseline_for(r, which)
            print(f"{which}: {r[which]['score']}%" + (f" (baseline {base[which]['score']}%)" if base else ""))
    print("Report:", runs.dir(run_id) / "report.html")
    return 0


def cmd_runs(args) -> int:
    from .runs import Runs
    rows = Runs(ws_from(args)).all()
    if not rows:
        print("No runs yet")
    for r in rows:
        s = lambda k: f"{r[k]['score']}%" if r.get(k) else "-"  # noqa: E731
        print(f"{r['id']:<32} {r['style']:<11} {r['dataset'] or '-':<6} test {s('test'):<7} holdout {s('holdout'):<7} {r['status']}")
    return 0


def cmd_server(args) -> int:
    from .remote import Target
    ws = ws_from(args)
    cfg = ws.servers()
    if args.action == "list":
        for name, s in cfg["servers"].items():
            print(f"{'*' if name == cfg['target'] else ' '} {name:<12} {s.get('user', '')}{'@' if s.get('host') else ''}{s.get('host', 'this computer')}")
        return 0
    if args.action == "use":
        ws.server(args.name or "")
        path = ws.cfg("servers.yaml")
        path.write_text(re.sub(r"(?m)^target:\s*[^\s#]+", f"target: {args.name}", path.read_text(encoding="utf-8")), encoding="utf-8")
        print("Now using", args.name)
        return 0
    target = Target(ws, args.name)
    if args.action == "setup":
        return target.setup()
    results = target.check()
    for ok, text in results:
        print("✓" if ok else "✗", text)
    return 0 if all(ok for ok, _ in results) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sozo", description=__doc__)
    ap.add_argument("--example", action="store_true", help="use the example data, kept apart from your real data")
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--example", action="store_true", default=argparse.SUPPRESS, help="use the example data, kept apart from your real data")

    def add(name, func, help_):
        p = sub.add_parser(name, help=help_, parents=[common])
        p.set_defaults(func=func)
        return p

    p = add("studio", cmd_studio, "open the web page (the only command you need)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p = add("train", cmd_train, "train with a profile, then test")
    p.add_argument("profile")
    p.add_argument("--data", help="dataset version (default: the newest)")
    p.add_argument("--name", default="", help="run name")
    p.add_argument("--quick", action="store_true", help="quick test with one seed")
    p.add_argument("--no-test", action="store_true")
    p = add("baseline", cmd_baseline, "test plain SDXL, to compare against")
    p.add_argument("style")
    p.add_argument("--quick", action="store_true")
    p = add("test", cmd_test, "test a run again, or run the holdout test")
    p.add_argument("run")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--holdout", action="store_true")
    add("runs", cmd_runs, "list all runs")
    p = add("server", cmd_server, "list, check, set up or switch the training server")
    p.add_argument("action", choices=["list", "check", "setup", "use"])
    p.add_argument("name", nargs="?")
    args = ap.parse_args(argv)
    load_env()
    try:
        return args.func(args)
    except SozoError as exc:
        print("Error:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
