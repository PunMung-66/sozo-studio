#!/usr/bin/env bash
# Move to the newest version tag on GitHub (v1.2.3) and restart Sozo Studio (systemd runs this every 5 minutes)
# A push without a tag changes nothing here. To stay on a version or go back, put SOZO_VERSION=v1.2.3 in .env
# It always waits until the job queue is empty, and goes back by itself if the new version does not open
set -euo pipefail

APP="${SOZO_APP:-/opt/sozo-studio}"
SERVICE="${SOZO_SERVICE:-sozo-studio}"
export PATH="$HOME/.local/bin:$PATH"

install_version() {        # install the packages in uv.lock, add new profiles (keeps existing ones), restart
    uv sync --frozen --no-dev --quiet || return 1
    mkdir -p "$SOZO_WORKSPACE/profiles"
    local f
    for f in configs/profiles/*.yaml; do
        [ -e "$SOZO_WORKSPACE/profiles/${f##*/}" ] || cp "$f" "$SOZO_WORKSPACE/profiles/"
    done
    systemctl restart "$SERVICE" || return 1
    for _ in $(seq 30); do
        sleep 2
        curl -fsS -m 3 -o /dev/null "http://$SOZO_HOST:${SOZO_PORT:-7860}/" 2>/dev/null && return 0
    done
    return 1
}

busy() {                   # is a job waiting or running?
    python3 - "$SOZO_WORKSPACE/jobs" <<'PY'
import json, pathlib, sys
for p in pathlib.Path(sys.argv[1]).glob("*.json"):
    try:
        if json.loads(p.read_text(encoding="utf-8")).get("status") in ("queued", "running"):
            sys.exit(0)
    except ValueError:      # the file is being written right now, so count it as a job
        sys.exit(0)
sys.exit(1)
PY
}

ci_state() {               # CI result for this commit on GitHub: pass, wait or fail (the repo must be public)
    local repo
    repo=$(git remote get-url origin | sed -nE 's#^(https://|git@)github\.com[:/](.+)$#\2#p')
    repo="${repo%.git}"
    [ -n "$repo" ] || { echo pass; return; }
    { curl -fsS -m 15 "https://api.github.com/repos/$repo/commits/$1/check-runs" || echo '{}'; } | python3 -c '
import json, sys
runs = json.load(sys.stdin).get("check_runs") or []
bad = [r for r in runs if r["status"] == "completed" and r["conclusion"] not in ("success", "skipped", "neutral")]
print("fail" if bad else "wait" if not runs or any(r["status"] != "completed" for r in runs) else "pass")'
}

main() {
    cd "$APP"
    set -a; . ./.env; set +a
    if ! GIT_TERMINAL_PROMPT=0 git fetch --quiet --tags --force origin 2>/dev/null; then
        echo "Cannot get updates from GitHub (no network, or the repo does not exist yet). Will try again next time."
        return 0
    fi
    local old new tag bad=.git/sozo-bad-commit
    tag="${SOZO_VERSION:-$(git tag --list 'v*' --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -n 1 || true)}"
    [ -n "$tag" ] || return 0                                  # no version tag yet
    old=$(git rev-parse HEAD)
    new=$(git rev-parse --verify "refs/tags/$tag^{commit}")
    [ "$old" = "$new" ] && return 0
    [ "$(cat "$bad" 2>/dev/null)" = "$new" ] && return 0       # this version did not open before; wait for the next tag
    case "$(ci_state "$new")" in
        wait) echo "$tag is waiting for CI on GitHub"; return 0 ;;
        fail) echo "$tag failed CI, so it was not installed. Fix it and push a new tag." >&2; return 0 ;;
    esac
    if busy; then
        echo "$tag is available, but there are jobs in the queue. Waiting for them to finish."
        return 0
    fi
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        echo "Files on this server were edited by hand, so the update was stopped. See: git -C $APP status" >&2
        return 1
    fi
    git checkout --quiet --detach "$new"
    if install_version; then
        echo "Updated ${old:0:7} -> $tag (${new:0:7})"
        return 0
    fi
    echo "$tag did not open. Going back to ${old:0:7}" >&2
    echo "$new" > "$bad"
    git checkout --quiet --detach "$old"
    install_version || echo "It still does not open after going back. See: journalctl -u $SERVICE" >&2
    return 1
}

main "$@"; exit
