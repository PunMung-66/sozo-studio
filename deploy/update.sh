#!/usr/bin/env bash
# ใช้ tag เวอร์ชันล่าสุดจาก GitHub (v1.2.3) แล้วรีสตาร์ต Sozo Studio (systemd เรียกทุก 5 นาที)
# push ที่ไม่ติด tag ไม่มีผลกับเครื่องนี้ ถ้าอยากล็อกหรือถอยเวอร์ชัน ใส่ SOZO_VERSION=v1.2.3 ใน .env
# รอจนไม่มีงานในคิวก่อนเสมอ และถ้าเวอร์ชันใหม่เปิดไม่ขึ้นจะย้อนกลับเอง
set -euo pipefail

APP="${SOZO_APP:-/opt/sozo-studio}"
SERVICE="${SOZO_SERVICE:-sozo-studio}"
export PATH="$HOME/.local/bin:$PATH"

install_version() {        # ลง library ตาม uv.lock, เพิ่มโปรไฟล์ใหม่ (ไม่ทับของเดิม), แล้วเปิดใหม่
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

busy() {                   # มีงานรอหรือกำลังทำในคิว
    python3 - "$SOZO_WORKSPACE/jobs" <<'PY'
import json, pathlib, sys
for p in pathlib.Path(sys.argv[1]).glob("*.json"):
    try:
        if json.loads(p.read_text(encoding="utf-8")).get("status") in ("queued", "running"):
            sys.exit(0)
    except ValueError:      # ไฟล์กำลังถูกเขียน ถือว่ามีงาน
        sys.exit(0)
sys.exit(1)
PY
}

ci_state() {               # ผล CI ของ commit นี้บน GitHub: pass, wait หรือ fail (repo ต้องเป็น public)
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
        echo "ดึงจาก GitHub ไม่ได้ (เน็ตหลุด หรือยังไม่มี repo) จะลองใหม่รอบหน้า"
        return 0
    fi
    local old new tag bad=.git/sozo-bad-commit
    tag="${SOZO_VERSION:-$(git tag --list 'v*' --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -n 1 || true)}"
    [ -n "$tag" ] || return 0                                  # ยังไม่มี tag เวอร์ชัน
    old=$(git rev-parse HEAD)
    new=$(git rev-parse --verify "refs/tags/$tag^{commit}")
    [ "$old" = "$new" ] && return 0
    [ "$(cat "$bad" 2>/dev/null)" = "$new" ] && return 0       # เวอร์ชันนี้เคยเปิดไม่ขึ้น รอ tag ถัดไป
    case "$(ci_state "$new")" in
        wait) echo "$tag รอ CI บน GitHub"; return 0 ;;
        fail) echo "$tag ไม่ผ่าน CI จึงไม่อัปเดต แก้แล้วออก tag ใหม่" >&2; return 0 ;;
    esac
    if busy; then
        echo "มีเวอร์ชันใหม่ $tag แต่ยังมีงานในคิว รอให้เสร็จก่อน"
        return 0
    fi
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        echo "มีคนแก้ไฟล์บนเครื่องนี้โดยตรง จึงไม่อัปเดต ดูด้วย: git -C $APP status" >&2
        return 1
    fi
    git checkout --quiet --detach "$new"
    if install_version; then
        echo "อัปเดตแล้ว ${old:0:7} -> $tag (${new:0:7})"
        return 0
    fi
    echo "$tag เปิดไม่ขึ้น ย้อนกลับไป ${old:0:7}" >&2
    echo "$new" > "$bad"
    git checkout --quiet --detach "$old"
    install_version || echo "ย้อนกลับแล้วยังเปิดไม่ขึ้น ดู: journalctl -u $SERVICE" >&2
    return 1
}

main "$@"; exit
