#!/usr/bin/env bash
# สำรอง workspace ขึ้น Google Drive ไฟล์ที่ถูกลบหรือแก้จะย้ายไปโฟลเดอร์ old/<วันที่> ไม่หายทันที
set -euo pipefail
set -a; . /opt/sozo-studio/.env; set +a
remote="${SOZO_BACKUP:-gdrive:sozo-backup}"
rclone sync "$SOZO_WORKSPACE" "$remote/current" --backup-dir "$remote/old/$(date +%F)" --exclude "/jobs/.lock" --stats-one-line -v
