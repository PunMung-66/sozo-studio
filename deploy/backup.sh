#!/usr/bin/env bash
# Back up the workspace to Google Drive. Deleted or changed files move to old/<date> instead of disappearing.
set -euo pipefail
set -a; . /opt/sozo-studio/.env; set +a
remote="${SOZO_BACKUP:-gdrive:sozo-backup}"
rclone sync "$SOZO_WORKSPACE" "$remote/current" --backup-dir "$remote/old/$(date +%F)" --exclude "/jobs/.lock" --stats-one-line -v
