#!/usr/bin/env bash
# Install Sozo Studio as a service on the shared server (Rocky Linux). Safe to run again; it keeps existing data.
# Usage: put the project in /opt/sozo-studio, then run  bash deploy/install.sh <this server's Tailscale IP>
set -euo pipefail
host="${1:?give the IP of this server on the private network}"
cd /opt/sozo-studio
export PATH="$HOME/.local/bin:$PATH"

dnf install -y -q rsync rclone git
[ -e .env ] || cat > .env <<ENV
SOZO_HOST=$host
SOZO_WORKSPACE=/var/lib/sozo
SOZO_DISCORD_WEBHOOK=
ENV
chmod 600 .env
set -a; . ./.env; set +a

# servers.yaml and the profiles live in the workspace, so editing them here never clashes with git
mkdir -p "$SOZO_WORKSPACE/profiles"
# after installing, put the training server's IP and user in $SOZO_WORKSPACE/servers.yaml
[ -e "$SOZO_WORKSPACE/servers.yaml" ] || cp configs/servers.yaml "$SOZO_WORKSPACE/"
for f in configs/profiles/*.yaml; do
    [ -e "$SOZO_WORKSPACE/profiles/${f##*/}" ] || cp "$f" "$SOZO_WORKSPACE/profiles/"
done

uv sync --frozen --no-dev
cp deploy/*.service deploy/*.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now sozo-studio.service sozo-update.timer sozo-backup.timer
systemctl restart sozo-studio.service
