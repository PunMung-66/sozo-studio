#!/usr/bin/env bash
# ติดตั้ง Sozo Studio เป็น service บน server กลาง (Rocky Linux) รันซ้ำได้ ไม่ทับข้อมูลเดิม
# ใช้: วางโปรเจกต์ไว้ที่ /opt/sozo-studio แล้วสั่ง  bash deploy/install.sh <IP ของเครื่องนี้ในวง Tailscale>
set -euo pipefail
host="${1:?ใส่ IP ของเครื่องนี้ในวงส่วนตัว}"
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

# servers.yaml และโปรไฟล์อยู่ใน workspace เพื่อให้แก้บนเครื่องนี้ได้โดยไม่ชนกับ git
mkdir -p "$SOZO_WORKSPACE/profiles"
# ใส่ IP และ user ของเครื่องเทรนใน $SOZO_WORKSPACE/servers.yaml หลังติดตั้ง
[ -e "$SOZO_WORKSPACE/servers.yaml" ] || cp configs/servers.yaml "$SOZO_WORKSPACE/"
for f in configs/profiles/*.yaml; do
    [ -e "$SOZO_WORKSPACE/profiles/${f##*/}" ] || cp "$f" "$SOZO_WORKSPACE/profiles/"
done

uv sync --frozen --no-dev
cp deploy/*.service deploy/*.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now sozo-studio.service sozo-update.timer sozo-backup.timer
systemctl restart sozo-studio.service
