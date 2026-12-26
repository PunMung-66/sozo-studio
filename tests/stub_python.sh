#!/bin/sh
# แทน Python ของ OneTrainer ในเทส: ทำไฟล์ผลปลอมให้ครบเหมือน worker จริง
exec python3 "$(dirname "$0")/stub_worker.py" "$2"
