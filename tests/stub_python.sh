#!/bin/sh
# Stands in for OneTrainer's Python in the tests: makes the same result files as the real worker
exec python3 "$(dirname "$0")/stub_worker.py" "$2"
