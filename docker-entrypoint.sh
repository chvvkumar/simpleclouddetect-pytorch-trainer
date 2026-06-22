#!/usr/bin/env bash
set -e
python -c "from cloudtrainer.device import device_log_line; print(device_log_line())" || true
exec uvicorn cloudtrainer.app:create_app --factory --host 0.0.0.0 --port 8000
