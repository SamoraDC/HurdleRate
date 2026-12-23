#!/bin/sh
# A persistent disk is usually mounted owned by root. Hand it to the service user, then drop
# privileges. `exec` keeps the service as PID 1, so it receives SIGTERM and can save state.
set -e
if [ "$(id -u)" = 0 ]; then
    mkdir -p "$DATA_DIR"
    chown orpflow:orpflow "$DATA_DIR"
    exec setpriv --reuid=orpflow --regid=orpflow --clear-groups orpflow-live "$@"
fi
exec orpflow-live "$@"
