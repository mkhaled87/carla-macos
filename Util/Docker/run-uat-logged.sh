#!/usr/bin/env bash
set -uo pipefail

# Unreal commands may start a persistent Zen server that inherits their output descriptors.
# A regular file prevents that server from keeping Ninja's output pipe open.
log="$(mktemp "${TMPDIR:-/tmp}/carla-uat.XXXXXXXX")" || exit 1
"$@" > "$log" 2>&1 &
uat_pid=$!
tail --pid="$uat_pid" -n +1 -f "$log" &
tail_pid=$!
trap 'kill "$uat_pid" "$tail_pid" 2>/dev/null || true; rm -f "$log"; exit 1' INT TERM
if wait "$uat_pid"; then
  result=0
else
  result=$?
fi
wait "$tail_pid" || result=1
rm -f "$log"
exit "$result"
