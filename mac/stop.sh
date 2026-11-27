#!/bin/sh
# Stops the voice server started by mac/start.sh (Breeze, the studio and speech-to-text), whether it was
# started in a terminal, in the background, or by the login service (mac/install-service.sh).
#
# With the login service installed, this unloads it first, since launchd would otherwise start the server
# again. It comes back at the next login; to start it again now, run mac/install-service.sh. To remove
# the service for good: mac/install-service.sh --uninstall.
set -eu

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
LABEL=local.epub-reader-tts-server
DOMAIN="gui/$(id -u)"

if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    echo "Unloaded the login service (it starts again at the next login, or now with mac/install-service.sh)."
fi

# start.sh's process: from its pid file, or (if that is missing) the parent of the services it runs.
is_start() { ps -o command= -p "$1" 2>/dev/null | grep -q 'start\.sh'; }
services() { pgrep -f "$ROOT/(asr/server|studio/app)\.py|$ROOT/mac/gust/\.venv/bin/python" 2>/dev/null || true; }

starters=""
if [ -f logs/start.pid ]; then
    pid=$(cat logs/start.pid)
    case "$pid" in ''|*[!0-9]*) ;; *) if is_start "$pid"; then starters=$pid; fi ;; esac
fi
if [ -z "$starters" ]; then
    for pid in $(services); do
        parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
        if [ -n "$parent" ] && is_start "$parent"; then starters="$starters $parent"; fi
    done
    starters=$(printf '%s\n' $starters | sort -u | tr '\n' ' ')
fi

if [ -z "$(printf %s "$starters" | tr -d ' ')" ] && [ -z "$(services)" ]; then
    rm -f logs/start.pid
    echo "The voice server isn't running."
    exit 0
fi

# start.sh stops its three services when it gets the signal. Anything left after that (or running
# without start.sh) is stopped directly.
for pid in $starters; do kill "$pid" 2>/dev/null || true; done
running() {
    for pid in $starters; do if kill -0 "$pid" 2>/dev/null; then return 0; fi; done
    [ -n "$(services)" ]
}
tries=0
while running; do
    tries=$((tries + 1))
    if [ "$tries" -eq 10 ]; then for pid in $(services); do kill "$pid" 2>/dev/null || true; done; fi
    if [ "$tries" -eq 30 ]; then for pid in $starters $(services); do kill -9 "$pid" 2>/dev/null || true; done; fi
    if [ "$tries" -ge 40 ]; then echo "Some processes are still running: $starters $(services)" >&2; exit 1; fi
    sleep 0.5
done
rm -f logs/start.pid
echo "Stopped the voice server."
