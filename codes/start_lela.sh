#!/usr/bin/env bash
# Starts LeLa in the background (run_all.sh: LLM server + app on port 7800), waits until the
# app answers, then opens the Cloudflare tunnel so it is reachable at your public hostname.
# Both keep running after this script returns (and after you log out).
#   run_all.sh  -> log: run_all.log  pid: run_all.pid
#   cloudflared -> log: tunnel.log   pid: tunnel.pid
# ./stop_run.sh stops all of it: the app, the LLM server and the tunnel.
#
# Usage: ./start_lela.sh [tunnel-name]     (default: kannada, or LELA_TUNNEL)
#        LELA_NO_TUNNEL=1 ./start_lela.sh  start LeLa only
# The tunnel reads ~/.cloudflared/config.yml (ingress to http://localhost:7800).
# LELA_TUNNEL_PROTOCOL (default http2): QUIC is blocked on this network, so cloudflared must use http2.
# Everything run_all.sh reads (LELA_LLM_BACKEND, LELA_TTS, LELA_GPU, ...) passes through unchanged.
set -uo pipefail
cd "$(dirname "$0")"

TUNNEL="${1:-${LELA_TUNNEL:-kannada}}"
PROTOCOL="${LELA_TUNNEL_PROTOCOL:-http2}"
APP_URL="http://127.0.0.1:7800/"

alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

# ---------- 1. LeLa ----------
if curl -s -o /dev/null "$APP_URL"; then
    echo "--> LeLa already answers on port 7800, not starting it again."
elif alive run_all.pid; then
    echo "--> run_all.sh is already starting (pid $(cat run_all.pid)), waiting for it."
else
    echo "--> 1. Starting run_all.sh in the background, log: run_all.log"
    # setsid: its own session, so closing this terminal does not stop it.
    setsid nohup ./run_all.sh > run_all.log 2>&1 < /dev/null &
    echo $! > run_all.pid
fi

trap 'echo; echo "Stopped waiting. LeLa keeps starting in the background; ./stop_run.sh stops it."; exit 130' INT

echo "Waiting for LeLa on port 7800 (loading the LLM can take a few minutes)..."
for _ in $(seq 1 240); do                       # ~12 minutes max (run_all.sh allows 10 for the LLM)
    curl -s -o /dev/null "$APP_URL" && break
    if [ -f run_all.pid ] && ! alive run_all.pid; then
        echo "!! run_all.sh exited during startup. Last lines of run_all.log:"
        tail -n 30 run_all.log; rm -f run_all.pid; exit 1
    fi
    sleep 3
done
curl -s -o /dev/null "$APP_URL" || { echo "!! LeLa not answering after timeout, see run_all.log"; exit 1; }
echo "--> LeLa is up on $APP_URL"

# ---------- 2. Tunnel ----------
if [ -n "${LELA_NO_TUNNEL:-}" ]; then
    echo "LELA_NO_TUNNEL set: no tunnel. Stop with ./stop_run.sh"; exit 0
fi
if ! command -v cloudflared >/dev/null; then
    echo "!! cloudflared not found on PATH: LeLa runs locally only. Stop with ./stop_run.sh"; exit 1
fi
if alive tunnel.pid; then
    echo "--> Tunnel already running (pid $(cat tunnel.pid)), log: tunnel.log"
else
    echo "--> 2. Opening Cloudflare tunnel '$TUNNEL' (protocol $PROTOCOL), log: tunnel.log"
    setsid nohup cloudflared tunnel --protocol "$PROTOCOL" run "$TUNNEL" > tunnel.log 2>&1 < /dev/null &
    echo $! > tunnel.pid

    # cloudflared logs "Registered tunnel connection" once Cloudflare's edge accepts it.
    for _ in $(seq 1 30); do                    # up to 30 s
        grep -q "Registered tunnel connection" tunnel.log && break
        if ! alive tunnel.pid; then
            echo "!! cloudflared exited. Last lines of tunnel.log:"
            tail -n 20 tunnel.log; rm -f tunnel.pid
            echo "LeLa itself is still running locally; ./stop_run.sh stops it."; exit 1
        fi
        sleep 1
    done
    if grep -q "Registered tunnel connection" tunnel.log; then
        echo "--> Tunnel connected."
    else
        echo "!! Tunnel started but not connected yet after 30 s; watch: tail -f tunnel.log"
    fi
fi

HOSTS=$(grep -E '^[[:space:]]*-?[[:space:]]*hostname:' "$HOME/.cloudflared/config.yml" 2>/dev/null \
        | sed -E 's/.*hostname:[[:space:]]*//' | tr -d '"'"'" | sort -u)
echo
for h in $HOSTS; do echo "LeLa is live at https://$h"; done
echo "Logs: tail -f run_all.log tunnel.log    Stop everything: ./stop_run.sh"
