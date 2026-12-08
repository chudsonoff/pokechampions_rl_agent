#!/usr/bin/env bash
# Start the local Pokémon Showdown server that poke-env battles run against.
# Always http://localhost:8000 (poke-env's default); the port is not configurable.
#
#   scripts/start_showdown.sh            # runs in the foreground (Ctrl+C stops)
#   SHOWDOWN_DIR=/path/to/pokemon-showdown scripts/start_showdown.sh
#
# Showdown is cloned outside this repo; by default it is expected next to it
# (../pokemon-showdown). On Windows, run this from Git Bash.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHOWDOWN_DIR="${SHOWDOWN_DIR:-$REPO_ROOT/../pokemon-showdown}"
PORT=8000

if ! command -v node >/dev/null; then
    echo "error: node not found on PATH (Showdown requires Node.js)" >&2
    exit 1
fi
if [[ ! -f "$SHOWDOWN_DIR/pokemon-showdown" ]]; then
    echo "error: no Showdown clone at $SHOWDOWN_DIR" >&2
    echo "  git clone https://github.com/smogon/pokemon-showdown.git \"$SHOWDOWN_DIR\"" >&2
    echo "  or set SHOWDOWN_DIR to an existing clone" >&2
    exit 1
fi

# Something already answering on the port is almost always a server left running.
if curl -s -o /dev/null -m 2 "http://localhost:$PORT/"; then
    echo "Something is already listening on http://localhost:$PORT; not starting another server."
    exit 0
fi

cd "$SHOWDOWN_DIR"
[[ -d node_modules ]] || npm install
[[ -f config/config.js ]] || cp config/config-example.js config/config.js

echo "Showdown $(git rev-parse --short HEAD 2>/dev/null || echo '?') on http://localhost:$PORT"
# --no-security: no login server or rate limits, which local bot-vs-bot battles need.
exec node pokemon-showdown start "$PORT" --no-security
