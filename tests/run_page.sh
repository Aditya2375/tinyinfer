#!/bin/sh
# Serve docs/ and run the browser test against it. Needs: npm ci, and Chrome (set CHROME if not /usr/bin/google-chrome).
set -e
cd "$(dirname "$0")/.."
python3 -m http.server 8123 --directory docs >/dev/null 2>&1 &
pid=$!
trap 'kill $pid' EXIT
sleep 1
node tests/page.mjs http://localhost:8123/
