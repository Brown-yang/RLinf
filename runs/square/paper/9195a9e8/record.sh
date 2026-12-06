#!/bin/bash
set -eu
source "$(dirname "$0")/environment.sh"
id=$1
shift
case "$id" in
  raw-*|image-*|response-*|scratch-geometry-*|scratch-response-*)
    exec 9>"$F/logs/heavy-gpu.lock"
    flock 9
    original="$F/logs/$id"
    if [[ -f "$original.exit" && $(cat "$original.exit") == 0 ]]; then exit 0; fi
    if [[ -f "$original.start" && -f "$original.exit" ]]; then
      attempt=1
      while [[ -e "$original-retry$attempt.start" ]]; do
        if [[ -f "$original-retry$attempt.exit" && $(cat "$original-retry$attempt.exit") == 0 ]]; then exit 0; fi
        ((attempt+=1))
      done
      id="$id-retry$attempt"
    fi
    ;;
esac
log="$F/logs/$id"
set -C
date -Is > "$log.start"
printf '%q ' "$@" > "$log.command"
git rev-parse HEAD > "$log.sha"
trap 'code=$?; echo "$code" > "$log.exit"; date -Is > "$log.end"' EXIT
"$@" > "$log.log" 2>&1
