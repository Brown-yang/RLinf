#!/bin/bash
set -eu
source "$(dirname "$0")/environment.sh"
id=$1
shift
log="$F/logs/$id"
set -C
date -Is > "$log.start"
printf '%q ' "$@" > "$log.command"
git rev-parse HEAD > "$log.sha"
trap 'code=$?; echo "$code" > "$log.exit"; date -Is > "$log.end"' EXIT
"$@" > "$log.log" 2>&1
