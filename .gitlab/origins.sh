#!/bin/sh
# Print ORIGIN[:ARCH,...] for every apk origin this repo builds. Main
# publishes it as /apks/origins.txt, which the home-infra apks-prune cron
# reads to decide what is no longer built. Subpackage names are listed too:
# --strip-origin-name builds give each subpackage its own origin.

set -eu

cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

QUERY='{{ range $i,$a := .Package.TargetArchitecture }}{{ if $i }},{{ end }}{{ $a }}{{ end }}|{{ .Package.Name }}{{ range .Subpackages }} {{ .Name }}{{ end }}'

for y in *.yaml; do
    melange query "$y" "$QUERY"
    echo
done | awk -F'|' '{
    n = split($2, names, " ")
    for (i = 1; i <= n; i++) print names[i] ($1 == "" ? "" : ":" $1)
}'
