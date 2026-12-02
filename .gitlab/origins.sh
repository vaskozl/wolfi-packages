#!/bin/sh
# Print ORIGIN[:ARCH,...] for every apk origin this repo builds. Main
# publishes it as /apks/origins.txt, which the home-infra apks-prune cron
# reads to decide what is no longer built. Subpackage names are listed too:
# --strip-origin-name builds give each subpackage its own origin.

set -eu

cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

QUERY='{{ range $i,$a := .Package.TargetArchitecture }}{{ if $i }},{{ end }}{{ $a }}{{ end }}|{{ .Package.Name }}{{ range .Subpackages }} {{ .Name }}{{ end }}'

# Buffer the queries: in a pipe a failing melange query would only truncate
# the list, and a truncated list makes apks-prune delete every missing origin.
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
for y in *.yaml; do
    melange query "$y" "$QUERY"
    echo
done > "$tmp"

# apks-prune matches arches literally, so melange aliases like amd64 or all
# would get the package withdrawn everywhere.
awk -F'|' '{
    n = split($1, arches, ",")
    for (i = 1; i <= n; i++) {
        if (arches[i] != "x86_64" && arches[i] != "aarch64") {
            print "origins.sh: " $2 ": unsupported target-architecture " arches[i] > "/dev/stderr"
            exit 1
        }
    }
    n = split($2, names, " ")
    for (i = 1; i <= n; i++) print names[i] ($1 == "" ? "" : ":" $1)
}' "$tmp"
