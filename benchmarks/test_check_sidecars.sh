#!/usr/bin/env bash
# Tests for check_sidecars.sh (issue 1105): each case builds a small tree under
# a temporary directory, with this repository's sidecar_keys.txt, and checks
# the exit code and the message. A check that cannot fail is no check, so most
# cases are inputs it must reject.
#
# Usage:  benchmarks/test_check_sidecars.sh
# Exit:   0 every case passed, 1 otherwise
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$HERE/check_sidecars.sh"
KEYS="$HERE/sidecar_keys.txt"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
failures=0

# A complete sidecar: every required key, each with a value.
complete_sidecar() {
    awk '!/^[[:space:]]*(#|$)/ { print $1 "=x" }' "$KEYS"
}

# A fresh tree with one complete result, benchmarks/data/m/r.json.
fresh() {
    rm -rf "$TMP/t"
    mkdir -p "$TMP/t/benchmarks/data/m"
    cp "$KEYS" "$TMP/t/benchmarks/sidecar_keys.txt"
    echo '{}' > "$TMP/t/benchmarks/data/m/r.json"
    complete_sidecar > "$TMP/t/benchmarks/data/m/r.json.sysinfo"
}

# expect NAME CODE TEXT: the check exits CODE and prints TEXT.
expect() {
    local name=$1 want=$2 text=$3 out rc
    out=$("$CHECK" "$TMP/t" 2>&1); rc=$?
    if [ "$rc" -ne "$want" ] || ! grep -qF -- "$text" <<< "$out"; then
        echo "FAIL: $name: exit $rc (want $want), output:"
        sed 's/^/    /' <<< "$out"
        failures=$((failures + 1))
    else
        echo "ok: $name"
    fi
}

fresh
expect "a complete tree passes" 0 "every other one has every required key"

fresh
echo 'a,b' > "$TMP/t/benchmarks/data/m/s.csv"
expect "a CSV without a sidecar" 1 "benchmarks/data/m/s.csv"

fresh
echo '{}' > "$TMP/t/benchmarks/data/m/s.json"
expect "a JSON without a sidecar" 1 "Committed CSVs with no .sysinfo sidecar"

fresh
key=$(awk '!/^[[:space:]]*(#|$)/ && $2 != "empty-ok" { print $1; exit }' "$KEYS")
grep -v "^$key=" "$TMP/t/benchmarks/data/m/r.json.sysinfo" > "$TMP/s" && mv "$TMP/s" "$TMP/t/benchmarks/data/m/r.json.sysinfo"
expect "a sidecar missing a required key" 1 "r.json.sysinfo: $key"

fresh
sed -i "s/^$key=x$/$key=/" "$TMP/t/benchmarks/data/m/r.json.sysinfo"
expect "a required key left empty" 1 "r.json.sysinfo: $key"

fresh
echo "$key=y" >> "$TMP/t/benchmarks/data/m/r.json.sysinfo"
expect "a key with two values" 1 "conflict:$key"

fresh
echo "not a key value line" >> "$TMP/t/benchmarks/data/m/r.json.sysinfo"
expect "a line that is not key=value" 1 "not-key=value"

fresh
echo "benchmarks/data/m/r.json  # was exempt" > "$TMP/t/benchmarks/data/.sidecar-exempt"
expect "an exemption for a file that has a sidecar now" 1 "has a sidecar now"

fresh
echo "benchmarks/data/m/gone.csv" > "$TMP/t/benchmarks/data/.sidecar-exempt"
expect "an exemption for a file that is gone" 1 "no such CSV"

fresh
echo "benchmarks/data/m/r.json.sysinfo" > "$TMP/t/benchmarks/data/.sidecar-incomplete"
expect "a grandfathered sidecar that is complete now" 1 "complete now"

fresh
rm "$TMP/t/benchmarks/data/m/r.json" "$TMP/t/benchmarks/data/m/r.json.sysinfo"
expect "no results at all: the scan is broken" 2 "the scan is broken"

if [ "$failures" -ne 0 ]; then
    echo "$failures case(s) failed"
    exit 1
fi
echo "all cases passed"
