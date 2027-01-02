#!/usr/bin/env bash
#
# Packs the source of the espeak-ng build in our release archives, to go beside them on
# the release page. espeak-ng is under the GPL, which wants anyone who gets the library
# to be able to get its source. See NOTICE.
#
#   engine/scripts/collect-sources.sh <out.tar.gz>
#
# For the espeakng-loader 0.2.4 that package.py downloads. A newer one means going
# through its build script again for what it was built from.

set -euo pipefail

out="$1"
name="espeak-ng-source"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/$name"

# By commit, as GitHub doesn't promise the same bytes for an archive each time.
fetch() {
  echo "  $1"
  curl -fsSL --retry 5 --retry-all-errors --connect-timeout 20 --max-time 180 \
    -o "$work/$name/$1" "https://github.com/$2.tar.gz"
}
fetch espeak-ng-1.52.0.tar.gz espeak-ng/espeak-ng/archive/4870adfa25b1a32b4361592f1be8a40337c58d6c
# Compiled into espeak-ng, at the commit its cmake/deps.cmake names.
fetch sonic.tar.gz waywardgeek/sonic/archive/fbf75c3d6d846bad3bb3d456cbc5d07d9fd8c104
# The scripts that built it.
fetch espeakng-loader-0.2.4.tar.gz thewh1teagle/espeakng-loader/archive/146599e29be3

tar czf "$out" -C "$work" "$name"
echo "Wrote $out"
