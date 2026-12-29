#!/usr/bin/env bash
# ios-build.sh test|device   - builds on the Mac build host. Holds its lock for the run only.
#   test:   simulator build, unit tests, UI tests (light), UI tests again (dark),
#           then pulls screenshots and the captures made by the demo into $OUT and checks them.
#   device: unsigned build for a real iPhone, to prove the RoomPlan and Object Capture code compiles.
# ONLY=<xcodebuild test id> narrows the light run and skips the dark one.
set -euo pipefail
mode="${1:-}"
[[ "$mode" == test || "$mode" == device ]] || { echo "usage: $0 test|device" >&2; exit 2; }
app="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
OUT="${OUT:-$HOME/gitrepos/chisel-ios-shots}"
source "${IOS_HOST_HELPER:-$HOME/.local/bin/ios-host.sh}"
remote="$IOS_HOME/Documents/aiplayground/chisel-ios-build"
bundle=com.datbird.chiselcapture

VMLOCK_LABEL="chisel-ios $mode" ios_prebuild
trap ios_finish EXIT

tar -czf - --exclude='*.xcodeproj' --exclude='__pycache__' -C "$app" . |
  ios_ssh "rm -rf '$remote/src' && mkdir -p '$remote/src' && tar -xzf - -C '$remote/src'"

common="set -eo pipefail; export PATH=/opt/homebrew/bin:\$PATH; cd '$remote/src' && xcodegen generate >/dev/null"

if [[ "$mode" == device ]]; then
  ios_run "$common
xcodebuild build -project ChiselCapture.xcodeproj -scheme ChiselCapture -configuration Release -destination 'generic/platform=iOS' -derivedDataPath '$remote/dd-device' CODE_SIGNING_ALLOWED=NO > /tmp/chisel-device.log 2>&1 && rc=0 || rc=\$?
grep -E 'error:|warning:.*\.swift|\.swift.*warning:|BUILD ' /tmp/chisel-device.log | sed 's|$remote/src/||' | sort -u | head -40
exit \$rc"
  exit
fi

limits="-collect-test-diagnostics never -parallel-testing-enabled NO -test-timeouts-enabled YES"
status=0
ios_run "$common
sim=\$(xcrun simctl list devices available | grep -m1 'iPhone 18 Pro (' | grep -oE '[0-9A-F]{8}-[0-9A-F-]{27}')
xcrun simctl boot \$sim 2>/dev/null || true
xcrun simctl bootstatus \$sim -b >/dev/null
xcrun simctl uninstall \$sim $bundle 2>/dev/null || true
rm -rf /tmp/chisel-*.xcresult '$remote/out'; mkdir -p '$remote/out'
args=\"-project ChiselCapture.xcodeproj -scheme ChiselCapture -destination id=\$sim -derivedDataPath $remote/dd-sim CODE_SIGNING_ALLOWED=NO $limits\"
test_run() { # name appearance extra...
  name=\$1; xcrun simctl ui \$sim appearance \$2; shift 2
  xcodebuild test \$args -resultBundlePath /tmp/chisel-\$name.xcresult \"\$@\" > /tmp/chisel-\$name.log 2>&1 && rc=0 || rc=\$?
  grep -E \"error:|Test Case .*(passed|failed)|Executed [0-9]+ tests|TEST (SUCCEEDED|FAILED)|BUILD FAILED\" /tmp/chisel-\$name.log | sed 's|$remote/src/||' | tail -70
  xcrun xcresulttool export attachments --path /tmp/chisel-\$name.xcresult --output-path '$remote/out/'\$name >/dev/null 2>&1 || true
  return \$rc
}
pull_fixtures() {
  data=\$(xcrun simctl get_app_container \$sim $bundle data 2>/dev/null) || return 0
  cp -R \"\$data/tmp/fixtures\" '$remote/out/fixtures' 2>/dev/null || true
}
status=0
if [ -n '${ONLY:-}' ]; then
  test_run light light -default-test-execution-time-allowance 240 -maximum-test-execution-time-allowance 300 -only-testing:'${ONLY:-}' || status=1
else
  test_run unit light -default-test-execution-time-allowance 60 -maximum-test-execution-time-allowance 120 -only-testing:ChiselCaptureTests || status=1
  # The unit tests leave zip files for the Linux check.
  pull_fixtures
  test_run light light -default-test-execution-time-allowance 240 -maximum-test-execution-time-allowance 300 -only-testing:ChiselCaptureUITests || status=1
  # And all of it again in dark. The walk-through runs last, so the captures pulled below are its captures.
  test_run dark-other dark -default-test-execution-time-allowance 240 -maximum-test-execution-time-allowance 300 -only-testing:ChiselCaptureUITests -skip-testing:ChiselCaptureUITests/ChiselCaptureUITests/testEveryScreen || status=1
  test_run dark dark -default-test-execution-time-allowance 240 -maximum-test-execution-time-allowance 300 -only-testing:ChiselCaptureUITests/ChiselCaptureUITests/testEveryScreen || status=1
fi
data=\$(xcrun simctl get_app_container \$sim $bundle data 2>/dev/null) || data=/nonexistent
cp -R \"\$data/Documents/Captures\" '$remote/out/captures' 2>/dev/null || true
cp -R \"\$data/tmp/Export\" '$remote/out/export' 2>/dev/null || true
xcrun simctl ui \$sim appearance light
xcrun simctl shutdown \$sim
exit \$status" || status=$?

# Pull results even when a test failed: the screenshots show why.
rm -rf "$OUT/run" && mkdir -p "$OUT/run"
ios_ssh "cd '$remote/out' 2>/dev/null && tar -cf - ." | tar -xf - -C "$OUT/run"
python3 -I "$app/scripts/collect_shots.py" "$OUT"
if [[ -z "${ONLY:-}" && $status == 0 ]]; then
  python3 -I "$app/scripts/validate_chiselcap.py" --demo "$OUT"/run/export/*.chiselcap "$OUT"/run/captures/*/ --zips "$OUT"/run/fixtures/*.zip
fi
exit $status
