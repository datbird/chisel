#!/usr/bin/env bash
# ios-testflight.sh <build-number>: archive Chisel Capture, export it App Store signed, upload to TestFlight.
#   IOS_NO_UPLOAD=1 ios-testflight.sh <n>   # signed export only
# Needs IOS_TEAM (Apple team ID) and the maintainer's build-host helper, like ios-build.sh.
set -euo pipefail
build="${1:-}"
[[ "$build" =~ ^[0-9]+$ ]] || { echo "usage: $0 <build-number>" >&2; exit 2; }
team="${IOS_TEAM:?set IOS_TEAM to the Apple team ID}"
app="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
source "${IOS_HOST_HELPER:-$HOME/.local/bin/ios-host.sh}"
remote="$IOS_HOME/Documents/aiplayground/chisel-ios-tf"
IOS_ARCHIVE_DIR="$IOS_HOME/Documents/aiplayground/ChiselCaptureArchives"
archive="$IOS_ARCHIVE_DIR/ChiselCapture-$build.xcarchive"
export_path="$IOS_ARCHIVE_DIR/export-$build"
trap 'ios_auth_done; ios_finish' EXIT

VMLOCK_LABEL="chisel-ios testflight" ios_prebuild
tar -czf - --exclude='*.xcodeproj' --exclude='__pycache__' -C "$app" . |
  ios_ssh "rm -rf '$remote/src' && mkdir -p '$remote/src' '$IOS_ARCHIVE_DIR' && tar -xzf - -C '$remote/src'"

ios_auth
ios_run "set -eo pipefail; export PATH=/opt/homebrew/bin:\$PATH; rm -rf '$archive' '$export_path'
cd '$remote/src' && xcodegen generate >/dev/null
xcodebuild archive -project ChiselCapture.xcodeproj -scheme ChiselCapture -configuration Release -destination 'generic/platform=iOS' -archivePath '$archive' -derivedDataPath '$remote/dd' -allowProvisioningUpdates $IOS_AUTH CODE_SIGN_STYLE=Automatic DEVELOPMENT_TEAM=$team CURRENT_PROJECT_VERSION=$build > /tmp/chisel-archive.log 2>&1 || { grep -E 'error:|ARCHIVE' /tmp/chisel-archive.log | tail -20; exit 1; }
cat > '$IOS_ARCHIVE_DIR/export-options.plist' <<'PLIST'
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>export</string>
  <key>signingStyle</key><string>automatic</string>
  <key>teamID</key><string>$team</string>
  <key>manageAppVersionAndBuildNumber</key><false/>
  <key>uploadSymbols</key><true/>
</dict></plist>
PLIST
xcodebuild -exportArchive -archivePath '$archive' -exportPath '$export_path' -exportOptionsPlist '$IOS_ARCHIVE_DIR/export-options.plist' -allowProvisioningUpdates $IOS_AUTH 2>&1 | tail -6"

[[ -n "${IOS_NO_UPLOAD:-}" ]] && { echo "Export only: $export_path/ChiselCapture.ipa"; exit 0; }
ios_auth  # another job in the shared VM may have cleared the key
ios_run "cd /tmp/ios-asc && API_PRIVATE_KEYS_DIR=/tmp/ios-asc xcrun altool --upload-app -f '$export_path/ChiselCapture.ipa' -t ios --apiKey $IOS_ASC_KEY_ID --apiIssuer $IOS_ASC_ISSUER 2>&1 | grep -E 'UPLOAD SUCCEEDED|Delivery UUID|ERROR|error' | grep -v ResumeFilePath"
echo "Uploaded build $build."
