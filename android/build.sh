#!/usr/bin/env bash
# Сборка APK без Gradle: aapt2 → javac → d8 → apksigner.
#
# Нужны JDK 17 и Android SDK (build-tools + platform android-34).
#   ANDROID_HOME=/path/to/sdk ./android/build.sh
# Результат: build/kroha.apk
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SDK="${ANDROID_HOME:-/workspace/tools-dl/sdk}"
BUILD="$ROOT/../build"
OUT="$BUILD/apk"
APP="$ROOT"

BUILD_TOOLS="$(dirname "$(find "$SDK" -maxdepth 2 -name aapt2 -type f | sort | tail -1)")"
PLATFORM="$(find "$SDK" -maxdepth 3 -name android.jar -type f | sort | tail -1)"
[ -n "$BUILD_TOOLS" ] && [ -n "$PLATFORM" ] || { echo "нет build-tools/android.jar — укажи ANDROID_HOME"; exit 1; }
AAPT2="$BUILD_TOOLS/aapt2"
D8="$BUILD_TOOLS/d8"
APKSIGNER="$BUILD_TOOLS/apksigner"
ZIPALIGN="$BUILD_TOOLS/zipalign"

for tool in "$AAPT2" "$D8" "$APKSIGNER" "$ZIPALIGN" "$PLATFORM"; do
  [ -x "$tool" ] || [ -f "$tool" ] || { echo "нет $tool — укажи ANDROID_HOME"; exit 1; }
done

KEYSTORE="$APP/kroha-debug.jks"
KEYPASS="kroha123"
ALIAS="kroha"

rm -rf "$OUT" && mkdir -p "$OUT/res" "$OUT/gen" "$OUT/classes" "$OUT/dex"

echo "1/6 ресурсы"
"$AAPT2" compile --dir "$APP/res" -o "$OUT/res/"

echo "2/6 манифест и R.java"
"$AAPT2" link -o "$OUT/base.apk" -I "$PLATFORM" --manifest "$APP/AndroidManifest.xml" \
  --java "$OUT/gen" --min-sdk-version 24 --target-sdk-version 34 \
  --version-code 1 --version-name 1.0 "$OUT/res"/*.flat

echo "3/6 javac"
find "$APP/src" "$OUT/gen" -name '*.java' > "$OUT/sources.txt"
javac -source 8 -target 8 -nowarn -encoding UTF-8 -bootclasspath "$PLATFORM" \
  -classpath "$PLATFORM" -d "$OUT/classes" @"$OUT/sources.txt" 2>&1 | grep -vi 'warning' || true

echo "4/6 dex"
"$D8" --lib "$PLATFORM" --min-api 24 --output "$OUT/dex" $(find "$OUT/classes" -name '*.class')

echo "5/6 упаковка"
cp "$OUT/base.apk" "$OUT/unsigned.apk"
python3 - "$OUT/unsigned.apk" "$OUT/dex/classes.dex" <<'PYADD'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "a", zipfile.ZIP_STORED) as apk:
    apk.write(sys.argv[2], "classes.dex")
PYADD
"$ZIPALIGN" -f 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"

echo "6/6 подпись"
if [ ! -f "$KEYSTORE" ]; then
  keytool -genkeypair -keystore "$KEYSTORE" -alias "$ALIAS" -storepass "$KEYPASS" \
    -keypass "$KEYPASS" -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Kroha, O=Kroha, C=RU" >/dev/null 2>&1
fi
"$APKSIGNER" sign --ks "$KEYSTORE" --ks-key-alias "$ALIAS" \
  --ks-pass "pass:$KEYPASS" --key-pass "pass:$KEYPASS" \
  --out "$BUILD/kroha.apk" "$OUT/aligned.apk"

"$APKSIGNER" verify --print-certs "$BUILD/kroha.apk" | head -3
ls -lh "$BUILD/kroha.apk"
