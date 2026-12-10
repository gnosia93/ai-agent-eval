#!/bin/bash
# 사용법: images/src/render.sh [이름...]   (인자 없으면 images/src/*.html 전체)
# images/src/<이름>.html → images/<이름>.jpg (1408x768, 2배 해상도)
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
names=("$@"); [ ${#names[@]} -eq 0 ] && names=($(ls *.html | sed 's/\.html$//'))
for n in "${names[@]}"; do
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size=1408,768 --virtual-time-budget=3000 --screenshot="/tmp/$n.png" "file://$PWD/$n.html" >/dev/null 2>&1
  sips -s format jpeg -s formatOptions 92 "/tmp/$n.png" --out "../$n.jpg" >/dev/null
  echo "rendered images/$n.jpg"
done
