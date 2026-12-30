#!/bin/bash
# Run from the project root. Preserve completed chunks across interruptions.
set -euo pipefail
root=$1
input=data/raw/1.mp4
mkdir -p "$root/exact"
manifest="$root/inputs.sha256"
if [[ -f "$manifest" ]]; then
 sha256sum -c "$manifest"
else
 sha256sum "$input" build/yolo yolo.yaml models/yolo11.{xml,bin} calibration/configs/summer.yaml > "$manifest"
fi
if [[ ! -d "$root/segments" ]]; then
 tmp=$(mktemp -d "$root/split.XXXXXX")
 ffmpeg -v error -i "$input" -an -vf 'settb=1/100,setpts=N' -r 100 -threads 4 -c:v libx264 -qp 0 -preset ultrafast -g 500 -sc_threshold 0 -f segment -segment_frames "$(seq -s, 500 500 6000)" -reset_timestamps 1 "$tmp/%03d.mp4"
 mv "$tmp" "$root/segments"
fi
python3 tools/check_segments.py "$input" "$root/segments"
for f in "$root"/segments/*.mp4; do
 n=$(basename "$f" .mp4)
 dest="$root/exact/$n"
 if [[ -s "$dest.csv" && -f "$dest/result.mp4" ]];then continue;fi
 if [[ -d "$dest" ]];then mv "$dest" "$(mktemp -d "$root/incomplete.XXXXXX")/";fi
 build/yolo yolo.yaml "$f" "$dest" calibration/configs/summer.yaml summer >"$dest.csv.tmp" 2>"$dest.log"
 mv "$dest.csv.tmp" "$dest.csv"
done
python3 tools/join_range.py "$input" "$root/exact" "$root/yolo"
python3 tools/verify.py "$input" "$root/yolo" "$root/yolo.csv"
