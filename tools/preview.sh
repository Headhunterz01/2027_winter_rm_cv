#!/bin/bash
# 4 s from each full-length run, without audio.
set -eu
cd "$1"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for i in 0 2 3; do
 start=2
 if [[ $i = 0 ]]; then start=37; fi
 ffmpeg -v error -ss "$start" -i "baseline$i/result.mp4" -ss "$start" -i "yolo$i/result.mp4" -filter_complex "[0:v]scale=720:540:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=720:540:(ow-iw)/2:(oh-ih)/2,setsar=1[l];[1:v]scale=720:540:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=720:540:(ow-iw)/2:(oh-ih)/2,setsar=1[r];[l][r]hstack,fps=30" -t 4 -an -threads 2 -c:v libx264 -pix_fmt yuv420p -crf 18 -preset veryfast "$tmp/$i.mp4"
 echo "file '$i.mp4'" >> "$tmp/list"
done
ffmpeg -v error -f concat -safe 0 -i "$tmp/list" -c copy -movflags +faststart preview.mp4
