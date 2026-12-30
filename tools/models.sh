#!/bin/bash
set -eu
rev=bd9f5e798fa3c6dd3b483ae6627796afb41c608d
case ${1:-all} in
  baseline|all) ;;
  *) echo 'usage: bash tools/models.sh [baseline|all]' >&2; exit 1 ;;
esac
mkdir -p models
while read -r hash path; do
 if [[ ${1:-all} == baseline && $path != models/tiny_resnet.onnx ]];then continue;fi
 if ! echo "$hash  $path" | sha256sum --check --status; then
   curl -fL --retry 2 "https://raw.githubusercontent.com/TongjiSuperPower/sp_vision_25/$rev/assets/${path##*/}" -o "$path.part"
   echo "$hash  $path.part" | sha256sum -c -
   mv "$path.part" "$path"
 fi
 echo "$hash  $path" | sha256sum -c -
done < models.sha256
