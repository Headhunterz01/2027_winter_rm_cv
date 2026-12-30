#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=${1:-preview}
node=$(lsusb -d 2bdf:0001 | awk 'NR==1 {print "/dev/bus/usb/" $2 "/" substr($4,1,3)}')
if [[ -z "$node" ]];then echo "请检查相机 USB 连接";exit 1;fi
if [[ ! -w "$node" ]];then sudo setfacl -m "u:$(id -un):rw" "$node";fi
dest="sessions/$(date +%Y%m%d_%H%M%S_%N)"
echo "$PWD/$dest"
exec ./camera "$mode" "$dest" "${2:-15000}" "${3:-16}"
