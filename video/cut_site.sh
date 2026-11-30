#!/bin/bash
# cut_site.sh <video.mp4>: main video, poster and cropped section clips for the site
set -e; SRC=$1; OUT=../site2/assets; H=$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$SRC"); W=$((H*16/9))
Y=$((H*146/1080)); Y=$((Y/2*2)); CH=$(( (H-Y)/2*2 )); PADT=$((H*28/1080/2*2))
cp "$SRC" $OUT/coin.mp4
ffmpeg -y -loglevel error -ss 1.5 -i "$SRC" -frames:v 1 -q:v 3 $OUT/poster.jpg
rm -f $OUT/finding1.mp4 $OUT/results.mp4 $OUT/finding1a.mp4 $OUT/finding1b.mp4 $OUT/finding2.mp4 $OUT/finding3.mp4 $OUT/method1.mp4 $OUT/method2.mp4 $OUT/train.mp4; ls -la $OUT
