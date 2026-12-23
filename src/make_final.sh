#!/bin/bash
# make_final.sh name [W H]   full render + mux + checks. run in the background. default 1080p60. needs audio/mix_song.wav (finish.sh or audio.py makes it)
set -e; cd "$(dirname "$0")"; mkdir -p ../out ../tmp; W=${2:-1080}; H=${3:-1920}
END=$(python3 -c "import sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import show
print(show.END)")
python3 final.py ../out/$1.mp4 0 $END $W $H 60 2 ${CRF:-20} ../audio/mix_song.wav > ../out/$1.log 2>&1
ls -la ../out/$1.mp4; ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,bit_rate:format=duration -of csv=p=0 ../out/$1.mp4
ffmpeg -hide_banner -nostats -i ../out/$1.mp4 -vn -af ebur128=peak=true -f null - 2>&1 | grep -E "^ +(I|Peak):"; python3 glitch.py ../out/$1.mp4
