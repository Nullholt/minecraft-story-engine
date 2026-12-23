#!/bin/bash
# finish.sh song video.mp4 out.mp4 : new bed, picture untouched
set -e; cd "$(dirname "$0")"; mkdir -p ../out ../audio/stems
python3 audio.py "$1" ../audio/mix_song.wav > ../out/song.log 2>&1 || { tail -4 ../out/song.log; exit 1; }
grep -E "LUFS" ../out/song.log
ffmpeg -y -loglevel error -i "$2" -i ../audio/mix_song.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -ar 48000 -movflags +faststart "$3"
python3 - <<'P'
import numpy as np,json
z=np.load('../audio/stems/bus.npz'); W=json.load(open('../audio/words_t.json')); SR=48000; db=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9); q=lambda k:np.median([db(z[k][int(a['s']*SR):int(a['e']*SR)]) for a in W]); print('while he talks: voice %.0f dB, music %.0f dB'%(q('vo'),q('mus')),'| tail music %.0f dB'%db(z['mus'][-2*SR:-SR]))
P
test -s "$3" && ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames:format=duration,size -of csv=p=0 "$3"
