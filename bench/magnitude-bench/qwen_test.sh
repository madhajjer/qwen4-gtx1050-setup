#!/bin/bash
S=$(cd "$(dirname "$0")" && pwd); M=~/.magnitude/bin/magnitude
mkdir -p /tmp/magnitude-smoke
ID=hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
echo "lfm-hermes: $(systemctl --user is-active lfm-hermes.service)"
: > $S/q_ram.log
( while true; do a=$(free -m | awk 'NR==2{print $7}'); u=$(free -m | awk 'NR==2{print $3}'); v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); echo "$(date +%T) $u $a $v" >> $S/q_ram.log
  if [ "$a" -lt 1024 ]; then echo "ABORT avail=${a}MB at $(date +%T)" >> $S/q_ram.log; $M models stop; break; fi; sleep 1; done ) & G=$!
t0=$(date +%s); $M models load $ID
until $M status | grep 'Active model' | grep -qv Loading; do sleep 3; grep -q ABORT $S/q_ram.log && break; done
t1=$(date +%s); echo "load_s=$((t1-t0))"; $M status | grep 'Active model'
python3 -I $S/pp.py "$ID" 2
python3 -I $S/qwen_prompt.py "$ID" && python3 -I /tmp/magnitude-smoke/qwen_is_palindrome.py && echo PALINDROME_PASS || echo PALINDROME_FAIL
for i in 1 2 3; do python3 -I $S/tg.py "$ID" 128; done
kill $G
echo "peak_used_MB=$(awk '{print $2}' $S/q_ram.log|sort -n|tail -1) min_avail_MB=$(awk '{print $3}' $S/q_ram.log|sort -n|head -1) peak_vram_MB=$(awk '{print $4}' $S/q_ram.log|sort -n|tail -1)"; grep ABORT $S/q_ram.log
