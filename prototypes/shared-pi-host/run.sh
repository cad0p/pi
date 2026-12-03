#!/bin/bash
# Spike measurement: host + N thin clients inside one tmux server inside `unshare -rn`.
set -u
W=/data/tmp/pidaemon; S=$W/sock; L=$W/host.log; N=${N:-3}; SETTLE=${SETTLE:-40}
NODE=/home/pier/.local/share/mise/installs/node/26.13.1/bin/node
: > $L
cwds=(/home/pier/.pi /home/pier/open-source/github/pi-subagents-tintinweb /home/pier/personal/github/Goldmine /home/pier/open-source/github/pi-memory-budget)
ENVS="PI_OFFLINE=1 PI_SKIP_VERSION_CHECK=1 PI_TELEMETRY=0"
T="tmux -S $W/tmux.sock"
$T kill-server 2>/dev/null
# the tmux server inherits the flock fd: always kill it on exit
trap '$T kill-server 2>/dev/null' EXIT TERM INT
$T new-session -d -s host -x 200 -y 50 -c $W "env $ENVS $NODE --expose-gc $W/host.mjs $S $L; sleep 900"
for i in $(seq 1 30); do [ -S $S ] && break; sleep 1; done
pane=$($T list-panes -t host -F '#{pane_pid}')
hpid=$(pgrep -P $pane | head -1); echo "host pid=$hpid" | tee -a $L
sleep 5; kill -USR2 $hpid; sleep 4
for i in $(seq 1 $N); do
  c=${cwds[$(( (i-1) % ${#cwds[@]} ))]}
  $T new-window -t host -n w$i -c "$c" "$NODE $W/client.mjs $S $c; sleep 900"
  sleep $SETTLE; kill -USR2 $hpid; sleep 4
  $T capture-pane -p -t host:w$i | grep -v '^$' | tail -4 > $W/pane-w$i.txt
done
grep -E 'kids|rss' $L
echo "children of host: $(pgrep -P $hpid | wc -l) rss=$(for k in $(pgrep -P $hpid); do ps -o rss= -p $k; done | awk '{s+=$1} END{print int(s/1024)}')"
echo DONE
kill -9 $hpid; $T kill-server
