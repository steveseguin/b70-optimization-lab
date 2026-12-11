#!/bin/bash
# on-card.sh <card> <command ...>: run one Inkling-2 job on one card, holding that card's lock for its whole run.
# Cards 0-5; a second job for a busy card fails at once instead of sharing it.
# Refuses to start while the DeepSeek server claims the cards (six.active) or host memory is short.
set -u
card=${1:-}; shift
# a card number 0-5; an empty argument is rejected rather than defaulting to an accidental device
case "$card" in [0-9]) ;; *) echo "on-card: '$card' is not a card number"; exit 2 ;; esac
LOCKS=${INK_LOCKS:-/home/steve/inkling-work/locks}
mkdir -p "$LOCKS"
[ -e /home/steve/dsv41-work/six.active ] && { echo "on-card: the cards are claimed ($(cat /home/steve/dsv41-work/six.active)); not starting"; exit 3; }
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$avail" -ge "${INK_MIN_MIB:-2500}" ] || { echo "on-card: only $avail MiB host memory available; not starting"; exit 3; }
owned=""
child=""
cleanup_locks() {
  for o in $owned; do rm -f "$LOCKS/card$o.owner"; done
}
forward_sig() {
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$child" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$child" 2>/dev/null; then
      kill -KILL "$child" 2>/dev/null || true
    fi
    wait "$child" 2>/dev/null || true
  fi
  cleanup_locks
  exit 143
}
trap forward_sig TERM INT HUP
exec 9> "$LOCKS/card$card.lock"
flock -n 9 || { echo "on-card: card $card is busy"; exit 4; }
owned="$card"
echo "$$ $(date +%FT%T) $*" > "$LOCKS/card$card.owner"
# a split engine (INK_SPLIT_CARDS / INK_SPLIT_CARD: the cards of the parts before this card's) holds those cards too
for c in $([ -n "${INK_SPLIT:-}" ] && echo "${INK_SPLIT_CARDS:-${INK_SPLIT_CARD:-}}" | tr ',' ' '); do
  case " $owned " in *" $c "*) continue ;; esac
  case "$c" in [0-9]) ;; *) echo "on-card: split card '$c' is not a card number"; cleanup_locks; exit 2 ;; esac
  exec {fd}> "$LOCKS/card$c.lock"
  flock -n $fd || { echo "on-card: card $c is busy"; cleanup_locks; exit 4; }
  owned="$owned $c"
  echo "$$ $(date +%FT%T) (split part) $*" > "$LOCKS/card$c.owner"
done
# a TP=2 or TP=4 engine (INK_TP2=<c0>,<c1> or INK_TP4=<c0>,<c1>,<c2>,<c3>) holds all its cards' locks for its whole run
# (skip for ink_run_multi, which compiles out INK_TP2/INK_TP4 so inherited TP vars must not lock unrelated GPUs)
cmd_base=$(basename "${1:-}")
if [ "$cmd_base" != "ink_run_multi" ]; then
  for tp_val in "${INK_TP2:-}" "${INK_TP4:-}"; do
    for c in $([ -n "$tp_val" ] && [ "$tp_val" != "0" ] && echo "$tp_val" | tr ',' ' '); do
      case " $owned " in *" $c "*) continue ;; esac
      case "$c" in [0-9]) ;; *) echo "on-card: tp card '$c' is not a card number"; cleanup_locks; exit 2 ;; esac
      exec {fd}> "$LOCKS/card$c.lock"
      flock -n $fd || { echo "on-card: card $c is busy"; cleanup_locks; exit 4; }
      owned="$owned $c"
      echo "$$ $(date +%FT%T) (tp peer) $*" > "$LOCKS/card$c.owner"
    done
  done
fi
set +u # setvars.sh reads unset variables
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
set -u
export ZES_ENABLE_SYSMAN=1 INK_CARD=$card
got_sig=0
trap 'got_sig=1' TERM INT HUP
"$@" <&0 &
child=$!
trap forward_sig TERM INT HUP
[ "$got_sig" -ne 0 ] && forward_sig
wait "$child"
rc=$?
cleanup_locks
exit $rc
