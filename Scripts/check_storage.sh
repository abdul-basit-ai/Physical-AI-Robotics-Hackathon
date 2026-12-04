#!/usr/bin/env bash
set -uo pipefail

WARN="${STORAGE_WARN_PCT:-80}"
STOP="${STORAGE_STOP_PCT:-95}"
VOLUME=/home/ec2-user/SageMaker
STATUS=0

usage_pct() {
    df --output=pcent "$1" | tail -n 1 | tr -dc '0-9'
}

report_disk() {
    local label="$1" path="$2" pct
    pct=$(usage_pct "$path")
    local line
    line=$(df -h --output=size,used,avail "$path" | tail -n 1 | awk '{printf "size %s, used %s, free %s", $1, $2, $3}')
    if [ "$pct" -ge "$STOP" ]; then
        echo "STOP   $label ($path): ${pct}% used, $line"
        STATUS=2
    elif [ "$pct" -ge "$WARN" ]; then
        echo "WARN   $label ($path): ${pct}% used, $line"
        [ "$STATUS" -lt 1 ] && STATUS=1
    else
        echo "OK     $label ($path): ${pct}% used, $line"
    fi
}

echo "Disks (warn at ${WARN}%, stop at ${STOP}%)"
report_disk "Root disk" /
report_disk "SageMaker volume" "$VOLUME"

if [ "${1:-}" != "--quiet" ]; then
    echo
    echo "SageMaker volume by folder"
    du -sh "$VOLUME"/envs "$VOLUME"/datasets "$VOLUME"/runs "$VOLUME"/hf_cache "$VOLUME"/cache "$VOLUME"/logs 2>/dev/null | sort -h
    echo
    echo "Root disk caches that grow during work"
    du -sh /home/ec2-user/.cache/* /tmp 2>/dev/null | sort -h | tail -n 5
fi

if [ "$STATUS" -eq 2 ]; then
    echo
    echo "A disk is above ${STOP}%. Free space or resize the volume before starting new work."
elif [ "$STATUS" -eq 1 ]; then
    echo
    echo "A disk is above ${WARN}%. Plan a cleanup or a resize soon."
fi

exit "$STATUS"
