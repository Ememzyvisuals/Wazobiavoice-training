#!/bin/bash
# run.sh -- WazobiaVoice pipeline wrapper (AMD droplet)
# Run inside `tmux new -s wazobia`, from /workspace/wazobia
set -e

export WAZOBIA_WORKDIR="${WAZOBIA_WORKDIR:-/workspace/wazobia}"

if [ -z "$HF_TOKEN" ]; then
    echo "ERROR: HF_TOKEN not set. Run: export HF_TOKEN=\"hf_your_token\""
    exit 1
fi

echo "=== Step 1/2: prepare_data.py ==="
if [ -f "$WAZOBIA_WORKDIR/audio_data/metadata.csv" ]; then
    echo "metadata.csv already exists -- skipping data pull (delete it to force a re-pull)"
else
    python3 prepare_data.py 2>&1 | tee prepare_data.log
fi

echo
echo "=== Step 2/2: train.py ==="
python3 train.py 2>&1 | tee train.log

echo
echo "=== Done. Check train.log above for final status. ==="
