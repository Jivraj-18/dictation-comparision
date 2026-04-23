#!/usr/bin/env bash
# run_all.sh — Run every CLI tool evaluation, compute metrics, generate report.
#
# Usage:
#   bash scripts/run_all.sh
#
# Logs saved under logs/

set -euo pipefail
cd "$(dirname "$0")/.."

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

run_step() {
    local label="$1"
    local script="$2"
    local logfile="$LOG_DIR/${label}_${TIMESTAMP}.log"

    echo ""
    echo "================================================================"
    echo "  STEP: $label"
    echo "  Script: $script"
    echo "  Log: $logfile"
    echo "  Started: $(date)"
    echo "================================================================"

    START_NS=$(date +%s%N)
    uv run "$script" 2>&1 | tee "$logfile"
    EXIT_CODE=${PIPESTATUS[0]}
    END_NS=$(date +%s%N)
    ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))

    if [ $EXIT_CODE -eq 0 ]; then
        echo "  [OK] $label completed in ${ELAPSED_MS}ms"
    else
        echo "  [FAIL] $label exited with code $EXIT_CODE — see $logfile"
    fi
}

echo "================================================================"
echo "  Dictation Evaluation — $(date)"
echo "  Working directory: $(pwd)"
echo "  Python: $(uv run python --version)"
echo "  uv: $(uv --version)"
if command -v nvidia-smi &>/dev/null; then
    echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
fi
echo "================================================================"

run_step "01-faster-whisper" "scripts/run_faster_whisper.py"
run_step "02-vosk"           "scripts/run_vosk.py"
run_step "03-whisper-writer" "scripts/run_whisper_writer.py"
run_step "04-nerd-dictation" "scripts/run_nerd_dictation.py"
run_step "06-parakeet-v3"    "scripts/run_parakeet.py"

echo ""
echo "================================================================"
echo "  Computing pairwise + intrinsic metrics"
echo "================================================================"
uv run scripts/compute_metrics.py 2>&1 | tee "$LOG_DIR/metrics_${TIMESTAMP}.log"

echo ""
echo "================================================================"
echo "  Generating comparison report"
echo "================================================================"
uv run scripts/generate_report.py 2>&1 | tee "$LOG_DIR/report_${TIMESTAMP}.log"

echo ""
echo "All done. Results in results/   Metrics in metrics/   Report: comparison.md"
