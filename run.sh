#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
#  PerfoSim Pro v2 — Startup Script
#  Niger Delta Perforation & HF Optimization Framework
#  Usage: bash run.sh
# ══════════════════════════════════════════════════════════════════════════════
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "══════════════════════════════════════════════════════════════════"
echo "  PerfoSim Pro v2 — Niger Delta Perf & HF Optimization Framework"
echo "  Real-Data Upload · Coupled Simulation · PINNs · NSGA-II · 2D-9D"
echo "══════════════════════════════════════════════════════════════════"
echo ""
echo "Installing / verifying dependencies..."

pip install -r requirements.txt --quiet 2>/dev/null || \
pip install -r requirements.txt --quiet --break-system-packages 2>/dev/null || true

echo ""
echo "Starting Streamlit on http://localhost:8501 ..."
echo ""

streamlit run app.py \
  --server.port=8501 \
  --server.address=localhost \
  --server.headless=true \
  --server.maxUploadSize=500 \
  --theme.base=dark \
  --theme.primaryColor="#2E75B6" \
  --theme.backgroundColor="#0E1117" \
  --theme.secondaryBackgroundColor="#1E2130" \
  --theme.textColor="#FAFAFA"
