#!/usr/bin/env bash
set -euo pipefail

BLUE='\033[0;34m'; GREEN='\033[0;32m'; RED='\033[0;31m'; NC='\033[0m'

info()  { echo -e "${BLUE}[setup]${NC} $*"; }
ok()    { echo -e "${GREEN}[ok]${NC}    $*"; }
error() { echo -e "${RED}[error]${NC} $*"; exit 1; }

echo ""
info "Title 40 CFR \u2014 Clean Air Act Tabular Review"
info "================================================"
echo ""

# Python check
if ! command -v python3 &>/dev/null; then
  error "Python 3 is required. Install from https://python.org"
fi
PY=$(python3 --version)
ok "Found $PY"

# .env check
if [ ! -f .env ]; then
  cp .env.example .env
  echo ""
  info ".env created from .env.example"
  info "Please set your ISAACUS_API_KEY in .env, then re-run this script."
  exit 1
fi

# API key check
API_KEY=$(grep -E '^ISAACUS_API_KEY=' .env | cut -d= -f2 | tr -d '[:space:]')
if [[ -z "$API_KEY" || "$API_KEY" == "your_api_key_here" ]]; then
  error "Set a real ISAACUS_API_KEY in .env  (get one at https://docs.isaacus.com/quickstart)"
fi
ok "ISAACUS_API_KEY is set"

# Install Python deps
info "Installing Python dependencies..."
pip install -q -r requirements.txt
ok "Dependencies installed"

echo ""
ok "Starting server at http://localhost:8000"
echo ""
python3 run.py
