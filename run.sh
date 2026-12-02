#!/usr/bin/env bash
# LLM Studio launcher.
#
# Run this file and it will:
#   1. create its own Python environment on the first run
#   2. download the libraries the app needs (once, ~1 GB, needs internet)
#   3. add an "LLM Studio" icon to your apps menu
#   4. start the app and open it in your browser
#
# Everything happens inside this folder. Any arguments are passed to app.py,
# for example:  ./run.sh --selftest
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1

VENV="$HERE/.venv"
PY="$VENV/bin/python"
SHORTCUT="$HOME/.local/share/applications/llm-studio.desktop"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
info() { printf '   %s\n' "$*"; }
die() {
  printf '\n\033[1;31m%s\033[0m\n\n' "$*"
  if [ -t 0 ]; then read -r -p "Press Enter to close this window..." _; fi
  exit 1
}

bold "LLM Studio"
info "folder: $HERE"

# ---------------------------------------------------------------- Python env #
if [ ! -x "$PY" ]; then
  bold "First run: setting up (this only happens once)"
  command -v python3 >/dev/null 2>&1 || die "Python 3 was not found. On ChromeOS: Settings -> About ChromeOS -> Developers -> Linux development environment -> Set up."

  if ! python3 -m venv "$VENV" >/dev/null 2>&1; then
    info "Python's venv support is missing; installing the system package (may ask for your password)."
    sudo apt-get update -y || die "Could not reach the package manager. Check your internet connection."
    sudo apt-get install -y python3-venv python3-pip || die "Could not install python3-venv."
    python3 -m venv "$VENV" || die "Could not create the Python environment."
  fi
fi

# --------------------------------------------------------------- libraries #
if ! "$PY" -c "import torch, transformers, peft, safetensors, accelerate, gradio, numpy" >/dev/null 2>&1; then
  bold "Downloading the libraries the app needs (one time, about 1 GB)"
  info "You can leave this window open; progress is printed below."
  "$PY" -m pip install --upgrade pip >/dev/null 2>&1

  if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    info "installing CPU-only PyTorch..."
    "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
      || die "Could not download PyTorch. Check your internet connection and run this file again."
  fi

  "$PY" -m pip install -r "$HERE/requirements.txt" \
    || die "Could not install the remaining libraries. Run this file again to retry."
fi

# ---------------------------------------------------------- apps menu icon #
# Gives you an "LLM Studio" entry in the ChromeOS apps menu, so later starts
# need no terminal at all.
if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then
  mkdir -p "$(dirname "$SHORTCUT")" 2>/dev/null
  {
    echo "[Desktop Entry]"
    echo "Type=Application"
    echo "Name=LLM Studio"
    echo "Comment=Train and chat with small local language models"
    echo "Exec=bash \"$HERE/run.sh\""
    echo "Path=$HERE"
    echo "Icon=utilities-terminal"
    echo "Terminal=true"
    echo "Categories=Development;Education;"
  } > "$SHORTCUT" 2>/dev/null && chmod +x "$SHORTCUT" 2>/dev/null
  command -v update-desktop-database >/dev/null 2>&1 && \
    update-desktop-database "$(dirname "$SHORTCUT")" >/dev/null 2>&1
fi

# ------------------------------------------------------------------- start #
bold "Starting LLM Studio"
info "Your browser should open by itself. If it does not, open the address below."
info "Keep this window open while you use the app. Close it to stop the app."

"$PY" "$HERE/app.py" "$@"
status=$?

if [ "$status" -ne 0 ]; then
  printf '\n\033[1;31mThe app stopped with an error (exit code %s).\033[0m\n' "$status"
  printf 'The messages above usually say what went wrong.\n\n'
  if [ -t 0 ]; then read -r -p "Press Enter to close this window..." _; fi
fi

exit "$status"
