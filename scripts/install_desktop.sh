#!/usr/bin/env bash
# Install the app as a uv tool and add a launcher to the application menu and the desktop.
# Usage: scripts/install_desktop.sh [--editable]
#   --editable  run straight from this checkout, so code changes apply without reinstalling
# Uses the supported Python you have installed. With none or several, it asks which one;
# set PYTHON=3.12, 3.13 or 3.14 to skip the question.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_ID="airux-inspire-dexterous-hand-teleop"
SUPPORTED=(3.12 3.13 3.14)

ask_python() {
    local prompt="$1" default="$2"; shift 2
    local choices=("$@") answer
    if [[ ! -t 0 ]]; then
        echo "No terminal to ask on. Run again with PYTHON set to one of: ${choices[*]}" >&2
        exit 1
    fi
    while true; do
        read -rp "$prompt [${choices[*]}] (Enter = $default): " answer
        answer="${answer:-$default}"
        for c in "${choices[@]}"; do
            if [[ "$answer" == "$c" ]]; then
                PYTHON="$answer"
                return
            fi
        done
        echo "Choose one of: ${choices[*]}"
    done
}

if [[ -n "${PYTHON:-}" ]]; then
    if [[ ! " ${SUPPORTED[*]} " == *" $PYTHON "* ]]; then
        echo "PYTHON=$PYTHON is not supported; use one of: ${SUPPORTED[*]}" >&2
        exit 1
    fi
else
    # uv tool install picks its default Python, not the one requires-python asks for
    mapfile -t FOUND < <(
        uv python list --only-installed 2>/dev/null \
            | sed -nE 's/^cpython-(3\.1[234])\.[0-9]+-.*/\1/p' | sort -uV
    )
    case "${#FOUND[@]}" in
        0) ask_python "No Python 3.12-3.14 found. Which one should uv download?" \
               "${SUPPORTED[-1]}" "${SUPPORTED[@]}" ;;
        1) PYTHON="${FOUND[0]}" ;;
        *) ask_python "Several Python versions found. Which one should the app use?" \
               "${FOUND[-1]}" "${FOUND[@]}" ;;
    esac
fi
echo "Using Python $PYTHON"

if [[ "${1:-}" == "--editable" ]]; then
    uv tool install --force --python "$PYTHON" --editable "$REPO[sim,camera]"
else
    uv tool install --force --python "$PYTHON" "$REPO[sim,camera]"
fi

BIN="$(uv tool dir --bin)/airux-inspire-teleop"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
APPS_DIR="$HOME/.local/share/applications"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
mkdir -p "$ICON_DIR" "$APPS_DIR" "$DESKTOP_DIR"
cp "$REPO/inspire_teleop/assets/icon.svg" "$ICON_DIR/$APP_ID.svg"

cat > "$APPS_DIR/$APP_ID.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Airux Inspire Hand
Comment=Teleoperate, record demos and run policies on the Inspire RH56
Exec="$BIN" app
Icon=$ICON_DIR/$APP_ID.svg
Terminal=false
Categories=Science;Engineering;
StartupWMClass=airux-inspire-dexterous-hand-teleop
EOF
chmod +x "$APPS_DIR/$APP_ID.desktop"

cp "$APPS_DIR/$APP_ID.desktop" "$DESKTOP_DIR/$APP_ID.desktop"
chmod +x "$DESKTOP_DIR/$APP_ID.desktop"
gio set "$DESKTOP_DIR/$APP_ID.desktop" metadata::trusted true 2>/dev/null || true
update-desktop-database "$APPS_DIR" 2>/dev/null || true

echo "Installed: $BIN"
echo "Launcher:  $APPS_DIR/$APP_ID.desktop"
echo "Desktop:   $DESKTOP_DIR/$APP_ID.desktop"
