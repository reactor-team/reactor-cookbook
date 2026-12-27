#!/bin/sh
# Record the phrases the voice run speaks, with the Mac's own voice: 16 kHz, mono, 16-bit.
#   bench/voice/phrases.sh <folder>
set -eu
mkdir -p "$1"
record() { say -o "$1/$2.wav" --data-format=LEI16@16000 "$3"; }
record "$1" dark_mode "Turn on dark mode."
record "$1" priya "Open the email from Priya Shah."
record "$1" sound "Open the sound page."
record "$1" pasta "Tick pasta on the shopping list."
record "$1" seven "Press seven on the calculator."
record "$1" milk "Tick milk on the shopping list."
record "$1" no_bread "No, wait, tick bread."
record "$1" two_instead "No, press two instead."
record "$1" yes "Yes."
record "$1" stop "Stop."
