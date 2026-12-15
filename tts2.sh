#!/bin/bash
# tts2 — like `tts`, but words found in the pronunciation dictionary
# (Hebrew / Greek / Latin names) are spoken from their IPA via Kokoro and
# converted into the reference voice, then spliced into the Chatterbox audio.
#
# Usage:
#   tts2 "some spoken text"        # literal text
#   tts2 /path/to/voiceover.txt    # a .txt or .md script file
#   tts2 script.txt --dry_run      # show which words match, render nothing
#
# Extra automation/tts2.py flags are forwarded, e.g.:
#   tts2 script.txt --kokoro_speed 0.75 --kokoro_voice am_michael
#
# Override the voice / dictionary without editing this file:
#   CHATTERBOX_VOICE=/path/to/voice.mp3 tts2 "hello"
#   TTS2_DICT=/path/to/pronunciations.tsv tts2 "hello"
cd "$(dirname "$0")" || exit 1

VOICE="${CHATTERBOX_VOICE:-/Users/junior/Library/CloudStorage/OneDrive-Personal/Negocios/High Magick Practices/voice-preview.mp3}"
DICT="${TTS2_DICT:-/Users/junior/Library/CloudStorage/OneDrive-Personal/Negocios/High Magick Practices/ebook/# IDEAS/pronunciations.tsv}"

if [ -z "$1" ]; then
    echo 'Usage: tts2 "some text"   OR   tts2 /path/to/script.txt'
    exit 1
fi

TMPDIR_TTS=""
cleanup() { [ -n "$TMPDIR_TTS" ] && rm -rf "$TMPDIR_TTS"; }
trap cleanup EXIT

if [ -f "$1" ]; then
    TEXT_FILE="$1"
else
    TMPDIR_TTS="$(mktemp -d -t tts2)"
    TEXT_FILE="$TMPDIR_TTS/tts2.txt"
    printf '%s\n' "$1" > "$TEXT_FILE"
fi

PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false .venv/bin/python automation/tts2.py \
    --reference_audio "$VOICE" \
    --text_file "$TEXT_FILE" \
    --dict "$DICT" \
    --device cpu \
    "${@:2}" 2>&1 | grep -v -E 'Warning|warn\(|deprecat|torch.load|pkg_resources|it/s\]|S3 Token'
exit "${PIPESTATUS[0]}"
