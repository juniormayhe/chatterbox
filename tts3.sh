#!/bin/bash
# tts3 — like `tts2`, but a sentence that holds a dictionary word is spoken
# by Kokoro as a whole (then converted into the reference voice). Sentences
# without dictionary words use Chatterbox, exactly like `tts`.
#
# tts2 notes: words found in the pronunciation dictionary
# (Hebrew / Greek / Latin names) are spoken from their IPA via Kokoro and
# converted into the reference voice, then spliced into the Chatterbox audio.
#
# Usage:
#   tts3 "some spoken text"        # literal text
#   tts3 /path/to/voiceover.txt    # a .txt or .md script file
#   tts3 script.txt --dry_run      # show which words match, render nothing
#
# Extra automation/tts2.py flags are forwarded, e.g.:
#   tts3 script.txt --kokoro_speed 0.75 --kokoro_voice am_michael
#
# Override the voice / dictionary without editing this file:
#   CHATTERBOX_VOICE=/path/to/voice.mp3 tts3 "hello"
#   TTS2_DICT=/path/to/pronunciations.tsv tts3 "hello"
cd "$(dirname "$0")" || exit 1

VOICE="${CHATTERBOX_VOICE:-/Users/junior/Library/CloudStorage/OneDrive-Personal/Negocios/High Magick Practices/voice-preview.mp3}"
DICT="${TTS2_DICT:-/Users/junior/Library/CloudStorage/OneDrive-Personal/Negocios/High Magick Practices/ebook/# IDEAS/pronunciations.tsv}"

if [ -z "$1" ]; then
    echo 'Usage: tts3 "some text"   OR   tts3 /path/to/script.txt'
    exit 1
fi

TMPDIR_TTS=""
cleanup() { [ -n "$TMPDIR_TTS" ] && rm -rf "$TMPDIR_TTS"; }
trap cleanup EXIT

if [ -f "$1" ]; then
    TEXT_FILE="$1"
else
    TMPDIR_TTS="$(mktemp -d -t tts3)"
    TEXT_FILE="$TMPDIR_TTS/tts3.txt"
    printf '%s\n' "$1" > "$TEXT_FILE"
fi

PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false .venv/bin/python automation/tts2.py \
    --reference_audio "$VOICE" \
    --text_file "$TEXT_FILE" \
    --dict "$DICT" \
    --device cpu \
    --whole_sentence \
    --kokoro_speed "${TTS3_SPEED:-0.85}" \
    "${@:2}" 2>&1 | grep -v -E 'Warning|warn\(|deprecat|torch.load|pkg_resources|it/s\]|S3 Token'
exit "${PIPESTATUS[0]}"
