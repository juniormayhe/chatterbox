"""
Batch Kokoro renderer for tts2. Runs in the Kokoro venv (.venv-kokoro).

Input JSON: [{"id": "c03_s2", "markup": "[Adonai](/ɑdOnˈI/), and ..."}, ...]
Writes <out_dir>/<id>.wav (24 kHz) and <out_dir>/phonemes.json.

Kokoro adds a short vowel ("o") before the first word it speaks and may let out
a breathy "s" after the last one, so a piece is never spoken on its own:

- A piece that ends a sentence (. ! ? …) is spoken twice ("piece. piece.") and
  the second copy is kept. Only the last words of an utterance get the real
  end-of-sentence cadence (falling pitch, slower final syllable); a copy in
  the middle is rushed and stays level, which sounds cut off. A trailing
  breath after a word that ends in a vowel or sonorant is removed.
- Any other piece (ends in , ; : — or nothing) is spoken three times
  ("piece, piece, piece") and the middle copy is kept, which has the rising
  or level tone of a phrase that goes on.

- A very short piece (a lone letter name such as "Heh,") is spoken more times:
  five for the middle copy, three for the sentence-final one. With only one
  copy on each side, such a short word is squeezed by the start and the end of
  the utterance and comes out clipped; --short_copies / --short_phonemes tune this.
  The copies are separated by a real pause (--short_sep), and the whole utterance
  is also written as <id>.ctx.wav with the cut points in cuts.json: voice conversion
  invents consonants on a quarter-second clip, so tts2 converts the whole utterance
  and cuts the copy out afterwards.

Kokoro's word timestamps say roughly where each copy starts; the exact cut is
made at the quietest moment near that point, so no copy loses its ending.
--no_double turns the repetition off.

    .venv-kokoro/bin/python automation/kokoro_render.py jobs.json out_dir \
        --voice am_adam --speed 0.7
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from kokoro import KPipeline  # noqa: E402

SR = 24000
HOP, WIN = 240, 480  # 10 ms analysis frames, 20 ms long
GAP_BEFORE_S = 0.12  # search this far before a copy's timestamp for the pause in front of it
GAP_AFTER_S = 0.03   # ... and this far after it (timestamps can be a little early)
QUIET_MARGIN_DB = 3.0  # frames this close to the quietest one count as the pause
SPEECH_FLOOR_DB = -55.0  # below this (re the loudest frame) a sentence-final word has died away
VOICED_DB, VOICED_HZ = -30.0, 2500.0  # loud, low-centroid frame = vowel / sonorant
BREATH_DB, BREATH_HZ = -45.0, 3500.0  # hiss after the last vowel = Kokoro's breath
FADE_OUT_S = 0.04  # fade at the end of a sentence-final copy
SENTENCE_END = ".!?…"
PAUSE_PUNCT = ".!?…,;:—–"
# Kokoro phonemes that end in noise of their own: no breath removal after them
OBSTRUENTS = set("szʃʒfvθðxhçʦʧʤtdkgɡpb")
SHORT_PHONEMES = 4  # a piece with at most this many phonemes counts as very short
SHORT_COPIES = 5    # ... and is spoken this many times (middle copy kept)
SHORT_SEP = " ... "  # ... with this between the copies: a real pause to cut in
LAST_CUT = {}       # whole utterance and cut points of the latest repeated render
NOT_PHONEME_RE = re.compile(r"[\sˈˌː.,;:!?…—–\"'“”‘’()\[\]«»]")
END_PUNCT_RE = re.compile(r"([.!?…,;:—–])[\"'”’»)\]]*\s*$")


def end_punct(markup):
    """Punctuation that ends the piece, ignoring closing quotes/brackets ('' if none)."""
    m = END_PUNCT_RE.search(markup)
    return m.group(1) if m else ""


def render(pipeline, markup, voice, speed):
    pieces, ph = [], []
    for result in pipeline(markup, voice=voice, speed=speed):
        if result.audio is not None:
            pieces.append(result.audio.cpu().numpy())
        ph.append(result.phonemes)
    return (np.concatenate(pieces) if pieces else None), " ".join(ph)


def frames(audio):
    """Per 10 ms frame: level in dB re the loudest frame, and spectral centroid in Hz."""
    if len(audio) < WIN:
        return np.zeros(0), np.zeros(0)
    x = np.lib.stride_tricks.sliding_window_view(audio, WIN)[::HOP]
    db = 10 * np.log10(np.mean(x ** 2, axis=1) + 1e-12)
    sp = np.abs(np.fft.rfft(x * np.hanning(WIN), axis=1))
    cen = (sp * np.fft.rfftfreq(WIN, 1 / SR)).sum(axis=1) / (sp.sum(axis=1) + 1e-9)
    return db - db.max(), cen


def quiet_point(db, t0, t1):
    """Sample index of the quietest moment between t0 and t1 seconds. Of the frames
    about as quiet as the quietest, the latest wins, so the silence of a stop
    consonant inside a word is not taken for the pause after it."""
    k0, k1 = max(0, int(t0 * SR / HOP)), min(len(db), int(t1 * SR / HOP) + 1)
    if k1 <= k0:
        return None
    seg = db[k0:k1]
    k = k0 + int(np.nonzero(seg <= seg.min() + QUIET_MARGIN_DB)[0][-1])
    return k * HOP + WIN // 2


def speech_end(db, cen, start, breath_ok):
    """Sample index where the last word has died away. With breath_ok (the word
    ends in a vowel or sonorant), a hiss after its last voiced frame is Kokoro's
    breath and is cut off."""
    k0 = start // HOP
    loud = np.nonzero(db[k0:] > SPEECH_FLOOR_DB)[0]
    if not len(loud):
        return None
    k_end = k0 + int(loud[-1])
    if breath_ok:
        voiced = np.nonzero((db[k0:k_end + 1] > VOICED_DB) & (cen[k0:k_end + 1] < VOICED_HZ))[0]
        if len(voiced):
            kv = k0 + int(voiced[-1])
            hiss = np.nonzero((db[kv:k_end + 1] > BREATH_DB) & (cen[kv:k_end + 1] > BREATH_HZ))[0]
            if len(hiss):
                return (kv + int(hiss[0])) * HOP
    return min(k_end * HOP + WIN, len(db) * HOP + WIN)


def _copy_tokens(pipeline, markup, voice, speed, copies, sep=None):
    """Speak the markup `copies` times in one utterance. Returns (audio, tokens,
    n tokens per copy, index of each copy's first token) or None."""
    _, first = pipeline.g2p(markup)
    n = len(first)
    if sep is None:
        sep = " " if end_punct(markup) else ", "
    results = list(pipeline(sep.join([markup] * copies), voice=voice, speed=speed))
    if len(results) != 1 or results[0].audio is None or not results[0].tokens:
        return None  # split into several segments: timestamps are not comparable
    toks = results[0].tokens
    extra = len(toks) - copies * n  # tokens added by the separators (", " adds a comma each)
    if n == 0 or extra < 0 or extra % (copies - 1):
        return None
    per_sep = extra // (copies - 1)
    starts = [c * (n + per_sep) for c in range(copies)]
    if any(toks[i].start_ts is None for i in starts):
        return None
    return results[0].audio.cpu().numpy(), toks, n, starts


def _phonemes(toks):
    return "".join((t.phonemes or "") + t.whitespace for t in toks).strip()


def n_phonemes(pipeline, markup):
    """Number of phonemes Kokoro speaks for the markup (stress and punctuation not counted)."""
    ps, _ = pipeline.g2p(markup)
    return len(NOT_PHONEME_RE.sub("", ps or ""))


def render_middle_copy(pipeline, markup, voice, speed, copies=3, sep=None):
    """Speak 'markup, markup, markup' and return (audio, phonemes) of the middle copy,
    or None. The first copy carries Kokoro's opening vowel, the last one the end of
    the utterance; the middle one has the tone of a phrase that continues. `copies`
    (odd) is higher for a very short piece, so its neighbours are copies too."""
    got = _copy_tokens(pipeline, markup, voice, speed, copies, sep)
    if got is None:
        return None
    audio, toks, n, starts = got
    i2, i3 = starts[copies // 2], starts[copies // 2 + 1]
    db, _ = frames(audio)
    s2, s3 = toks[i2].start_ts, toks[i3].start_ts
    a = quiet_point(db, s2 - GAP_BEFORE_S, s2 + GAP_AFTER_S)
    b = quiet_point(db, s3 - GAP_BEFORE_S, s3 + GAP_AFTER_S)
    if a is None or b is None or b <= a:
        return None
    LAST_CUT.update(audio=audio, a=int(a), b=int(b))
    return audio[a:b], _phonemes(toks[i2:i2 + n])


def render_last_copy(pipeline, markup, voice, speed, copies=2, sep=None):
    """For a piece that ends a sentence: speak 'markup. markup.' and return
    (audio, phonemes) of the last copy, or None. Being the end of the utterance,
    it has the falling end-of-sentence cadence the middle copy lacks."""
    got = _copy_tokens(pipeline, markup, voice, speed, copies, sep)
    if got is None:
        return None
    audio, toks, n, starts = got
    i2 = starts[-1]
    db, cen = frames(audio)
    a = quiet_point(db, toks[i2].start_ts - GAP_BEFORE_S, toks[i2].start_ts + GAP_AFTER_S)
    if a is None:
        return None
    ph = _phonemes(toks[i2:i2 + n])
    last = ph.rstrip(" " + PAUSE_PUNCT + "\"'”’»)]ˈˌː")[-1:]
    b = speech_end(db, cen, a, breath_ok=last not in OBSTRUENTS)
    if b is None or b <= a:
        return None
    LAST_CUT.update(audio=audio, a=int(a), b=int(b))
    out = audio[a:b].astype(np.float32).copy()
    n_fade = min(int(SR * FADE_OUT_S), len(out) // 2)  # soft end where a breath was cut
    out[len(out) - n_fade:] *= np.cos(np.linspace(0, np.pi / 2, n_fade, dtype=np.float32))
    return out, ph


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("out_dir")
    p.add_argument("--voice", default="am_adam")
    p.add_argument("--speed", type=float, default=0.7)
    p.add_argument("--no_double", action="store_true",
                   help="speak each piece once (keeps Kokoro's opening vowel)")
    p.add_argument("--short_phonemes", type=int, default=SHORT_PHONEMES,
                   help="pieces with at most this many phonemes get extra copies (0 = off)")
    p.add_argument("--short_copies", type=int, default=SHORT_COPIES,
                   help="copies spoken for a very short piece (odd; the middle one is kept)")
    p.add_argument("--short_sep", default=SHORT_SEP,
                   help="text put between the copies of a very short piece (default ' ... ', "
                        "a real pause; empty = the usual comma)")
    args = p.parse_args()

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    phonemes, cuts = {}, {}
    for job in jobs:
        LAST_CUT.clear()
        markup, speed = job["markup"], args.speed
        m = re.match(r"⟨([0-9.]+)⟩", markup)  # per-entry speed from the dictionary
        if m:
            markup, speed = markup[m.end():], float(m.group(1))
        got = None
        if not args.no_double:
            short = n_phonemes(pipeline, markup) <= args.short_phonemes
            mid = max(3, args.short_copies | 1) if short else 3
            sep = (args.short_sep or None) if short else None
            if end_punct(markup) in tuple(SENTENCE_END):
                got = render_last_copy(pipeline, markup, args.voice, speed, 3 if short else 2, sep)
                if got is None:
                    print(f"! {job['id']}: sentence-end cut not possible, using the middle copy",
                          flush=True)
            if got is None:
                LAST_CUT.clear()
                got = render_middle_copy(pipeline, markup, args.voice, speed, mid, sep)
                if got is None and short:  # not cut cleanly: the usual three with commas
                    short = False
                    got = render_middle_copy(pipeline, markup, args.voice, speed)
        if got is None:
            if not args.no_double:
                print(f"! {job['id']}: middle-copy cut not possible, spoken once", flush=True)
            got = render(pipeline, markup, args.voice, speed)
        audio, ph = got
        if audio is None:
            print(f"✗ Kokoro produced no audio for {job['id']}", file=sys.stderr)
            sys.exit(1)
        sf.write(out / f"{job['id']}.wav", audio, SR)
        if not args.no_double and short and LAST_CUT:
            sf.write(out / f"{job['id']}.ctx.wav", LAST_CUT["audio"], SR)
            cuts[job["id"]] = [LAST_CUT["a"], LAST_CUT["b"]]
        phonemes[job["id"]] = ph
        print(f"✓ {job['id']}", flush=True)

    (out / "cuts.json").write_text(json.dumps(cuts), encoding="utf-8")
    (out / "phonemes.json").write_text(json.dumps(phonemes, ensure_ascii=False, indent=1),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
