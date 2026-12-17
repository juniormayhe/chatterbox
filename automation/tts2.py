"""
tts2 — Chatterbox voice cloning with dictionary pronunciations.

Same output as the `tts` alias (batch_tts.py): one audioNN.mp3 per chunk in
~/Downloads/<name>-<timestamp>/. Chunks without dictionary words are rendered
exactly like `tts`. In chunks that contain a word from the pronunciation TSV
(Hebrew / Greek / Latin names), the span around the word is rendered by Kokoro
from the word's IPA, converted into the reference voice with Chatterbox VC, and
spliced between the Chatterbox pieces. Words with a 'say' respelling (e.g.
Daath = Dah-aht) use a fixed Chatterbox clip from clip_cache/<voice>/, rendered
once and reused so they always sound the same; delete the .wav to re-render, or
copy one of its .takeNN.wav files over it to pick another take.

Kokoro runs in its own venv (.venv-kokoro) through automation/kokoro_render.py.

    .venv/bin/python automation/tts2.py --reference_audio voice.mp3 --text_file script.txt
    .venv/bin/python automation/tts2.py ... --dry_run      # show matches, render nothing
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime  # noqa: E402

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from text_splitter import split_text_with_breaks  # noqa: E402
from mp3_encoder import save_as_mp3, normalize_loudness  # noqa: E402
from pronunciation import DEFAULT_DICT, Lexicon, segment, segment_sentences  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KOKORO_PY = ROOT / ".venv-kokoro" / "bin" / "python"
SR = 24000
PAUSE_MS = {"‖": 180, ",": 300, ";": 420, ":": 380, ".": 450, "!": 450, "?": 450, "…": 450, "—": 300, "–": 300}
INNER_PAUSE_DEFAULT_MS = 70
FADE_MS = 12
SHORT_TAKES = 3  # takes rendered for a short Chatterbox run; the best one is kept
CLIP_DIR = ROOT / "clip_cache"  # fixed audio for 'say' words, per voice
CLIP_RENDERS = 4    # Chatterbox renders used to pick a clip (3 takes each)
CLIP_MIN_GAP_S = 0.2  # shorter gaps are inside the word, longer ones end a take
VC_PAD_MS = 300    # silence added around Kokoro audio before voice conversion
PIECE_LUFS = -24.0  # level pieces are matched at before splicing; save_as_mp3 sets the final level


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference_audio", required=True)
    p.add_argument("--text_file", required=True)
    p.add_argument("--output_dir", default=str(Path.home() / "Downloads"))
    p.add_argument("--dict", default=str(DEFAULT_DICT), help="Pronunciation TSV")
    p.add_argument("--max_chunk_chars", type=int, default=150)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    # Chatterbox sampling: same defaults as batch_tts.py (`tts`)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=0, help="0 = random")
    p.add_argument("--target_lufs", type=float, default=-16.0)
    p.add_argument("--bitrate", type=int, default=128)
    p.add_argument("--newline_silence_ms", type=int, default=600)
    p.add_argument("--sentence_silence_ms", type=int, default=300)
    p.add_argument("--pause_ms", type=int, default=2000)
    # Kokoro / splice settings (defaults = the tested PoC setup)
    p.add_argument("--kokoro_voice", default="am_adam")
    p.add_argument("--kokoro_speed", type=float, default=0.7)
    p.add_argument("--vc_engine", choices=["orig", "turbo"], default="orig")
    p.add_argument("--pitch_ref", choices=["target", "tts", "none"], default="target")
    p.add_argument("--min_tts_words", type=int, default=3)
    p.add_argument("--rhotic", default="ɹ",
                   help="Kokoro phoneme used for r (default ɹ = English r; try ɾ for a tapped r)")
    p.add_argument("--short_copies", type=int, default=5,
                   help="times Kokoro repeats a very short piece (a lone letter name); "
                        "the middle copy is kept (3 = as any other piece)")
    p.add_argument("--short_sep", default=" ... ",
                   help="text between those copies (default ' ... ', a real pause)")
    p.add_argument("--whole_sentence", action="store_true",
                   help="tts3 mode: a sentence with a dictionary word is spoken by Kokoro "
                        "as a whole, not only the span around the word")
    p.add_argument("--dry_run", action="store_true",
                   help="Print chunks, matches and Kokoro phonemes; render nothing")
    return p.parse_args()


def setup_logging(log_file: Path):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler(log_file, encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)],
                        force=True)  # text_splitter may already have configured root


def trim(y):
    return librosa.effects.trim(y, top_db=38, frame_length=4096, hop_length=1024)[0]


def fade(y, ms=FADE_MS):
    n = min(int(SR * ms / 1000), len(y) // 2)
    if n > 0:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        y = y.astype(np.float32).copy()
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def median_f0(y):
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=400, sr=SR)
    v = f0[voiced]
    return float(np.median(v)) if len(v) else None


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def main():
    args = parse_args()
    ref = Path(args.reference_audio)
    text_file = Path(args.text_file)
    for f in (ref, text_file, Path(args.dict)):
        if not f.exists():
            sys.exit(f"✗ Not found: {f}")

    lex = Lexicon(Path(args.dict), rhotic=args.rhotic)
    text = text_file.read_text(encoding="utf-8")
    chunks = split_text_with_breaks(text, max_chars=args.max_chunk_chars)
    seg = segment_sentences if args.whole_sentence else segment
    plan = [(chunk, para, seg(chunk, lex, args.min_tts_words)) for chunk, para in chunks]
    n_mixed = sum(1 for *_, segs in plan if any(k == "kokoro" for k, *_ in segs))

    if args.dry_run:
        print(f"Dictionary: {len(lex)} keys from {args.dict}")
        print(f"{len(plan)} chunks, {n_mixed} with dictionary words\n")
        for i, (chunk, _, segs) in enumerate(plan, 1):
            if len(segs) == 1 and segs[0][0] == "tts":
                print(f"[{i:02d}] tts     {chunk}")
                continue
            print(f"[{i:02d}]")
            for kind, plain, markup in segs:
                print(f"      {kind:7s} {markup or plain}")
        return

    out_dir = Path(args.output_dir) / f"{text_file.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_kokoro"
    setup_logging(out_dir / "output.log")
    logging.info(f"Reference: {ref}")
    logging.info(f"Dictionary: {len(lex)} keys ({args.dict})")
    logging.info(f"{len(plan)} chunks, {n_mixed} with dictionary words")
    logging.info(f"Kokoro: {args.kokoro_voice} x{args.kokoro_speed}, VC: {args.vc_engine}, "
                 f"pitch ref: {args.pitch_ref}")

    # 1. Kokoro: render every dictionary span in one process
    jobs, cuts = [], {}
    for ci, (_, _, segs) in enumerate(plan, 1):
        for si, (kind, plain, markup) in enumerate(segs, 1):
            if kind == "kokoro":
                jobs.append({"id": f"c{ci:03d}_s{si}", "markup": markup})
    if jobs:
        if not KOKORO_PY.exists():
            sys.exit(f"✗ Kokoro venv missing: {KOKORO_PY}")
        work.mkdir(exist_ok=True)
        (work / "jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")
        logging.info(f"Kokoro: rendering {len(jobs)} spans...")
        r = subprocess.run([str(KOKORO_PY), str(ROOT / "automation" / "kokoro_render.py"),
                            str(work / "jobs.json"), str(work),
                            "--voice", args.kokoro_voice, "--speed", str(args.kokoro_speed),
                            "--short_copies", str(args.short_copies),
                            f"--short_sep={args.short_sep}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            logging.error(r.stderr[-2000:])
            sys.exit("✗ Kokoro rendering failed")
        for line in r.stdout.splitlines():
            if line.startswith("!"):
                logging.warning(line)
        phon = json.loads((work / "phonemes.json").read_text(encoding="utf-8"))
        cuts_file = work / "cuts.json"
        cuts = json.loads(cuts_file.read_text(encoding="utf-8")) if cuts_file.exists() else {}
        for job in jobs:
            logging.info(f"  {job['id']}: {job['markup']}\n      phonemes: {phon.get(job['id'], '')}")

    # 2. Models
    from chatterbox.tts_optimized import ChatterboxTurboOptimized
    from chatterbox.models.s3tokenizer import S3_SR
    model = ChatterboxTurboOptimized.from_pretrained(
        device=args.device, use_compile=False, use_mixed_precision=False, speed_preset="balanced")
    model.prepare_conditionals(str(ref), norm_loudness=True)

    vc = None
    if jobs and args.vc_engine == "orig":
        from chatterbox.vc import ChatterboxVC
        vc = ChatterboxVC.from_pretrained(args.device)
        vc.set_target_voice(str(ref))

    ref_f0 = None
    if jobs and args.pitch_ref == "target":
        ref_f0 = median_f0(librosa.load(str(ref), sr=SR)[0])
        logging.info(f"Reference F0: {ref_f0 and round(ref_f0, 1)} Hz")

    def tts(text):
        wav = model.generate(text, temperature=args.temperature, top_p=args.top_p,
                             top_k=args.top_k, repetition_penalty=args.repetition_penalty)
        return wav.squeeze(0).numpy()

    def tts_run(text):
        """Chatterbox for a run of text. Short runs (a 'say' respelling such as
        "Dah-aht." on its own) are unstable in Turbo, so render a few takes and
        keep the one closest to the length expected from its syllable count."""
        if len(text.split()) >= args.min_tts_words:
            return trim(tts(text))
        syllables = max(1, len(re.findall(r"[aeiouy]+", text.lower())))
        target = 0.3 * syllables + 0.2
        takes = [trim(tts(text)) for _ in range(SHORT_TAKES)]
        best = min(takes, key=lambda y: abs(len(y) / SR - target))
        logging.info(f"  short run {text!r}: takes "
                     f"{[round(len(y) / SR, 2) for y in takes]}s, kept {len(best) / SR:.2f}s "
                     f"(target {target:.2f}s)")
        return best

    voice_key = f"{ref.stem}-{hashlib.md5(ref.read_bytes()).hexdigest()[:8]}"
    clip_dir = CLIP_DIR / voice_key
    clips = {}

    def get_clip(say):
        """Fixed audio for a 'say' respelling, rendered once per voice and reused,
        so the word sounds identical every time. Chatterbox reads
        "Dah-aht. Dah-aht. Dah-aht." a few times; the takes are cut at the pauses
        and the take nearest the median length (the most typical one) is kept."""
        if say in clips:
            return clips[say]
        slug = re.sub(r"[^a-z0-9]+", "-", say.lower()).strip("-")
        path = clip_dir / f"{slug}.wav"
        if not path.exists():
            clip_dir.mkdir(parents=True, exist_ok=True)
            takes = []
            for k in range(CLIP_RENDERS):
                set_seed(1000 + k)
                y = trim(tts(f"{say}. {say}. {say}."))
                iv = librosa.effects.split(y, top_db=30, frame_length=1024, hop_length=256)
                merged = []
                for a, b in iv:  # join pieces split by short gaps inside the word
                    if merged and (a - merged[-1][1]) / SR < CLIP_MIN_GAP_S:
                        merged[-1][1] = b
                    else:
                        merged.append([a, b])
                if len(merged) == 3:  # one take per sentence, nothing extra
                    takes += [y[a:b] for a, b in merged]
            if not takes:
                takes = [tts_run(f"{say}.")]
            med = float(np.median([len(t) for t in takes]))
            best = min(takes, key=lambda t: abs(len(t) - med))
            import soundfile as sf
            sf.write(path, best, SR)
            for n, t in enumerate(takes, 1):
                sf.write(clip_dir / f"{slug}.take{n:02d}.wav", t, SR)
            logging.info(f"  clip {say!r}: {len(takes)} takes "
                         f"{[round(len(t) / SR, 2) for t in takes]}s, kept {len(best) / SR:.2f}s -> {path}")
        clips[say] = librosa.load(path, sr=SR)[0]
        return clips[say]

    def convert(y, pitch_to):
        src_f0 = median_f0(y)
        if pitch_to and src_f0:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=12 * np.log2(pitch_to / src_f0), n_fft=512)
        # VC invents a vowel when the audio starts right on a consonant
        # ("Tiferet" came out "o-tiferet"); silence around it gives a clean onset.
        pad = np.zeros(int(SR * VC_PAD_MS / 1000), dtype=np.float32)
        y = np.concatenate([pad, y.astype(np.float32), pad])
        x = torch.from_numpy(librosa.resample(y, orig_sr=SR, target_sr=S3_SR)).float()[None]
        with torch.inference_mode():
            if vc is not None:
                toks, _ = vc.s3gen.tokenizer(x)
                out, _ = vc.s3gen.inference(speech_tokens=toks, ref_dict=vc.ref_dict)
            else:
                toks, _ = model.s3gen.tokenizer(x)
                out, _ = model.s3gen.inference(speech_tokens=toks, ref_dict=model.conds.gen,
                                               n_cfm_timesteps=2)
        return out.squeeze(0).cpu().numpy()

    def quietest(y, center, radius_ms=80):
        """Sample index of the quietest 20 ms near `center`."""
        r, w = int(SR * radius_ms / 1000), int(SR * 0.02)
        lo, hi = max(0, center - r), min(len(y) - w, center + r)
        if hi <= lo:
            return max(0, min(center, len(y)))
        pos = range(lo, hi, w // 4)
        return min(pos, key=lambda k: float(np.mean(y[k:k + w] ** 2))) + w // 2

    def convert_in_context(y_full, a, b, pitch_to):
        """A very short piece (a lone "Heh,"): VC invents consonants at the edges of
        a quarter-second clip. Convert the whole Kokoro utterance (the word repeated
        with pauses) and cut the wanted copy out of the converted audio."""
        out = convert(y_full, pitch_to)
        pad = int(SR * VC_PAD_MS / 1000)
        scale = len(out) / (len(y_full) + 2 * pad)
        a2 = quietest(out, int((pad + a) * scale))
        b2 = quietest(out, int((pad + b) * scale))
        return out[a2:b2] if b2 > a2 else out

    # 3. Chunks
    ok = failed = 0
    start = datetime.now()
    for ci, (chunk, para, segs) in enumerate(plan, 1):
        mp3 = out_dir / f"audio{ci:02d}.mp3"
        silence = args.newline_silence_ms if para else args.sentence_silence_ms
        try:
            if args.seed:
                set_seed(args.seed + ci)
            if not any(ch.isalnum() for ch in chunk):
                wav = np.zeros(int(SR * args.pause_ms / 1000), dtype=np.float32)
            elif len(segs) == 1 and segs[0][0] == "tts":
                wav = tts(chunk)
            else:
                pieces = []
                for si, (kind, plain, extra) in enumerate(segs, 1):
                    if kind == "tts":
                        y = normalize_loudness(tts_run(plain), SR, PIECE_LUFS)
                    elif kind == "clip":
                        y = normalize_loudness(get_clip(extra), SR, PIECE_LUFS)
                    else:
                        y = librosa.load(work / f"c{ci:03d}_s{si}.wav", sr=SR)[0]
                        pitch_to = ref_f0
                        if args.pitch_ref == "tts":
                            tts_parts = [p for k, p in pieces if k == "tts"]
                            pitch_to = median_f0(np.concatenate(tts_parts)) if tts_parts else None
                        jid = f"c{ci:03d}_s{si}"
                        ctx = work / f"{jid}.ctx.wav"
                        if jid in cuts and ctx.exists():
                            conv = convert_in_context(librosa.load(ctx, sr=SR)[0], *cuts[jid], pitch_to)
                        else:
                            conv = convert(trim(y), pitch_to)
                        y = normalize_loudness(trim(conv), SR, PIECE_LUFS)
                    pieces.append((kind, y))
                parts = []
                for (kind, y), (_, plain, _) in zip(pieces, segs):
                    parts.append(fade(y))
                    last = re.sub(r"[\"'”’»)\]]+$", "", plain.rstrip())[-1:]  # skip closing quotes
                    parts.append(np.zeros(int(SR * PAUSE_MS.get(last, INNER_PAUSE_DEFAULT_MS) / 1000),
                                          dtype=np.float32))
                wav = np.concatenate(parts[:-1])
                logging.info(f"Chunk {ci}: spliced {len(segs)} pieces "
                             f"({sum(1 for k, *_ in segs if k == 'kokoro')} Kokoro, "
                             f"{sum(1 for k, *_ in segs if k == 'clip')} clip)")
            save_as_mp3(torch.from_numpy(np.asarray(wav, dtype=np.float32))[None], SR, str(mp3),
                        target_lufs=args.target_lufs, bitrate=args.bitrate * 1000,
                        prepend_silence_ms=silence)
            ok += 1
            print(f"✓ {mp3.name} ({ci}/{len(plan)})", flush=True)
        except Exception as e:  # keep going, like batch_tts
            failed += 1
            logging.error(f"Chunk {ci} failed: {e}")

    secs = (datetime.now() - start).total_seconds()
    logging.info(f"Done: {ok} ok, {failed} failed, {secs:.0f}s. Output: {out_dir}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
