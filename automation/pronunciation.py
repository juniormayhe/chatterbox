"""
Pronunciation dictionary for tts2: load the TSV, find dictionary words in
text, and convert IPA to Kokoro (misaki US) phonemes.

Pure Python (no torch / kokoro imports) so both the Chatterbox venv and the
Kokoro venv can import it.

TSV columns (header required, extra columns ignored):
    word  aliases  lang  ipa  respelling  match  notes  [kokoro]
  aliases  other spellings separated by ';'
  match    'any' = match in any letter case; 'caps' = only when written ALL CAPS;
           'near' = ALL CAPS, or any case when next to another dictionary word
  kokoro   optional: exact Kokoro phonemes, overrides the IPA conversion
  speed    optional: Kokoro speed for this entry, e.g. 0.55 (default --kokoro_speed)
  say      optional: respelling read by Chatterbox (your voice) instead of
           Kokoro, for words Kokoro cannot say (e.g. Daath = Dah-aht)
"""

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_DICT = Path(
    "/Users/junior/Library/CloudStorage/OneDrive-Personal/Negocios/"
    "High Magick Practices/ebook/# IDEAS/pronunciations.tsv"
)

# Characters stripped from the edges of a token before lookup
EDGE_PUNCT = "\"'“”‘’()[]{}«».,;:!?…—–"
MAX_PHRASE_WORDS = 5
SENTENCE_END = ".!?…"
SPEED_OPEN, SPEED_CLOSE = "⟨", "⟩"  # markup prefix ⟨0.55⟩ = Kokoro speed for that piece
PAUSE_MARK = "‖"  # in the kokoro column: split the name here with a short pause
BREAK_PUNCT = ",;:.!?…—–"  # a Kokoro run is split into separate pieces here
# Kokoro r per language; default ɹ (English r). Latin and Greek: trilled r, as the HMP
# Classical Latin guide asks ("rolled r", Spanish perro)
LANG_RHOTIC = {"la": "r", "grc": "r"}

# ---------------------------------------------------------------------------
# IPA -> Kokoro (misaki US phoneme set)
# ---------------------------------------------------------------------------
IPA_VOWELS = set("aeiouɛɔəɪʊy")
KOKORO_VOWELS = set("ɑɛiOuɔəɪʊAIYWæʌɜ")

DIPHTHONGS = [("aj", "I"), ("ej", "A"), ("oj", "Y"), ("aw", "W")]
# Glides written with the non-syllabic mark (U+032F), as in Greek ai̯, eu̯, oi̯:
# always part of a diphthong, whatever follows. Kokoro has no token for the mark.
NONSYLLABIC = [("ai̯", "I"), ("ei̯", "A"), ("oi̯", "Y"), ("au̯", "W"), ("eu̯", "eu"),
               ("i̯", "j"), ("u̯", "w"), ("\u032f", "")]
VOWEL_MAP = {"a": "ɑ", "e": "ɛ", "o": "O", "y": "i"}
CONSONANT_MAP = {
    "tʃ": "ʧ", "dʒ": "ʤ", "ts": "ʦ",
    "g": "ɡ", "r": "ɹ", "ɾ": "ɹ", "ʁ": "ɹ", "ʀ": "ɹ",
    "χ": "x", "ʔ": "", "ː": "", "ʰ": "",
}


def _move_stress(word: str) -> str:
    """IPA puts ˈ/ˌ before the syllable; misaki wants it before the vowel.

    Each stress mark is carried forward to the next vowel."""
    out, pending = [], ""
    for ch in word:
        if ch in "ˈˌ":
            pending = ch
            continue
        if pending and ch in IPA_VOWELS:
            out.append(pending)
            pending = ""
        out.append(ch)
    return "".join(out)


def ipa_to_kokoro(ipa: str, rhotic: str = "ɹ") -> str:
    """Convert one IPA string (space separated words allowed) to Kokoro phonemes."""
    words = []
    for w in ipa.strip().split():
        w = unicodedata.normalize("NFC", w)
        w = _move_stress(w)
        for x, y in NONSYLLABIC:
            w = w.replace(x, y)
        for a, b in DIPHTHONGS:  # glide is a coda: no vowel follows it
            w = re.sub(a + r"(?![.ˈˌ]*[aeiouɛɔəɪʊy])", b, w)
        w = w.replace(".", "")
        for a, b in CONSONANT_MAP.items():
            w = w.replace(a, b)
        if rhotic != "ɹ":
            w = w.replace("ɹ", rhotic)
        w = "".join(VOWEL_MAP.get(ch, ch) for ch in w)
        if "ˈ" not in w:  # Kokoro sounds flat without any primary stress
            for i, ch in enumerate(w):
                if ch in KOKORO_VOWELS:
                    w = w[:i] + "ˈ" + w[i:]
                    break
        words.append(w)
    return " ".join(words)


# ---------------------------------------------------------------------------
# Dictionary
# ---------------------------------------------------------------------------
def _float(value) -> float:
    try:
        return float((value or "").strip())
    except ValueError:
        return 0.0


def norm_key(text: str) -> str:
    """Lowercase, strip accents, drop hyphens/apostrophes, collapse spaces."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.lower().replace("-", "").replace("'", "").replace("’", "")
    return " ".join(t.split())


@dataclass
class Entry:
    word: str
    ipa: str
    kokoro: str
    respelling: str
    match: str  # 'any' | 'caps' | 'near'
    lang: str
    say: str = ""  # Chatterbox respelling; when set, Kokoro is not used
    speed: float = 0.0  # Kokoro speed for this entry (0 = the --kokoro_speed default)


class Lexicon:
    def __init__(self, path: Path = DEFAULT_DICT, rhotic: str = "ɹ"):
        self.path = Path(path)
        self.entries: Dict[str, Entry] = {}
        with open(self.path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                word = (row.get("word") or "").strip()
                ipa = (row.get("ipa") or "").strip()
                if not word or not ipa:
                    continue
                lang = (row.get("lang") or "").strip()
                r = LANG_RHOTIC.get(lang, rhotic) if rhotic == "ɹ" else rhotic
                kokoro = (row.get("kokoro") or "").strip()
                kokoro = kokoro.replace("ɹ", r) if kokoro else ipa_to_kokoro(ipa, r)
                entry = Entry(word, ipa, kokoro, (row.get("respelling") or "").strip(),
                              (row.get("match") or "any").strip().lower(),
                              (row.get("lang") or "").strip(),
                              (row.get("say") or "").strip(),
                              _float(row.get("speed")))
                keys = [word] + [a for a in (row.get("aliases") or "").split(";") if a.strip()]
                for k in keys:
                    self.entries.setdefault(norm_key(k), entry)

    def __len__(self):
        return len(self.entries)

    def lookup(self, words: List[str], near: bool = False) -> Optional[Entry]:
        """words: original-case tokens (edge punctuation already stripped).

        near=True also accepts 'near' entries written in normal case (the
        caller checks that the word sits next to another dictionary word)."""
        key = norm_key(" ".join(words))
        if key.endswith("s") and key not in self.entries and words[-1][-2:] in ("'s", "’s"):
            key = key[:-1]
        entry = self.entries.get(key)
        if entry is None:
            return None
        if entry.match in ("caps", "near") and not all(
                w.isupper() for w in words if any(c.isalpha() for c in w)):
            if not (near and entry.match == "near"):
                return None
        return entry


# ---------------------------------------------------------------------------
# Segmenting a chunk into Chatterbox / Kokoro pieces
# ---------------------------------------------------------------------------
@dataclass
class Token:
    raw: str            # original token incl. punctuation
    lead: str           # leading punctuation
    core: str           # word itself
    tail: str           # trailing punctuation
    entry: Optional[Entry] = None
    span: int = 1       # >1 for the first token of a multi-word match; 0 = covered


def _split_token(raw: str) -> Token:
    core = raw.strip(EDGE_PUNCT)
    if not core:
        return Token(raw, raw, "", "")
    start = raw.find(core)
    return Token(raw, raw[:start], core, raw[start + len(core):])


def find_matches(text: str, lex: Lexicon) -> List[Token]:
    toks = [_split_token(t) for t in text.split()]
    i = 0
    while i < len(toks):
        hit = None
        for n in range(min(MAX_PHRASE_WORDS, len(toks) - i), 0, -1):
            group = toks[i:i + n]
            if not all(t.core for t in group):
                continue
            # a phrase may not run across inner punctuation (except the last token),
            # unless the dictionary lists it with those commas as a word or alias
            # ("Yod, Heh, Vav, Heh" = YHVH): then it is spoken as one name
            if any(t.lead for t in group[1:]):
                continue
            tails = [t.tail for t in group[:-1]]
            if any(tails):
                if any(tl not in ("", ",") for tl in tails):
                    continue
                words = [t.core + t.tail for t in group[:-1]] + [group[-1].core]
            else:
                words = [t.core for t in group]
            entry = lex.lookup(words)
            if entry:
                for t in group[:-1]:
                    t.tail = ""  # inner commas belong to the name: no pause there
                hit = (n, entry)
                break
        if hit:
            n, entry = hit
            toks[i].entry, toks[i].span = entry, n
            for t in toks[i + 1:i + n]:
                t.span = 0
            i += n
        else:
            i += 1

    # 'near' words (e.g. Amen) in normal case: Hebrew only beside another match
    changed = True
    while changed:
        changed = False
        for i, t in enumerate(toks):
            if t.entry or t.span == 0 or not t.core:
                continue
            entry = lex.lookup([t.core], near=True)
            if entry is None or entry.match != "near":
                continue
            prev = next((toks[j] for j in range(i - 1, -1, -1) if toks[j].span != 0), None)
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if (prev and prev.entry) or (nxt and nxt.entry):
                t.entry = entry
                changed = True
    return toks


def _kokoro_markup(toks: List[Token]) -> str:
    out = []
    for i, t in enumerate(toks):
        if t.span == 0:
            continue
        if t.entry:
            group = toks[i:i + t.span]
            label = " ".join(g.core for g in group)
            out.append(f"{t.lead}[{label}](/{t.entry.kokoro}/){group[-1].tail}")
        else:
            out.append(t.raw)
    return " ".join(out)


def _split_at_pause(markup: str) -> List[str]:
    """'Say [A B C](/x ‖ y z/), then' -> ['Say [A B C](/x/)', '[A B C](/y z/), then']."""
    pat = re.compile(r"\[([^\]]*)\]\(/([^/]*?)\s*" + PAUSE_MARK + r"\s*([^/]*)/\)")
    parts = []
    while True:
        m = pat.search(markup)
        if not m:
            break
        label = m.group(1)
        parts.append(markup[:m.start()] + f"[{label}](/{m.group(2)}/)")
        markup = f"[{label}](/{m.group(3)}/)" + markup[m.end():]
    return parts + [markup]


def _ends_sentence(group: List[Token]) -> bool:
    """A run never continues past a sentence end: otherwise Chatterbox gets
    "has a name. The" and the next sentence's first word dangles at its end."""
    return any(ch in SENTENCE_END for ch in group[-1].tail)


def _kind(t: Token) -> str:
    if not t.entry:
        return "tts"
    return "clip" if t.entry.say else "kokoro"


def segment(text: str, lex: Lexicon, min_tts_words: int = 3) -> List[Tuple[str, str, str]]:
    """Split text into [(kind, plain_text, extra)], kind 'tts' | 'kokoro' | 'clip'.

    kokoro: extra = Kokoro markup for the run.
    clip:   one 'say' word (e.g. Daath); extra = its respelling. tts2 splices a
            fixed audio clip of that respelling, rendered once per voice, so the
            word sounds the same every time.

    Ordinary runs shorter than min_tts_words that touch a Kokoro run or a clip
    are folded into Kokoro (Chatterbox Turbo hallucinates on one- or two-word
    inputs).
    """
    toks = find_matches(text, lex)
    if not any(t.entry for t in toks):
        return [("tts", text, "")]

    # group tokens (a multi-word match stays in one group; each clip stands alone)
    runs: List[List] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        kind = _kind(t)
        group = toks[i:i + max(t.span, 1)]
        if runs and runs[-1][0] == kind and kind != "clip" and not _ends_sentence(runs[-1][1]):
            runs[-1][1].extend(group)
        else:
            runs.append([kind, list(group)])
        i += max(t.span, 1)

    def words(run):
        return sum(1 for t in run[1] if t.core)

    changed = True
    while changed:
        changed = False
        for idx, run in enumerate(runs):
            if run[0] != "tts" or words(run) >= min_tts_words:
                continue
            if any(0 <= j < len(runs) and runs[j][0] in ("kokoro", "clip") for j in (idx - 1, idx + 1)):
                run[0] = "kokoro"
                changed = True
        merged = []
        for kind, group in runs:
            if merged and merged[-1][0] == kind and kind != "clip" and not _ends_sentence(merged[-1][1]):
                merged[-1][1].extend(group)
            else:
                merged.append([kind, list(group)])
        runs = merged

    return _emit_runs(runs)


def _emit_runs(runs: List[List]) -> List[Tuple[str, str, str]]:
    """Turn [kind, tokens] runs into the (kind, plain_text, extra) list."""
    # Kokoro runs together a list of names ("El, Shaddai, the threefold Qadosh"),
    # so each comma-separated item becomes its own piece; tts2 puts a real pause
    # between pieces.
    split_runs = []
    for kind, group in runs:
        if kind != "kokoro":
            split_runs.append([kind, group])
            continue
        cur = []
        for t in group:
            cur.append(t)
            if any(ch in BREAK_PUNCT for ch in t.tail):  # only a phrase's last token has a tail
                split_runs.append([kind, cur])
                cur = []
        if cur:
            split_runs.append([kind, cur])
    runs = split_runs

    result = []
    for kind, group in runs:
        plain = " ".join(t.raw for t in group)
        if kind == "kokoro":
            # a pause mark ‖ in an entry's Kokoro phonemes splits the name into two
            # pieces with a short silence between them (Eheieh ‖ Asher Eheieh)
            parts = _split_at_pause(_kokoro_markup(group))
            speeds = [t.entry.speed for t in group if t.entry and t.entry.speed]
            if speeds:  # the slowest entry in the piece sets its speed
                parts = [f"{SPEED_OPEN}{min(speeds)}{SPEED_CLOSE}{m}" for m in parts]
            for markup in parts[:-1]:
                result.append((kind, PAUSE_MARK, markup))
            result.append((kind, plain, parts[-1]))
        elif kind == "clip":
            result.append((kind, plain, group[0].entry.say))
        else:
            result.append((kind, plain, ""))
    return result


def segment_sentences(text: str, lex: Lexicon, min_tts_words: int = 3) -> List[Tuple[str, str, str]]:
    """Like segment(), but a sentence that holds a dictionary word goes to Kokoro
    as a whole (tts3). Sentences without one stay with Chatterbox.

    'say' words (Daath) keep their fixed clip, since Kokoro cannot say them; the
    rest of their sentence is still Kokoro.
    """
    toks = find_matches(text, lex)
    if not any(t.entry for t in toks):
        return [("tts", text, "")]

    # one [kind, tokens] group per word or dictionary phrase, tagged by sentence
    groups: List[List] = []
    sentence = i = 0
    while i < len(toks):
        t = toks[i]
        group = toks[i:i + max(t.span, 1)]
        groups.append([_kind(t), list(group), sentence])
        if _ends_sentence(group):
            sentence += 1
        i += max(t.span, 1)

    foreign = {s for kind, _, s in groups if kind != "tts"}
    runs: List[List] = []
    for kind, group, s in groups:
        if kind == "tts" and s in foreign:
            kind = "kokoro"
        # Chatterbox runs are whole sentences here, so they may join across a
        # sentence end; Kokoro runs may not (as in segment())
        if runs and runs[-1][0] == kind and kind != "clip" and (
                kind == "tts" or not _ends_sentence(runs[-1][1])):
            runs[-1][1].extend(group)
        else:
            runs.append([kind, list(group)])

    # a very short Chatterbox sentence ("Yes.") beside Kokoro: Chatterbox Turbo
    # hallucinates on one or two words, so Kokoro takes it too
    for idx, run in enumerate(runs):
        if run[0] == "tts" and sum(1 for t in run[1] if t.core) < min_tts_words and any(
                0 <= j < len(runs) and runs[j][0] in ("kokoro", "clip") for j in (idx - 1, idx + 1)):
            run[0] = "kokoro"
    return _emit_runs(runs)
