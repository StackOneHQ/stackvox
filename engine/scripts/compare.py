"""Check the native engine's text rules and phonemes against the Python engine.

    python scripts/compare.py path/to/stackvox-engine [more.md ...]

Run it with stackvox installed. Uses the strings in tests/test_text.py, the repo's
Markdown and a phrase or two per language, plus any files given.
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import espeakng_loader
from kokoro_onnx.tokenizer import Tokenizer

from stackvox.engine import _split_sentences
from stackvox.text import normalize_for_speech

REPO = Path(__file__).resolve().parents[2]
# The native engine drops these on purpose; Python has Kokoro read them out.
LANGUAGE_MARKERS = re.compile(r"\((?:en|es|fr|hi|it|pt)(?:-[a-z]+)*\)")
PHRASES = {
    "en-us": ["stackvox needs your attention", 'Run "git push" (or don\'t), then wait 1.5s; done!'],
    "en-gb": ["Your schedule is ready for review.", "The garage (by the lab) costs £4.50."],
    "fr-fr": ["unified cloud api est prêt pour vous", "approbation requise dans « web frontend » !"],
    "it": ["stackvox è pronto per Lei", "serve la Sua attenzione: 3,5 minuti"],
    "pt-br": ["stackvox está pronto para você", "aprovação necessária em hubspot sync"],
    "hi": ["stackvox aapke liye taiyaar hai", "नमस्ते, आप कैसे हैं?"],
    "es": ["¿Está listo? ¡Sí!", "stackvox necesita su atención"],
}


def requests(extra: list[Path]) -> list[dict]:
    tree = ast.parse((REPO / "tests/test_text.py").read_text())
    texts = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)]
    texts = [text for text in texts if isinstance(text, str)]
    for path in [*REPO.glob("*.md"), *REPO.glob("docs/*.md"), *extra]:
        document = path.read_text()
        texts += [document, *document.split("\n\n")]
    found = [
        {"text": text, "lang": "en-us", "markdown": markdown}
        for text in dict.fromkeys(texts)
        for markdown in (True, False)
    ]
    for lang, phrases in PHRASES.items():
        found += [{"text": phrase, "lang": lang, "markdown": False} for phrase in phrases]
    return found


def main() -> int:
    binary, *extra = sys.argv[1:]
    cases = requests([Path(path) for path in extra])
    output = subprocess.run(
        [
            binary,
            "inspect",
            "--espeak",
            espeakng_loader.get_library_path(),
            "--espeak-data",
            espeakng_loader.get_data_path(),
        ],
        input="".join(json.dumps(case) + "\n" for case in cases),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    results = [json.loads(line) for line in output.split("\n") if line]
    assert len(results) == len(cases), f"{len(results)} results for {len(cases)} cases"

    tokenizer = Tokenizer()
    wrong_text = wrong_phonemes = sentences = 0
    for case, actual in zip(cases, results, strict=True):
        expected = normalize_for_speech(case["text"], markdown=case["markdown"])
        if actual["normalized"] != expected:
            wrong_text += 1
            print(f"TEXT {case}\n  python {expected!r}\n  rust   {actual['normalized']!r}")
            continue
        for sentence, phonemes in zip(_split_sentences(expected), actual["phonemes"], strict=True):
            sentences += 1
            python = LANGUAGE_MARKERS.sub("", tokenizer.phonemize(sentence, case["lang"]))
            python = " ".join(python.split())
            rust = " ".join("".join(p for p in phonemes if p in tokenizer.vocab).split())
            if python != rust:
                wrong_phonemes += 1
                print(f"PHONEMES {case['lang']} {sentence!r}\n  python {python}\n  rust   {rust}")
    print(f"text: {len(cases) - wrong_text} of {len(cases)} match")
    print(f"phonemes: {sentences - wrong_phonemes} of {sentences} sentences match")
    return 1 if wrong_text or wrong_phonemes else 0


if __name__ == "__main__":
    sys.exit(main())
