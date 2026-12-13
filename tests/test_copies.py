"""Eigene Kopien gemeinsamer Bausteine: byteweise gleich der Vorlage (nur das Präfix im Import darf abweichen), mit gespeichertem Hash.

`mzd_rng.py` ist eine unveränderte Kopie von `tools/templates/rng_splitmix64_exact.py` des Website-Repos. Der Hash unten ist der SHA-256 der Datei; ändert jemand die Kopie,
schlägt der Test fehl, und die Änderung muss bewusst in der Vorlage und hier nachgezogen werden. Zusätzlich die Referenzwerte der Bibliothek (SplitMix64 mit Zufalls-Seed 0).
"""

import hashlib
from pathlib import Path

import mzd_rng as R

ROOT = Path(__file__).resolve().parent.parent
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_rng_copy_has_the_stored_hash():
    assert hashlib.sha256((ROOT / "mzd_rng.py").read_bytes()).hexdigest() == RNG_SHA256


def test_rng_copy_equals_the_template_if_the_website_repo_is_next_to_it():
    tmpl = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not tmpl.exists():
        return  # in der CI liegt das Website-Repo nicht daneben; dort gilt der gespeicherte Hash
    assert tmpl.read_bytes() == (ROOT / "mzd_rng.py").read_bytes()


def test_splitmix64_reference_values():
    """Die Ausgabefolge mit Zustand 0 (veröffentlichte Referenz von SplitMix64): Zustand += 0x9E3779B97F4A7C15, dann zweimal xor-schieben-multiplizieren."""
    g = R.SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_no_hash_calls_in_the_demo_modules():
    """Zufall nur über SplitMix64; das eingebaute hash() ist je Prozess verschieden und darf nirgends vorkommen."""
    import re

    for name in ("mzd_algorithm.py", "mzd_scenario.py", "mzd_evaluation.py", "app.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])hash\(", text), name
        assert "import random" not in text, name   # die Zufallsströme der Rechnung kommen nur aus SplitMix64 (mzd_presets.py nutzt random nur für den Würfel-Button)
