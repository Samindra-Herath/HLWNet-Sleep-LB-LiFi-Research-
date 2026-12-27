"""
paper/lint_manuscript.py
Stage 6 Automated Disclosure, Overclaim, Seed-Separation, Citation & Font Linter.
Enforces all 11 rules from Section 5 of week7_antigravity_build_spec.md plus
PDF font verification (zero Type 3 fonts) and page-cap checking.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys


def strip_comments(tex: str) -> str:
    """Remove LaTeX comments (unescaped % to end of line)."""
    lines = []
    for line in tex.splitlines():
        out = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            out.append(line[i])
            i += 1
        lines.append("".join(out))
    return "\n".join(lines)


def extract_section(tex: str, start_pat: str, end_pat: str) -> str:
    m1 = re.search(start_pat, tex, flags=re.IGNORECASE | re.DOTALL)
    if not m1:
        return ""
    rest = tex[m1.end():]
    m2 = re.search(end_pat, rest, flags=re.IGNORECASE | re.DOTALL)
    return rest[: m2.start()] if m2 else rest


def check_pdf_fonts_and_pages(pdf_path: Path, max_pages: int) -> list[str]:
    errors: list[str] = []
    if not pdf_path.is_file():
        return [f"Missing compiled PDF: {pdf_path}"]

    pdffonts = shutil.which("pdffonts") or r"C:\poppler\Library\bin\pdffonts.exe"
    pdfinfo = shutil.which("pdfinfo") or r"C:\poppler\Library\bin\pdfinfo.exe"

    if Path(pdffonts).is_file():
        res = subprocess.run([pdffonts, str(pdf_path)], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines()[2:]:
            if "Type 3" in line:
                errors.append(f"Type 3 font detected in {pdf_path.name}: {line}")
    else:
        errors.append(f"pdffonts not found at {pdffonts}")

    if Path(pdfinfo).is_file():
        res = subprocess.run([pdfinfo, str(pdf_path)], capture_output=True, text=True, check=True)
        m = re.search(r"^Pages:\s+(\d+)", res.stdout, flags=re.MULTILINE)
        if not m:
            errors.append("Could not parse page count from pdfinfo output")
        else:
            pages = int(m.group(1))
            if pages > max_pages:
                errors.append(f"Page count {pages} exceeds hard cap max_pages={max_pages}")
            else:
                print(f"[PASS] PDF page count: {pages} <= {max_pages} (zero Type 3 fonts)")
    else:
        errors.append(f"pdfinfo not found at {pdfinfo}")

    return errors


def lint_manuscript(paper_dir: Path, max_pages: int = 10, check_pdf: bool = True) -> int:
    main_tex_path = paper_dir / "main.tex"
    refs_bib_path = paper_dir / "refs.bib"
    tables_dir = paper_dir / "tables"
    pdf_path = paper_dir / "submission_final.pdf"

    assert main_tex_path.is_file(), f"Missing {main_tex_path}"
    assert refs_bib_path.is_file(), f"Missing {refs_bib_path}"

    raw_tex = main_tex_path.read_text(encoding="utf-8")
    tex = strip_comments(raw_tex)
    bib = refs_bib_path.read_text(encoding="utf-8")

    # Combine main.tex + input tables for global checks where appropriate
    tables_concat = ""
    for tp in sorted(tables_dir.glob("*.tex")):
        tables_concat += "\n" + tp.read_text(encoding="utf-8")
    full_text = tex + "\n" + tables_concat

    abstract = extract_section(tex, r"\\begin\{abstract\}", r"\\end\{abstract\}")
    intro = extract_section(tex, r"\\section\{Introduction\}", r"\\section\{")
    results = extract_section(tex, r"\\section\{Results[^}]*\}", r"\\section\{Limitations")

    violations: list[str] = []

    def fail(rule_no: int, msg: str) -> None:
        violations.append(f"[Rule {rule_no}] {msg}")

    # Rule 1: Weak-baseline headline & BB+PA triple win (EE, outage, P5) in BOTH Abstract AND Sec. VI Results
    abs_intro = abstract + "\n" + intro
    if re.search(r"(\+66\s*\\%|66\s*\\%\s*EE|\+66%|66%\s*EE)", abs_intro, flags=re.IGNORECASE):
        fail(1, "Forbidden +66% EE weak-baseline headline found in Abstract/Intro")

    for loc_name, block in (("Abstract", abstract), ("Section VI Results", results)):
        if not re.search(r"BB\s*\(full-cap,\s*\+PA\)|Blockage-Blind\s*\(full-cap,\s*\+Prop\.\s*Assoc\)", block):
            fail(1, f"{loc_name} missing explicit BB (full-cap, +PA) mention")
        if not re.search(r"14\.50?\s*\\%|14\.50?%", block):
            fail(1, f"{loc_name} missing -14.5% / -14.50% mean rel. EE vs BB+PA")
        if not re.search(r"outage", block, flags=re.IGNORECASE):
            fail(1, f"{loc_name} missing BB+PA outage win disclosure")
        if not re.search(r"P5|5th-percentile", block, flags=re.IGNORECASE):
            fail(1, f"{loc_name} missing BB+PA P5 throughput win disclosure")
        if not re.search(r"27/27|all\s+27", block, flags=re.IGNORECASE):
            fail(1, f"{loc_name} missing 27/27 scope for BB+PA triple win")

    if not re.search(r"31\.54?\s*\\%|31\.5\s*\\%", full_text):
        fail(1, "Missing +31.5% / +31.54% mean rel. EE gain vs Always-On (+PA)")

    # Rule 2: Retracted Nighttime claim
    if re.search(r"beats\s+all[^\n.]*nighttime|highest[^\n.]*nighttime[^\n.]*Proposed-Hyst", tex, flags=re.IGNORECASE):
        fail(2, "Forbidden retracted Nighttime blanket-win claim found")
    if not re.search(r"(BB\s*\(full-cap,\s*\+PA\)|Blockage-Blind\s*\(full-cap,\s*\+PA\))[^\n.]{0,120}(nighttime|Nighttime)", tex, flags=re.IGNORECASE):
        fail(2, "Missing explicit disclosure that BB (full-cap, +PA) leads raw 1x Nighttime EE")

    # Rule 3: P6 & 12 Holm failures
    if re.search(r"all\s+8\s+[^\n.]{0,40}(met|passed|succeeded)", tex, flags=re.IGNORECASE):
        fail(3, "Forbidden 'all 8 met/passed' overclaim found")
    for pat, desc in (
        (r"7/8|7\s+of\s+8", "7/8 MET"),
        (r"\bP6\b", "P6"),
        (r"NOT\s+MET", "NOT MET"),
        (r"20/27", "20/27"),
        (r"\b12\b", "12 failing tests"),
    ):
        if not re.search(pat, full_text):
            fail(3, f"Missing required P6/Holm disclosure: {desc}")

    # Rule 4: Deep RL overclaim
    if re.search(r"Deep\s+RL\s+is\s+unnecessary|DRL[^\n.]{0,30}not\s+needed", tex, flags=re.IGNORECASE):
        fail(4, "Forbidden Deep RL overclaim found")
    for pat, desc in (
        (r"243", "243-state tabular Q-table"),
        (r"Proposed-QL", "Proposed-QL"),
        (r"TOST", "TOST"),
        (r"27/27", "27/27 TOST equivalence"),
    ):
        if not re.search(pat, full_text):
            fail(4, f"Missing required QL/TOST scoping: {desc}")

    # Rule 5: Greedy-EE complexity & eviction
    if re.search(r"(Greedy-EE[^\n.]{0,60}upper\s+bound|upper\s+bound[^\n.]{0,60}Greedy-EE)", tex, flags=re.IGNORECASE):
        if not re.search(r"(not|never)[^\n.]{0,25}upper\s+bound", tex, flags=re.IGNORECASE):
            fail(5, "Forbidden 'upper bound' description of Greedy-EE")
    if not (re.search(r"O\(N\^2\)|\\mathcal\{O\}\(N\^2\)", tex) and re.search(r"O\(N\^3\s*U\)|\\mathcal\{O\}\(N\^3\s*U\)", tex)):
        fail(5, "Missing O(N^2) and O(N^3 U) complexity for Greedy-EE")
    if not re.search(r"non-evicting", tex, flags=re.IGNORECASE):
        fail(5, "Missing 'non-evicting' disclosure for guarded Greedy-EE (+PA+G)")

    # Rule 6: Visible-flicker claim
    for m in re.finditer(r"prevents[^\n.]{0,30}flicker|visible[^\n.]{0,20}flicker", tex, flags=re.IGNORECASE):
        ctx = tex[max(0, m.start() - 80) : min(len(tex), m.end() + 80)]
        if not re.search(r"(not|no\s+visible|zero\s+visible|does\s+not\s+model|do\s+not\s+claim)", ctx, flags=re.IGNORECASE):
            fail(6, f"Un-negated visible-flicker claim: '{ctx.strip()}'")
    if not re.search(r"(does\s+not\s+model|zero\s+visible|illumination\s+bias\s+stays|constant\s+DC)", tex, flags=re.IGNORECASE):
        fail(6, "Missing explicit decoupled-illumination / no-flicker-modeled statement")
    if not re.search(r"thermal\s+cycling", tex, flags=re.IGNORECASE) or not re.search(r"signaling", tex, flags=re.IGNORECASE):
        fail(6, "Missing thermal cycling and signaling motivation for flip suppression")

    # Rule 7: AR(1) tilt shape
    for pat, desc in (
        (r"0\.2404", "0.2404 analytical kurtosis"),
        (r"nearly\s+Gaussian", "nearly Gaussian"),
        (r"Laplace\s+innovations", "Laplace innovations"),
    ):
        if not re.search(pat, full_text, flags=re.IGNORECASE):
            fail(7, f"Missing required AR(1) tilt-shape disclosure: {desc}")

    # Rule 8: Serial wake-up framing
    if re.search(r"lower\s+outage\s+at\s+6\s+points", tex, flags=re.IGNORECASE):
        fail(8, "Forbidden 'lower outage at 6 points' overclaim in serial wake-up paragraph")
    if re.search(r"https?://[^\s]*4339e16|github\.com[^\s]*serial-wake", tex, flags=re.IGNORECASE):
        fail(8, "Forbidden remote URL referencing local unmerged branch 4339e16")
    for pat, desc in (
        (r"dev\s+seeds\s+200", "dev seeds 200--214 tag"),
        (r"4339e16", "commit 4339e16"),
        (r"0\.0174", "p=0.0174 single-point note"),
        (r"\+2\.16", "+2.16 pp fixed_2.5mps shift"),
    ):
        if not re.search(pat, tex, flags=re.IGNORECASE):
            fail(8, f"Missing required serial wake-up disclosure: {desc}")

    # Rule 9: Code checks & config nuances
    if re.search(r"empirical\s+discovery[^\n.]{0,60}sub[_\\]*timer|sub[_\\]*timer[^\n.]{0,60}empirical\s+discovery", tex, flags=re.IGNORECASE):
        fail(9, "Forbidden 'empirical discovery' framing for sub_timer_flips")
    for pat, desc in (
        (r"code-enforced", "code-enforced"),
        (r"smoothed[_\\]*rate", "smoothed_rate"),
        (r"inst[_\\]*sinr", "inst_sinr"),
        (r"1\.28", "HYST_HO_MARGIN=1.28"),
        (r"0\.200", "CONTROL_INTERVAL_S=0.200"),
    ):
        if not re.search(pat, full_text, flags=re.IGNORECASE):
            fail(9, f"Missing required config/code-check nuance: {desc}")

    # Rule 10: Seed separation & observability
    for tp in sorted(tables_dir.glob("*.tex")):
        t_txt = tp.read_text(encoding="utf-8")
        if re.search(r"200\s*[-–—]+\s*214", t_txt):
            fail(10, f"Dev seed range 200-214 leaked into confirmatory table {tp.name}")
    for pat, desc in (
        (r"active[_\\]*ap[_\\]*mask", "active_ap_mask observability"),
        (r"\\max\s*\(\s*T_\{?\\text\{?ho\}?\}?\s*,\s*T_\{?\\text\{?wake\}?\}?\s*\)|max\(T_ho,\s*T_wake\)", "max(T_ho, T_wake)"),
        (r"single-room", "single-room boundary"),
    ):
        if not re.search(pat, tex, flags=re.IGNORECASE):
            fail(10, f"Missing required observability/scope disclosure: {desc}")

    # Rule 11: Citations, Author & AI Disclosure
    if re.search(r"\bSingh\b", tex) and not re.search(r"Singh", bib):
        fail(11, "Reference to Singh without verified entry in refs.bib")
    if not (re.search(r"wu2019jocn", tex) and re.search(r"wu2020tcom", tex)):
        fail(11, "Missing citations to Wu & Haas (2019 JOCN and 2020 TCOM)")
    if "Samindra Herath" not in tex:
        fail(11, "Missing author block for Samindra Herath")
    if not re.search(r"generative\s+AI", tex, flags=re.IGNORECASE):
        fail(11, "Missing Generative AI Use Disclosure section")

    # Verify bib entry count (18..25) and zero duplicate keys
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib)
    if len(bib_keys) != len(set(bib_keys)):
        fail(11, "Duplicate BibTeX keys in refs.bib")
    if not (18 <= len(bib_keys) <= 25):
        fail(11, f"refs.bib entry count {len(bib_keys)} outside required [18, 25]")

    if check_pdf:
        for err in check_pdf_fonts_and_pages(pdf_path, max_pages=max_pages):
            violations.append(f"[PDF QA] {err}")

    if violations:
        print(f"LINT FAILED ({len(violations)} violations):")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"LINT PASSED: 0 violations across all 11 disclosure/overclaim rules ({len(bib_keys)} verified refs).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Lint Week 7 HLWNet manuscript for disclosures & overclaims.")
    parser.add_argument("--paper-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    sys.exit(lint_manuscript(args.paper_dir, max_pages=args.max_pages, check_pdf=not args.no_pdf))


if __name__ == "__main__":
    main()
