#!/usr/bin/env python3
"""Validate unified stylesheet and automatic dark/light mode across neural.download."""
from __future__ import annotations

import glob
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DARK_TOKENS = (
    "--paper",
    "--surface",
    "--card",
    "--ink",
    "--muted",
    "--line",
    "--spot",
    "--spot-dark",
    "--hero-bg",
    "--hero-btn-bg",
    "--hero-btn-ink",
    "--btn-bg",
    "--btn-ink",
    "--thead-bg",
    "--thead-ink",
    "--code-bg",
    "--code-ink",
)

FORBIDDEN_STYLE_PATTERNS = (
    (r"#fff\b", "#fff"),
    (r"#ffffff\b", "#ffffff"),
    (r"(?<![-\w])white(?![-\w])", "white"),
    (r"#f6f1e5\b", "#f6f1e5"),
    (r"#faf7ef\b", "#faf7ef"),
    (r"#faf8f3\b", "#faf8f3"),
    (r"#fffdf8\b", "#fffdf8"),
    (r"#edf4ff\b", "#edf4ff"),
    (r"#eef4ff\b", "#eef4ff"),
    (r"#e7efff\b", "#e7efff"),
    (r"#ebe5d6\b", "#ebe5d6"),
    (r"#14120e\b", "#14120e"),
    (r"#0f62e8\b", "#0f62e8"),
    (r"#1056cc\b", "#1056cc"),
    (r"#083f9d\b", "#083f9d"),
    (r"#a12820\b", "#a12820"),
    (r"#8b3b14\b", "#8b3b14"),
    (r"#116236\b", "#116236"),
    (r"#d4cfc3\b", "#d4cfc3"),
    (r"#c7c0b2\b", "#c7c0b2"),
    (r"rgba\(\s*20\s*,\s*18\s*,\s*14", "rgba(20,18,14,...)"),
    (r"#565550\b", "#565550"),
    (r"#777168\b", "#777168"),
    (r"#595650\b", "#595650"),
    (r"#aea99e\b", "#aea99e"),
)

EXPECTED_NAV = ["Download", "Models", "Engines", "Learn", "GitHub"]


def extract_dark_block(css: str) -> str:
    m = re.search(r"@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)\s*\{", css)
    if not m:
        return ""
    depth = 1
    i = m.end()
    while i < len(css) and depth > 0:
        if css[i] == "{":
            depth += 1
        elif css[i] == "}":
            depth -= 1
        i += 1
    return css[m.end() : i - 1]


def main() -> int:
    errors: list[str] = []

    css_path = ROOT / "site.css"
    if not css_path.is_file():
        print("ERROR: missing site.css at repo root", file=sys.stderr)
        return 1
    css = css_path.read_text(encoding="utf-8")

    # Strip comments before checking braces and declarations
    css_nc = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    if css_nc.count("{") != css_nc.count("}"):
        errors.append(
            f"site.css: unbalanced braces ({{={css_nc.count('{')}, }}={css_nc.count('}')})"
        )
    if not re.search(r"color-scheme\s*:\s*light\s+dark\b", css_nc):
        errors.append("site.css: missing 'color-scheme: light dark'")

    dark_block = extract_dark_block(css_nc)
    if not dark_block:
        errors.append("site.css: missing @media (prefers-color-scheme: dark) block")
    else:
        for tok in REQUIRED_DARK_TOKENS:
            if not re.search(rf"{re.escape(tok)}\s*:", dark_block):
                errors.append(f"site.css: dark block missing token {tok}")

    html_files = sorted(
        glob.glob(str(ROOT / "*.html"))
        + glob.glob(str(ROOT / "learn" / "*.html"))
        + glob.glob(str(ROOT / "models" / "*.html"))
        + glob.glob(str(ROOT / "windows" / "*.html"))
    )
    if not html_files:
        print("ERROR: no HTML files found", file=sys.stderr)
        return 1

    for raw_path in html_files:
        path = Path(raw_path)
        rel = path.relative_to(ROOT).as_posix()
        depth = len(Path(rel).parts) - 1
        expected_href = ("../" * depth) + "site.css"
        text = path.read_text(encoding="utf-8")

        links = re.findall(
            r'<link\b[^>]*\brel=["\']stylesheet["\'][^>]*>', text, re.I
        )
        hrefs = []
        for tag in links:
            hm = re.search(r'\bhref=["\']([^"\']+)["\']', tag, re.I)
            if hm:
                hrefs.append(hm.group(1))
        if hrefs != [expected_href]:
            errors.append(
                f"{rel}: expected stylesheet [{expected_href!r}], got {hrefs!r}"
            )

        if not re.search(
            r'<meta\s+name=["\']color-scheme["\']\s+content=["\']light dark["\']\s*/?>',
            text,
            re.I,
        ):
            errors.append(f"{rel}: missing <meta name=\"color-scheme\" content=\"light dark\">")

        if not re.search(
            r'<meta\s+name=["\']theme-color["\'][^>]*media=["\']\(prefers-color-scheme:\s*light\)["\']',
            text,
            re.I,
        ):
            errors.append(f"{rel}: missing light prefers-color-scheme theme-color meta")

        if not re.search(
            r'<meta\s+name=["\']theme-color["\'][^>]*media=["\']\(prefers-color-scheme:\s*dark\)["\']',
            text,
            re.I,
        ):
            errors.append(f"{rel}: missing dark prefers-color-scheme theme-color meta")

        for style_body in re.findall(r"<style[^>]*>(.*?)</style>", text, re.I | re.S):
            body_nc = re.sub(r"/\*.*?\*/", "", style_body, flags=re.S)
            if re.search(r":root\b", body_nc):
                errors.append(f"{rel}: inline <style> defines :root (move tokens to site.css)")
            if "Core navigation and benchmark gallery" in style_body:
                errors.append(f"{rel}: inline <style> contains duplicated core nav/gallery block")
            for pattern, label in FORBIDDEN_STYLE_PATTERNS:
                if re.search(pattern, body_nc, re.I):
                    errors.append(f"{rel}: inline <style> contains hardcoded color {label}")

        nav_match = re.search(
            r'<nav\s+aria-label=["\']Primary["\'][^>]*>(.*?)</nav>', text, re.I | re.S
        )
        if not nav_match:
            errors.append(f"{rel}: missing <nav aria-label=\"Primary\">")
        else:
            nav_links = [
                " ".join(x.split())
                for x in re.findall(r"<a\b[^>]*>(.*?)</a>", nav_match.group(1), re.I | re.S)
            ]
            if nav_links != EXPECTED_NAV:
                errors.append(f"{rel}: primary nav mismatch: {nav_links!r} != {EXPECTED_NAV!r}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"check_site_theme: FAILED ({len(errors)} error(s) across {len(html_files)} pages)", file=sys.stderr)
        return 1

    print(f"check_site_theme: OK ({len(html_files)} pages verified against site.css)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
