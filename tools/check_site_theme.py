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
    "--spot-ink",
    "--hero-bg",
    "--hero-ink",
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

EXPECTED_NAV = ["Download", "Models", "Arcane", "Learn", "GitHub"]

WCAG_AA_NORMAL = 4.5

REQUIRED_CONTRAST_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("--ink", "--paper", "body text on paper"),
    ("--ink", "--card", "card text on card"),
    ("--ink", "--surface", "surface text on surface"),
    ("--muted", "--paper", "muted text on paper"),
    ("--muted", "--card", "muted text on card"),
    ("--spot-dark", "--paper", "accent link text on paper"),
    ("--spot-dark", "--card", "accent link text on card"),
    ("--spot-dark", "--surface", "accent link text on surface"),
    ("--spot-ink", "--spot", "foreground text on --spot accent controls"),
    ("--spot-ink-muted", "--spot", "secondary text on --spot accent controls"),
    ("--hero-ink", "--hero-bg", "hero text on hero background"),
    ("--hero-btn-ink", "--hero-btn-bg", "hero button text on hero button background"),
    ("--hero-btn-hover-ink", "--hero-btn-hover-bg", "hero button hover text"),
    ("--btn-ink", "--btn-bg", "standard button text"),
    ("--thead-ink", "--thead-bg", "table header text"),
    ("--code-ink", "--code-bg", "code block text"),
)


def parse_hex_color(value: str) -> tuple[int, int, int] | None:
    s = value.strip().lower()
    if not s.startswith("#"):
        return None
    h = s[1:]
    if len(h) == 3 and all(c in "0123456789abcdef" for c in h):
        return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
    if len(h) == 6 and all(c in "0123456789abcdef" for c in h):
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return None


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    def chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float | None:
    fg = parse_hex_color(fg_hex)
    bg = parse_hex_color(bg_hex)
    if fg is None or bg is None:
        return None
    l1 = relative_luminance(fg)
    l2 = relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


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


def extract_root_block(css_fragment: str) -> str:
    m = re.search(r":root\s*\{", css_fragment)
    if not m:
        return ""
    depth = 1
    i = m.end()
    while i < len(css_fragment) and depth > 0:
        if css_fragment[i] == "{":
            depth += 1
        elif css_fragment[i] == "}":
            depth -= 1
        i += 1
    return css_fragment[m.end() : i - 1]


def parse_css_tokens(root_body: str) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for m in re.finditer(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);", root_body):
        tokens[m.group(1).strip()] = m.group(2).strip()
    return tokens


def extract_css_rules(css_nc: str) -> list[tuple[str, str]]:
    """Extract leaf (selector, declarations) CSS rules, skipping @media/@keyframes wrapper headers."""
    rules: list[tuple[str, str]] = []
    i = 0
    n = len(css_nc)
    while i < n:
        brace = css_nc.find("{", i)
        if brace < 0:
            break
        sel = css_nc[i:brace].strip()
        depth = 1
        j = brace + 1
        while j < n and depth > 0:
            if css_nc[j] == "{":
                depth += 1
            elif css_nc[j] == "}":
                depth -= 1
            j += 1
        body = css_nc[brace + 1 : j - 1]
        if sel.startswith("@"):
            if not sel.lower().startswith("@media print"):
                rules.extend(extract_css_rules(body))
        elif sel:
            rules.append((re.sub(r"\s+", " ", sel), body))
        i = j
    return rules


def check_css_pair_contrasts(
    source_label: str,
    css_nc: str,
    themes: dict[str, dict[str, str]],
    min_ratio: float = WCAG_AA_NORMAL,
) -> list[str]:
    """Audit every CSS rule declaring both color: var(--fg) and background(-color): var(--bg)."""
    errs: list[str] = []
    for sel, body in extract_css_rules(css_nc):
        if sel == ":root":
            continue
        fg_tok: str | None = None
        bg_tok: str | None = None
        for decl in body.split(";"):
            if ":" not in decl:
                continue
            prop, val = decl.split(":", 1)
            prop = prop.strip().lower()
            val = val.strip()
            if prop == "color":
                m = re.fullmatch(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*\)", val)
                if m:
                    fg_tok = m.group(1)
            elif prop in ("background", "background-color"):
                m = re.fullmatch(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*\)", val)
                if m:
                    bg_tok = m.group(1)
        if not fg_tok or not bg_tok:
            continue
        for theme_name, tokens in themes.items():
            fg_val = tokens.get(fg_tok)
            bg_val = tokens.get(bg_tok)
            if not fg_val or not bg_val:
                continue
            ratio = contrast_ratio(fg_val, bg_val)
            if ratio is not None and ratio < min_ratio:
                errs.append(
                    f"{source_label} [{theme_name}] selector {sel!r}: "
                    f"color {fg_tok} ({fg_val}) on {bg_tok} ({bg_val}) "
                    f"contrast {ratio:.3f}:1 < {min_ratio:.1f}:1 WCAG AA"
                )
    return errs


def audit_site_theme(root: Path = ROOT) -> tuple[list[str], int]:
    errors: list[str] = []

    css_path = root / "site.css"
    if not css_path.is_file():
        return [f"missing site.css at {root}"], 0
    css = css_path.read_text(encoding="utf-8")

    # Strip comments before checking braces and declarations
    css_nc = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    if css_nc.count("{") != css_nc.count("}"):
        errors.append(
            f"site.css: unbalanced braces ({{={css_nc.count('{')}, }}={css_nc.count('}')})"
        )
    if not re.search(r"color-scheme\s*:\s*light\s+dark\b", css_nc):
        errors.append("site.css: missing 'color-scheme: light dark'")

    light_root = extract_root_block(css_nc)
    light_tokens = parse_css_tokens(light_root)
    dark_block = extract_dark_block(css_nc)
    dark_tokens: dict[str, str] = dict(light_tokens)
    if not dark_block:
        errors.append("site.css: missing @media (prefers-color-scheme: dark) block")
    else:
        for tok in REQUIRED_DARK_TOKENS:
            if not re.search(rf"{re.escape(tok)}\s*:", dark_block):
                errors.append(f"site.css: dark block missing token {tok}")
        dark_tokens.update(parse_css_tokens(extract_root_block(dark_block)))

    themes = {"light": light_tokens, "dark": dark_tokens}
    for fg_tok, bg_tok, desc in REQUIRED_CONTRAST_PAIRS:
        for theme_name, tokens in themes.items():
            fg_val = tokens.get(fg_tok)
            bg_val = tokens.get(bg_tok)
            if not fg_val or not bg_val:
                errors.append(
                    f"site.css [{theme_name}]: missing token for contrast pair {fg_tok} on {bg_tok} ({desc})"
                )
                continue
            ratio = contrast_ratio(fg_val, bg_val)
            if ratio is None:
                errors.append(
                    f"site.css [{theme_name}]: non-hex contrast pair {fg_tok}={fg_val!r} on {bg_tok}={bg_val!r} ({desc})"
                )
            elif ratio < WCAG_AA_NORMAL:
                errors.append(
                    f"site.css [{theme_name}]: {desc} ({fg_tok}={fg_val} on {bg_tok}={bg_val}) "
                    f"contrast {ratio:.3f}:1 < {WCAG_AA_NORMAL:.1f}:1 WCAG AA"
                )

    errors.extend(check_css_pair_contrasts("site.css", css_nc, themes))

    html_files = sorted(
        glob.glob(str(root / "*.html"))
        + glob.glob(str(root / "learn" / "*.html"))
        + glob.glob(str(root / "models" / "*.html"))
        + glob.glob(str(root / "windows" / "*.html"))
    )
    if not html_files:
        return ["no HTML files found"], 0

    for raw_path in html_files:
        path = Path(raw_path)
        rel = path.relative_to(root).as_posix()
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
            errors.extend(check_css_pair_contrasts(rel, body_nc, themes))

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

    # Also audit standalone subpage styles (e.g. ikc/index.html) for WCAG AA pair contrast.
    for extra in sorted(glob.glob(str(root / "ikc" / "*.html"))):
        ep = Path(extra)
        rel = ep.relative_to(root).as_posix()
        etext = ep.read_text(encoding="utf-8")
        for style_body in re.findall(r"<style[^>]*>(.*?)</style>", etext, re.I | re.S):
            body_nc = re.sub(r"/\*.*?\*/", "", style_body, flags=re.S)
            errors.extend(check_css_pair_contrasts(rel, body_nc, themes))

    return errors, len(html_files)


def main() -> int:
    errors, page_count = audit_site_theme(ROOT)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"check_site_theme: FAILED ({len(errors)} error(s) across {page_count} pages)", file=sys.stderr)
        return 1

    print(f"check_site_theme: OK ({page_count} pages verified against site.css, WCAG AA >= {WCAG_AA_NORMAL:.1f}:1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
