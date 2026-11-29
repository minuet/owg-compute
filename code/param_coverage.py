"""Audit aid (CLAUDE.md rule 2/2b): list the numeric literals of the given code files and flag those with no visible
derivation, i.e. neither a reference on the same line (PARAM_AUDIT, E-xxxx-xx, a citation) nor a mention of the line's
constant name in docs/PARAM_AUDIT.md. A flag means "check by hand", not "unregistered": the docs may register a number
by value or in prose. Trivial integers 0 and 1 (indices, identities) are skipped; everything else is listed.
Usage: python -I param_coverage.py <file> [<file> ...]"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = open(os.path.join(HERE, "..", "docs", "PARAM_AUDIT.md")).read()
NUM = re.compile(r"(?<![\w.])(\d+\.?\d*(?:[eE][-+]?\d+)?)(?![\w.])")
REF = re.compile(r"PARAM_AUDIT|E-1\d{3}-\d\d|\b(19|20)\d\d\b|Table|Fig\.|Eq\.|et al|technical")
TRIVIAL = {"0", "1", "0.0", "1.0"}


def scan(path):
    out, doc = [], False
    for i, line in enumerate(open(path, errors="replace"), 1):
        s = line.strip()
        if s.count('"""') == 1:
            doc = not doc
            continue
        if doc or s.startswith(("#", "//", "import", "from")) or '"""' in s:
            continue
        code = re.sub(r"(#|//).*", "", re.sub(r"(['\"]).*?\1", "", line))
        nums = [n for n in NUM.findall(code) if n not in TRIVIAL]
        if not nums or REF.search(line):
            continue
        name = re.match(r"\s*([A-Z_][A-Z0-9_]{2,})\s*=", line)
        if name and name.group(1) in AUDIT:
            continue
        out.append((i, nums, s[:110]))
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        hits = scan(p)
        print(f"== {p}: {len(hits)} lines to check")
        for i, nums, s in hits:
            print(f"  {i:4d} {','.join(nums):20s} {s}")
