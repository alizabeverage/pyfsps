"""
Regenerate the "Lever & parameter reference" section of README.md from the
single source of truth, pyfsps/reference.py (the REFERENCE string).

    python tools/sync_reference.py          # write
    python tools/sync_reference.py --check  # verify in sync (exit 1 if not)

The README block lives between the marker comments below; everything between
them is overwritten, so do not hand-edit it — edit pyfsps/reference.py instead.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pyfsps.reference import REFERENCE

README = os.path.join(ROOT, "README.md")
BEGIN = "<!-- LEVER-TABLE:BEGIN (generated from pyfsps/reference.py — do not edit here) -->"
END   = "<!-- LEVER-TABLE:END -->"

block = f"{BEGIN}\n\n{REFERENCE.strip()}\n\n{END}"

text = open(README).read()
if BEGIN not in text or END not in text:
    sys.exit(f"markers not found in {README}; add:\n{BEGIN}\n{END}")

pre = text[: text.index(BEGIN)]
post = text[text.index(END) + len(END):]
new = pre + block + post

if "--check" in sys.argv:
    sys.exit(0 if new == text else
             "README lever table is OUT OF SYNC with pyfsps/reference.py; "
             "run `python tools/sync_reference.py`.")

if new != text:
    open(README, "w").write(new)
    print("README lever table regenerated from pyfsps/reference.py.")
else:
    print("README already in sync.")
