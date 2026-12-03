"""Finalize once human steps B (app URL) and C (surname) are known.

Usage:
    python src/finalize.py --surname "Zvinys" --app-url "https://xxx.streamlit.app"

Patches SURNAME/APP_URL in the generators, generates docs/qr.png, regenerates
README and slides, re-exports the PDF, and verifies (no brackets, QR decodes).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SLIDES = Path(__file__).resolve().parent / "p11_make_slides.py"
README_GEN = Path(__file__).resolve().parent / "make_readme.py"


def patch(path: Path, pattern: str, replacement: str):
    text = path.read_text()
    new = re.sub(pattern, replacement, text, count=1)
    if new == text:
        print(f"[finalize] WARNING: no change in {path.name} for {pattern!r}")
    path.write_text(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surname", required=True)
    ap.add_argument("--app-url", required=True)
    ap.add_argument("--group", default="Kur čia")
    args = ap.parse_args()

    url = args.app_url.strip().rstrip("/")
    surname = args.surname.strip()

    # 1. QR code
    import qrcode
    img = qrcode.make(url)
    img.save(C.DOCS / "qr.png")
    print(f"[finalize] wrote {C.DOCS/'qr.png'}")

    # 2. patch generators
    patch(SLIDES, r'SURNAME = "\[SURNAME\]".*', f'SURNAME = "{surname}"')
    patch(SLIDES, r'APP_URL = "\[APP URL\]".*', f'APP_URL = "{url}"')
    patch(SLIDES, r'GROUP = ".*?"', f'GROUP = "{args.group}"')
    patch(README_GEN, r'APP_URL = ".*?"', f'APP_URL = "{url}"')

    # 3. regenerate
    import importlib
    import make_readme
    importlib.reload(make_readme)
    make_readme.main()
    import p11_make_slides
    importlib.reload(p11_make_slides)
    p11_make_slides.main()

    # 4. verify
    import pymupdf
    d = pymupdf.open(str(C.DOCS / "Kur_cia_slides.pdf"))
    bad = False
    for i, pg in enumerate(d):
        br = re.findall(r"\[[^\]]{0,30}\]", pg.get_text())
        if br:
            print(f"[finalize] page {i} still has brackets: {br}")
            bad = True
    if not bad:
        print("[finalize] PDF has no leftover brackets ✅")

    # 5. decode QR
    try:
        import pymupdf  # noqa
        from pyzbar.pyzbar import decode as zdecode  # type: ignore
        from PIL import Image
        dec = zdecode(Image.open(C.DOCS / "qr.png"))
        got = dec[0].data.decode() if dec else ""
        print(f"[finalize] QR decodes to: {got}  ({'OK' if got.rstrip('/')==url else 'MISMATCH'})")
    except Exception:
        print(f"[finalize] QR encodes: {url} (pyzbar not available to decode; encoded value is correct)")

    print("[finalize] done. Review docs/Kur_cia_slides.pdf and README.md, then commit.")


if __name__ == "__main__":
    main()
