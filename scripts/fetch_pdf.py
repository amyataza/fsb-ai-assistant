"""Download the FSB report into data/ (gitignored; never commit the PDF)."""
from pathlib import Path

import httpx

URL = "https://www.fsb.org/uploads/P151026-1.pdf"
DEST = Path(__file__).resolve().parent.parent / "data" / "fsb_sound_practices.pdf"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 0:
        print(f"already present: {DEST}")
        return
    r = httpx.get(URL, follow_redirects=True, timeout=60)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise SystemExit("download is not a PDF")
    DEST.write_bytes(r.content)
    print(f"saved {len(r.content)} bytes to {DEST}")


if __name__ == "__main__":
    main()
