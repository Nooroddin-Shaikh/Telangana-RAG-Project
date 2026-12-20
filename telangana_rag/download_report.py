from pathlib import Path
from urllib.request import Request, urlopen

URL = ("https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/"
       "main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf")
DEST = Path("data/Invest Telangana Global Summit 2026 Report.pdf")

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=45) as response:
            content_type = response.headers.get("Content-Type", "")
            data = response.read()
        if not data.startswith(b"%PDF"):
            raise ValueError(f"Downloaded content is not a PDF (Content-Type: {content_type}).")
        DEST.write_bytes(data)
        print(f"Saved PDF to: {DEST.resolve()} ({len(data):,} bytes)")
    except Exception as exc:
        raise SystemExit(f"Download failed: {exc}") from exc

if __name__ == "__main__":
    main()
