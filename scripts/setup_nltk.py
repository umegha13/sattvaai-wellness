"""Download the NLTK data BM25 needs (tokenizer + English stopwords) into data/nltk_data.

    uv run python -m scripts.setup_nltk

We fetch the zip files directly rather than via ``nltk.download``: NLTK >= 3.10 has an
SSRF guard that refuses hosts resolving to private/CGNAT IPs, which is what
raw.githubusercontent.com resolves to on many corporate VPNs (e.g. 100.64.x.x).
"""
import io
import urllib.request
import zipfile

import nltk

from app.config import DATA_DIR

BASE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages"
PACKAGES = {  # resource -> (nltk subdir, lookup path used to verify)
    "punkt_tab": ("tokenizers", "tokenizers/punkt_tab/english"),
    "stopwords": ("corpora", "corpora/stopwords/english"),
}

target = DATA_DIR / "nltk_data"
nltk.data.path.insert(0, str(target))

for name, (subdir, lookup) in PACKAGES.items():
    try:
        nltk.data.find(lookup)
        print(f"{name}: already present")
        continue
    except LookupError:
        pass
    url = f"{BASE}/{subdir}/{name}.zip"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        dest = target / subdir
        dest.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
        nltk.data.find(lookup)
        print(f"{name}: ok -> {dest}")
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: FAILED ({exc}). Download {url} manually and unzip into {target / subdir}")
