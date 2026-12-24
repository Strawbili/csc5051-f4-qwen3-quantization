"""Fetch the exact essay URL list from NVIDIA's RULER checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
import html2text


def convert_page(data):
    page = data.decode("unicode_escape", "replace")
    font = BeautifulSoup(page, "html.parser").find("font")
    if font is None:
        raise ValueError("Missing essay content")
    parser = html2text.HTML2Text()
    parser.ignore_images = True
    parser.ignore_tables = True
    parser.escape_all = True
    parser.reference_links = False
    parser.mark_code = False
    return parser.handle(str(font))


def download(url, github_essays):
    name = urlparse(url).path.rsplit("/", 1)[-1]
    webpage = name.endswith(".html")
    canonical = url.replace("http://www.paulgraham.com/", "https://www.paulgraham.com/", 1)
    canonical = canonical.replace(
        "https://github.com/gkamradt/LLMTest_NeedleInAHaystack/raw/main/",
        "https://raw.githubusercontent.com/gkamradt/LLMTest_NeedleInAHaystack/main/",
    )
    if github_essays is not None and not webpage and (github_essays / name).is_file():
        return 0, name, (github_essays / name).read_text(encoding="utf8")
    for attempt in range(2):
        try:
            request = Request(canonical, headers={"User-Agent": "RULER-Research-Evaluation"})
            with urlopen(request, timeout=12) as response:
                data = response.read()
            if webpage:
                return 1, name.removesuffix(".html") + ".txt", convert_page(data)
            return 0, name, data.decode("utf8")
        except (OSError, ValueError) as exc:
            if attempt == 1:
                return None, url, str(exc)
            time.sleep(0.5)
    raise AssertionError("Unreachable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--github-essays", type=Path)
    args = parser.parse_args()
    names = args.corpus_dir / "PaulGrahamEssays_URLs.txt"
    urls = [line.strip() for line in names.read_text().splitlines() if line.strip()]
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(lambda url: download(url, args.github_essays), urls))
    succeeded = {(kind, name): text for kind, name, text in results if kind is not None}
    failed = [{"url": name, "reason": reason} for kind, name, reason in results if kind is None]
    # Match NVIDIA's concatenation order: GitHub texts first, then web pages,
    # with sorted filenames within each source.
    corpus = "".join(text for _, text in sorted(succeeded.items()))
    manifest = {
        "url_list_sha256": sha256(names.read_bytes()).hexdigest(), "requested": len(urls),
        "repo_files": sum(kind == 0 for kind, _ in succeeded),
        "html_files": sum(kind == 1 for kind, _ in succeeded),
        "failed": failed, "corpus_text_sha256": sha256(corpus.encode()).hexdigest(),
    }
    (args.corpus_dir / "corpus_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if len(corpus) < 300000 or not any(kind == 1 for kind, _ in succeeded):
        raise RuntimeError(f"Essay corpus is incomplete: {manifest}")
    (args.corpus_dir / "PaulGrahamEssays.json").write_text(json.dumps({"text": corpus}))
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
