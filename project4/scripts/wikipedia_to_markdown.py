import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "WikipediaMarkdownImporter/1.0"


def fetch_article(url: str) -> tuple[str, str]:
    parsed_url = urlsplit(url)
    hostname = parsed_url.hostname or ""
    if parsed_url.scheme not in {"http", "https"} or not hostname.endswith(".wikipedia.org") or not parsed_url.path.startswith("/wiki/"):
        raise ValueError(f"Expected a Wikipedia article URL, got: {url}")

    title = unquote(parsed_url.path.removeprefix("/wiki/"))
    endpoint = f"https://{hostname}/w/api.php?{
        urlencode(
            {
                'action': 'query',
                'prop': 'extracts',
                'explaintext': 1,
                'redirects': 1,
                'format': 'json',
                'formatversion': 2,
                'titles': title,
            }
        )
    }"
    request = Request(endpoint, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=30) as response:
            # Check for rate limiting headers and handle them if necessary
            print(response.status)
            data = json.loads(response.read())
    except HTTPError as error:
        if error.code == 429:
            retry_after = error.headers.get("Retry-After")
            if retry_after:
                wait_time = int(retry_after)
                print(f"Rate limited by Wikipedia API. Retrying after {wait_time} seconds...")
                time.sleep(wait_time)
                return fetch_article(url)  # Retry the request
            else:
                raise RuntimeError("Rate limited by Wikipedia API, but no Retry-After header found.")
        else:
            raise RuntimeError(f"HTTP error {error.code} while fetching Wikipedia page: {url}") from error
    except URLError as error:
        raise RuntimeError(f"Could not fetch Wikipedia page: {url}") from error

    if "error" in data:
        raise RuntimeError(f"Wikipedia API error for {url}: {data['error']}")
    pages = data.get("query", {}).get("pages", [])
    if not pages or "missing" in pages[0]:
        raise ValueError(f"Wikipedia page not found: {url}")

    page = pages[0]
    return page["title"], page.get("extract", "").strip()


def slugify(title: str) -> str:
    return re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")


def convert_links(input_file: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created_files = []
    files = os.listdir(output_dir)
    for line in input_file.read_text(encoding="utf-8").splitlines():
        page_slug = line.strip().split("/")[-1]
        # decode URL-encoded characters in the slug
        page_slug = unquote(page_slug)
        # replace _ with space for better readability
        page_slug = page_slug.replace("_", " ")

        out_file = output_dir / f"{slugify(page_slug)}.md"
        if out_file.name in files:
            print(f"Skipping {out_file} as it already exists.")
            continue

        url = line.strip()
        if not url:
            continue

        title, text = fetch_article(url)

        out_file.write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
        created_files.append(out_file)
        print(f"Saved {out_file}")
        time.sleep(0.1)
    return created_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the main text of Wikipedia pages as Markdown files.")
    parser.add_argument("links_file", type=Path, help="Text file with one Wikipedia URL per line")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "documents",
        help="Directory for generated Markdown files (default: documents/)",
    )
    args = parser.parse_args()
    convert_links(args.links_file, args.output_dir)


if __name__ == "__main__":
    main()
