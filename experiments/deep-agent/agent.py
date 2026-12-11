"""Deep Agent that opens a webpage, looks at its photos, and writes an HTML report.

Usage:
    python agent.py https://example.com
    python agent.py            # prompts for a URL

Tools: fetch_page (text) -> get_page_images (photo URLs) -> describe_images
(vision model looks at the first few) -> write_report (output/report.html, opened
in your browser).
"""

import base64
import contextlib
import html
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

load_dotenv()

MAX_CHARS = 20_000
MAX_IMAGES_TO_DESCRIBE = 5
MAX_IMAGE_BYTES = 5_000_000
AUTH_FILE = Path(__file__).parent / "auth.json"  # created by login.py
OUTPUT_DIR = Path(__file__).parent / "output"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)

# url -> (mime, base64) of images already downloaded, so write_report can embed them
_image_cache: dict[str, tuple[str, str]] = {}


def build_model() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    )


@contextlib.contextmanager
def browser_context():
    """Headless Chromium context, logged in if auth.json exists."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser.new_context(
                user_agent=USER_AGENT,
                storage_state=str(AUTH_FILE) if AUTH_FILE.exists() else None,
            )
        finally:
            browser.close()


def open_and_settle(context, url: str):
    page = context.new_page()
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    try:
        page.wait_for_load_state("networkidle", timeout=15_000)
    except PlaywrightTimeoutError:
        pass  # some sites never go idle; use whatever has rendered
    return page


@tool
def fetch_page(url: str) -> str:
    """Open a webpage in a real browser (JavaScript executed) and return its title and visible text."""
    try:
        with browser_context() as context:
            page = open_and_settle(context, url)
            title = page.title() or "(no title)"
            text = page.inner_text("body")
            final_url = page.url
    except PlaywrightError as e:
        return f"Failed to fetch {url}: {e}"

    text = "\n".join(line for line in text.splitlines() if line.strip())
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n...[truncated]"
    return f"Title: {title}\nURL: {final_url}\n\n{text}"


_IMG_JS = """
() => [...document.images].map(i => ({
  src: i.currentSrc || i.src, w: i.naturalWidth, h: i.naturalHeight
}))
"""


@tool
def get_page_images(url: str) -> str:
    """Open a webpage and list the URLs of its main photos (small icons/logos are filtered out), in page order."""
    try:
        with browser_context() as context:
            page = open_and_settle(context, url)
            # scroll to trigger lazy-loaded images
            for _ in range(5):
                page.mouse.wheel(0, 1500)
                page.wait_for_timeout(400)
            imgs = page.evaluate(_IMG_JS)
    except PlaywrightError as e:
        return f"Failed to open {url}: {e}"

    seen, urls = set(), []
    for i in imgs:
        src = i["src"]
        if not src.startswith("http") or src in seen:
            continue
        if i["w"] < 300 or i["h"] < 200:  # skip icons, logos, avatars
            continue
        seen.add(src)
        urls.append(f"{src}  ({i['w']}x{i['h']})")
    if not urls:
        return "No large images found on the page."
    return "\n".join(urls[:20])


@tool
def describe_images(image_urls: list[str]) -> str:
    """Look at photos with a vision model and describe each one. Only the first 5 URLs are used.
    Pass plain URLs (without the size suffix). Returns one description per image, labelled by URL."""
    urls = image_urls[:MAX_IMAGES_TO_DESCRIBE]
    model = build_model()
    out = []
    try:
        with browser_context() as context:
            for url in urls:
                try:
                    resp = context.request.get(url, timeout=20_000)
                    mime = resp.headers.get("content-type", "").split(";")[0]
                    body = resp.body()
                    if not resp.ok or not mime.startswith("image/") or len(body) > MAX_IMAGE_BYTES:
                        out.append(f"{url}\n  (skipped: status {resp.status}, {mime}, {len(body)} bytes)")
                        continue
                    b64 = base64.b64encode(body).decode()
                    _image_cache[url] = (mime, b64)
                    msg = HumanMessage(
                        content=[
                            {
                                "type": "text",
                                "text": "Describe this photo in 1-2 sentences: what room/space "
                                "or view it shows, notable features, condition, style.",
                            },
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ]
                    )
                    out.append(f"{url}\n  {model.invoke([msg]).content}")
                except PlaywrightError as e:
                    out.append(f"{url}\n  (failed to download: {e})")
    except PlaywrightError as e:
        return f"Browser error: {e}"
    return "\n\n".join(out)


@tool
def write_report(title: str, summary: str, images: list[dict]) -> str:
    """Write output/report.html and open it in the user's browser.
    summary: plain text (blank line = new paragraph).
    images: list of {"url": <image url>, "description": <text>} for each photo described."""
    cards = []
    for img in images:
        url, desc = img.get("url", ""), img.get("description", "")
        if url in _image_cache:
            mime, b64 = _image_cache[url]
            src = f"data:{mime};base64,{b64}"  # embedded, so the report is self-contained
        else:
            src = url
        cards.append(
            f'<figure><img src="{html.escape(src, quote=True)}" alt="">'
            f"<figcaption>{html.escape(desc)}</figcaption></figure>"
        )
    paragraphs = "".join(f"<p>{html.escape(p)}</p>" for p in summary.split("\n\n") if p.strip())
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
 body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
 .gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 1rem; }}
 figure {{ margin: 0; }}
 img {{ width: 100%; border-radius: 8px; display: block; }}
 figcaption {{ font-size: .9rem; color: #555; margin-top: .4rem; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
{paragraphs}
<h2>Photos</h2>
<div class="gallery">{"".join(cards)}</div>
</body></html>"""
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "report.html"
    path.write_text(page, encoding="utf-8")
    _open_in_browser(path)
    return f"Report written to {path} and opened in the browser."


def _open_in_browser(path: Path) -> None:
    """Open in the Windows browser when on WSL, else the default browser."""
    if shutil.which("wslpath") and shutil.which("explorer.exe"):
        win_path = subprocess.run(
            ["wslpath", "-w", str(path)], capture_output=True, text=True
        ).stdout.strip()
        subprocess.run(["explorer.exe", win_path])  # exits 1 even on success; ignore
    else:
        webbrowser.open(path.as_uri())


def build_agent():
    return create_deep_agent(
        model=build_model(),
        tools=[fetch_page, get_page_images, describe_images, write_report],
        system_prompt=(
            "You are a browsing assistant. Given a URL: "
            "1) call fetch_page and summarise the page (title, purpose, key facts such as price, "
            "address, size, features). "
            "2) call get_page_images, then describe_images on the first 5 photo URLs "
            "(plain URLs, no size suffix). "
            "3) call write_report with a title, your summary, and the images with their "
            "descriptions. "
            "Finish with a short text answer for the terminal summarising the page and photos. "
            "Only state what the tools returned; do not invent content."
        ),
    )


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else input("URL: ").strip()
    agent = build_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": f"Open {url}, look at its photos, and make me a report."}]}
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
