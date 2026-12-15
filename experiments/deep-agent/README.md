# deep-agent

Minimal LangChain Deep Agent that opens a webpage in a real browser, looks at its photos, and writes an HTML report.

## What it does

Given a URL, the agent runs these tools (all in `agent.py`):

1. `fetch_page`: headless Chromium via Playwright, so JavaScript-rendered pages work. Returns title + visible text (truncated to 20k chars).
2. `get_page_images`: scrolls the page to trigger lazy loading and lists the main photo URLs (skips anything under 300x200, e.g. icons and logos).
3. `describe_images`: downloads the first 5 photos (using the logged-in session) and has the Azure vision model describe each one. The model must accept images (e.g. `gpt-4o`).
4. `write_report`: writes `output/report.html` (summary + photo gallery with captions, images embedded so the file is self-contained) and opens it in your browser. On WSL it opens in the Windows browser via `explorer.exe`.

The terminal also gets a short text summary. `login.py` saves a logged-in session to `auth.json`, which all the browser tools reuse automatically (anonymous if the file is missing).

## Setup

```bash
uv sync
uv run playwright install chromium
# fill in .env with your Azure OpenAI values
```

## Run

```bash
uv run python agent.py https://example.com
```

The report lands in `output/report.html` (git-ignored).

## Fetching pages that need a login

```bash
uv run python login.py https://housesigma.com   # log in in the window, then press Enter
uv run python agent.py <listing-url>            # now runs logged in
```

- `auth.json` holds live session cookies: it is git-ignored and written with mode `0600`. Don't share it.
- When the session expires the agent will see the logged-out view; just rerun `login.py`.

### Troubleshooting login (WSL2)

- **Window shows but is unclickable:** `login.py` launches Chromium with `--ozone-platform=x11 --disable-gpu` (WSLg workaround). If it still misbehaves, try `wsl --shutdown`.
- **Login buttons do nothing but other buttons work:** the site is detecting automation. `login.py` passes `--disable-blink-features=AutomationControlled` and drops `--enable-automation`; this fixed HouseSigma. Social logins (Google etc.) may still refuse automated browsers, so prefer email/password.

## Interactive agent: operating page filters

`interactive_agent.py` drives ONE persistent, visible browser (observe -> act loop) so the agent can use filters that don't change the URL.

```bash
uv run python interactive_agent.py                      # default task (price/beds/type/garage on HouseSigma map)
uv run python interactive_agent.py "your task here"
HEADLESS=1 uv run python interactive_agent.py           # no window
```

Tools: `goto` (housesigma.com only), `snapshot` (visible interactive elements as refs like `[e12]`, incl. custom `div` widgets and draggable knobs), `click`, `type_text`, `select_option`, `press_key`, `scroll`, `drag`, `set_slider` (closed-loop: sets a range-slider knob to an exact value by reading the label), `where`, `page_text`, `look` (screenshot -> vision model).

Design notes:
- Guide pop-ups (e.g. "New filters!" with a "Got it" button) are dismissed automatically before every browser tool (`dismiss_popups_now` inside the `serial` wrapper); `dismiss_popups` is also exposed as a tool. Only an exact-match allowlist of buttons is clicked (`DISMISS_TEXTS`: Got it, No thanks, Not now, Maybe later, Dismiss, Skip...), so a generic "Close"/"OK" is never clicked by accident. To handle a new pop-up, add its button text there.
- All browser tools run one at a time behind a lock (the model sometimes emits parallel calls, and there is only one page).
- `click`/`drag` report which on-page text changed, which is how the agent sees filter labels update.
- Guardrails: domain allowlist, and `click` refuses contact/submit/book/pay/logout-type buttons.
- Uses `auth.json` from `login.py` if present.

Status: price slider works reliably. Multi-select property type (Detached + Semi-Detached) and the "More" panel (bedrooms, garage) are not reliable yet, and the agent's final self-check has overclaimed at times, so verify its report against the browser window.

## Limitations

- The agent picks the first 5 large images in page order, which on a listing may include ads or map tiles. Tighten the filter in `get_page_images` if it grabs the wrong ones.
- Only the first 5 photos are described (`MAX_IMAGES_TO_DESCRIBE` in `agent.py`).

## Future direction: talking to the agent

Goal: have the agent talk about the listing, and eventually hold a voice conversation.

**Prerequisite (all options):** the agent is one-shot today. For follow-ups ("how big is the kitchen?") it needs a checkpointer (`MemorySaver`) with a `thread_id`, a chat loop instead of a single `invoke`, and the photo cache kept across turns.

| Approach | What to add | Tradeoff |
|---|---|---|
| **A. Speak only** | Text-to-speech (Azure OpenAI `tts` deployment, or Azure AI Speech) | Smallest change: answers are spoken, you still type. |
| **B. Voice conversation, chained** | Speech-to-text (`whisper` / `gpt-4o-transcribe`) -> existing Deep Agent -> text-to-speech | Agent unchanged; ~2-4s delay per turn; easy to debug. |
| **C. Speech-to-speech** | Azure OpenAI Realtime model (`gpt-4o-realtime`) over WebSocket/WebRTC | Fast, natural, interruptible, but the Realtime model becomes the front model and the Deep Agent becomes a tool it calls. Bigger redesign. |

**Planned path:** build A with multi-turn memory, then add push-to-talk speech-to-text to make it B. Only go to C if natural, interruptible conversation matters more than keeping the current agent.

**WSL2 notes:** WSLg usually passes speaker/mic through but can be flaky. For output, playing an mp3 via `explorer.exe` (as the report does) is the safe fallback. For input, use push-to-talk in the terminal (Enter, speak, Enter), or a small browser page for more reliable mic access.

**Open questions:** which extra Azure deployments exist besides the chat model (TTS, speech-to-text), and whether input should be typed or spoken.
