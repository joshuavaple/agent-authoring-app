"""Interactive Deep Agent: drives a visible browser to operate page filters.

Observe -> act loop over ONE persistent browser page:
    snapshot() lists the clickable/typeable elements with refs like [e12]
    click(ref) / type_text(ref, text) / select_option(ref, label) / press_key / scroll
    page_text() reads results, look(question) asks the vision model about a screenshot

Usage:
    uv run python interactive_agent.py
    uv run python interactive_agent.py "Set price $600K - $800K, 2+ bedrooms, ..."
    HEADLESS=1 uv run python interactive_agent.py     # no visible window
"""

import asyncio
import base64
import functools
import math
import os
import re
import sys
from urllib.parse import urlparse

from deepagents import create_deep_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from agent import AUTH_FILE, MAX_CHARS, USER_AGENT, build_model

START_URL = (
    "https://housesigma.com/on/map/?status=for-sale&lat=43.5893512&lon=-79.6547949&zoom=12.2"
)
DEFAULT_TASK = "Set the following filters and sliders:" \
"Price: $600K - $800K, " \
"Property type: Detached, Semi-Detatched, Freehold Townhouse, Condo Townhouse," \
"More: 2, 3, 4, 5+ bedrooms; 2+, 3+, 4+, 5+ bathrooms; 1+, 2+ garage/covered parking; Basement: Finished, Separate Entrance, Walk-out"
ALLOWED_DOMAIN = "housesigma.com"
# the agent may not click anything that looks like it contacts someone or changes the account
BLOCKED_CLICK = re.compile(
    r"contact|inquir|enquir|send|submit|book|request|buy|pay|log ?out|sign ?out|delete|unsubscribe",
    re.I,
)
SNAPSHOT_LIMIT = 150

SYSTEM_PROMPT = f"""You operate a real browser on housesigma.com to carry out the user's task.
Work in a loop: snapshot() -> act (click / type_text / select_option / press_key / scroll) -> snapshot() to verify.
Rules:
- Call ONE tool at a time and wait for its result; never issue several browser calls in parallel (they share one page and interfere).
- Guide pop-ups ('Got it' etc.) are dismissed automatically before each tool; if a result starts with [Auto-dismissed pop-up ...], re-snapshot.
- Refs like e12 are only valid for the latest snapshot; re-snapshot after every action that changes the page.
- Start with goto('{START_URL}') unless already there.
- Filters live in panels/dropdowns: open the panel first, then pick values. Close popups/cookie banners if they block you.
- Range sliders (e.g. price): snapshot lists the two knobs as 'drag-handle ... draggable@x,y'. Use set_slider(ref, '$600K') per knob
  (it finds the exact value itself); check the label it returns. Fall back to the manual method below only if it fails. Manual: use where('$450K') to find tick-label
  x-positions, drag(ref, to_x) to move a knob, and read the 'Text that appeared/changed' line to see the new value. The scale is
  usually non-linear and snaps to steps: interpolate between ticks, then nudge with small drags until the label shows the wanted value.
  A knob can't cross the other; set the one that moves away first. Press Apply/Done in the panel afterwards.
- After setting filters, snapshot again and CHECK each requested filter is actually applied (look() helps for sliders/maps). Fix any that are not.
- Slider knobs snap to steps. If a drag lands on the wrong value, nudge with small drags (2-6 px) and re-read the value label.
- Multi-select filters (property type etc.): after clicking options, re-read the filter bar / panel and confirm EVERY requested option
  shows as selected (check 'checked', 'active-class' or the bar label) - selecting one option may deselect another.
- The filter bar text is ground truth for what is selected: a bar reading just 'Detached' means Semi-Detached is NOT selected. Bedrooms,
  garage and similar extras are in the 'More' panel: open it, set them, and apply/save.
- VERIFY BEFORE REPORTING: re-read the filter bar and compare it, item by item, with the task. Never say a filter is applied unless you saw
  it in the UI. The headline total (e.g. 'There are N listings in ON') may be stale/unfiltered; only trust a count that changed.
  Check each listing you report against the filters (price range, beds, garage, type) and flag any that violate them.
- Read the results with page_text(). Report: for each requested filter, 'applied' or 'NOT applied / unsure' with evidence; then the top 5 listings (price, address, beds/baths/garage).
- If stuck after several tries on one control, say what you tried and stop; do not loop forever.
- Never contact agents, submit forms or change account settings. Only state what you observed."""

# ---------------------------------------------------------------- browser session


class Session:
    """One browser + page shared by every tool call, created lazily."""

    def __init__(self):
        self._pw = self._browser = self.page = None

    async def get_page(self):
        if self.page is None:
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(
                headless=bool(os.environ.get("HEADLESS")),
                # WSLg + automation-detection workarounds (see login.py)
                args=[
                    "--ozone-platform=x11",
                    "--disable-gpu",
                    "--disable-blink-features=AutomationControlled",
                ],
                ignore_default_args=["--enable-automation"],
            )
            context = await self._browser.new_context(
                user_agent=USER_AGENT,
                no_viewport=not os.environ.get("HEADLESS"),
                storage_state=str(AUTH_FILE) if AUTH_FILE.exists() else None,
            )
            self.page = await context.new_page()
        return self.page

    async def close(self):
        if self._browser:
            await self._browser.close()
            await self._pw.stop()
            self.page = None


session = Session()
_lock = asyncio.Lock()


# Buttons that only dismiss a guide/tooltip/promo. Deliberately an exact-match allowlist: generic
# "Close"/"OK"/"Accept" could close a panel the agent opened or confirm something, so they are NOT here.
DISMISS_TEXTS = re.compile(
    r"^(got it!?|no,? thanks|not now|maybe later|dismiss|skip|skip tour|remind me later)$", re.I
)

_MARK_DISMISS_JS = """
(src) => {
  const re = new RegExp(src, 'i');
  document.querySelectorAll('[data-popup-dismiss]').forEach(e => e.removeAttribute('data-popup-dismiss'));
  const found = [];
  for (const el of document.querySelectorAll('button, [role=button], a, div, span')) {
    const text = (el.innerText || '').trim();
    if (!re.test(text)) continue;
    if ([...el.children].some(c => (c.innerText || '').trim() === text)) continue;  // innermost match only
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    if (r.width < 4 || r.height < 4 || s.visibility === 'hidden' || s.display === 'none') continue;
    // describe the popup: first ancestor with more text than the button itself
    let p = el.parentElement, ctx = '';
    for (let i = 0; i < 4 && p; i++, p = p.parentElement) {
      const t = (p.innerText || '').replace(/\\s+/g, ' ').trim();
      if (t.length > text.length + 3) { ctx = t.slice(0, 80); break; }
    }
    el.setAttribute('data-popup-dismiss', '1');
    found.push([text, ctx]);
  }
  return found;
}
"""


async def dismiss_popups_now(page, max_rounds: int = 3) -> list[str]:
    """Click any 'Got it'-style button for guide pop-ups. Repeats (pop-ups can chain). Returns what was dismissed."""
    dismissed: list[str] = []
    for _ in range(max_rounds):
        try:
            found = await page.evaluate(_MARK_DISMISS_JS, DISMISS_TEXTS.pattern)
        except PlaywrightError:
            break  # page is navigating; try again on the next tool call
        if not found:
            break
        clicked = False
        for el in await page.locator("[data-popup-dismiss]").all():
            try:
                await el.click(timeout=2_000)
                clicked = True
            except PlaywrightError:
                pass  # covered or already gone
        for text, ctx in found:
            dismissed.append(f"'{text}'" + (f" ({ctx})" if ctx else ""))
        if not clicked:
            break
        await page.wait_for_timeout(400)
    return dismissed


def serial(fn):
    """Run browser tools one at a time (the model may emit parallel calls, but there is one page),
    and dismiss guide pop-ups first so they don't cover the elements the tool is about to use."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        async with _lock:
            note = ""
            if session.page is not None and fn.__name__ not in ("goto", "dismiss_popups"):
                gone = await dismiss_popups_now(session.page)
                if gone:
                    note = f"[Auto-dismissed pop-up: {'; '.join(gone)}. Refs from earlier snapshots may be stale.]\n"
            return note + await fn(*args, **kwargs)

    return wrapper


async def settle(page, ms: int = 800):
    """Give the SPA a moment to react after an action."""
    await page.wait_for_timeout(ms)
    try:
        await page.wait_for_load_state("networkidle", timeout=3_000)
    except PlaywrightError:
        pass


def target(page, ref: str):
    return page.locator(f'[data-ref="{ref}"]').first



async def body_lines(page) -> set[str]:
    return {l.strip() for l in (await page.inner_text("body")).splitlines() if l.strip()}


def changed_text(before: set[str], after: set[str], limit: int = 8) -> str:
    # range/value labels first ("$850,000 - Max"), then short lines; listing text last
    rank = lambda l: (not re.search(r"\d\s*-\s*(\$|Max|Min)|\b(Max|Min)\b", l), len(l))
    new = [l[:80] for l in sorted(after - before, key=rank)][:limit]
    return ("Text that appeared/changed: " + " | ".join(new)) if new else "No visible text changed."


async def drag_el(page, el, to_x: float, to_y: float | None = None):
    """Press on the element's centre, move to (to_x, to_y), release. Returns the start centre."""
    box = await el.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    await page.mouse.move(cx, cy)
    await page.mouse.down()
    await page.mouse.move(to_x, cy if to_y is None else to_y, steps=12)
    await page.mouse.up()
    await settle(page, 500)
    return cx, cy


_RANGE_RE = re.compile(r"^\$\s*([\d,.]+\s*[KkMm]?)\s*-\s*(?:\$\s*([\d,.]+\s*[KkMm]?)|Max)$")


def parse_amount(t: str) -> float:
    t = t.replace(",", "").replace(" ", "").upper().lstrip("$")
    mult = 1
    if t.endswith("K"):
        mult, t = 1e3, t[:-1]
    elif t.endswith("M"):
        mult, t = 1e6, t[:-1]
    return float(t) * mult


async def read_range(page):
    """First '$a - $b' / '$a - Max' label on the page as (a, b) numbers (b=inf for Max), else None."""
    for line in (await page.inner_text("body")).splitlines():
        m = _RANGE_RE.match(line.strip())
        if m:
            return parse_amount(m.group(1)), (parse_amount(m.group(2)) if m.group(2) else math.inf)
    return None

STALE = "Element {ref} not found - the page changed. Call snapshot() again to get fresh refs."

# ---------------------------------------------------------------- snapshot JS

_SNAPSHOT_JS = """
(limit) => {
  document.querySelectorAll('[data-ref]').forEach(e => e.removeAttribute('data-ref'));
  const SEL = 'a[href],button,input,select,textarea,summary,[role=button],[role=checkbox],' +
    '[role=radio],[role=tab],[role=option],[role=switch],[role=combobox],[role=menuitem],' +
    '[role=link],[role=slider],[onclick],[tabindex]:not([tabindex="-1"])';
  const visible = el => {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) return false;
    if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) return false;
    const s = getComputedStyle(el);
    return s.visibility !== 'hidden' && s.display !== 'none' && s.opacity !== '0';
  };
  const label = el => (el.getAttribute('aria-label') || el.innerText || el.placeholder ||
    el.title || el.alt || '').replace(/\\s+/g, ' ').trim().slice(0, 60);
  const lines = []; let n = 0, markers = 0;
  const MARKER = /^\\$?[\\d.,]+[KkMm]?\\+?$/;  // map cluster/price bubbles
  for (const el of document.querySelectorAll('body *')) {
    if (n >= limit) break;
    let ok = el.matches(SEL);
    const cur = getComputedStyle(el).cursor;
    const drag = /grab|resize|move/.test(cur);
    if (!ok) {  // custom widgets: top-most element that shows a pointer/grab cursor
      const p = el.parentElement;
      const pc = p ? getComputedStyle(p).cursor : '';
      ok = (cur === 'pointer' && pc !== 'pointer') || (drag && !/grab|resize|move/.test(pc));
    }
    if (!ok || !visible(el)) continue;
    const tag = el.tagName.toLowerCase();
    const isField = ['input', 'select', 'textarea'].includes(tag);
    const text = label(el) || (drag ? 'drag-handle ' + String(el.className).slice(0, 25) : '');
    if (!text && !isField) continue;
    if (MARKER.test(text) && ++markers > 12) continue;  // keep map bubbles from flooding the list
    n += 1;
    const ref = 'e' + n;
    el.setAttribute('data-ref', ref);
    const bits = [tag + (el.getAttribute('role') ? '/' + el.getAttribute('role') : '')];
    if (el.type && isField) bits.push('type=' + el.type);
    if (el.checked) bits.push('checked');
    if (el.disabled) bits.push('disabled');
    if (el.value && isField) bits.push('value=' + JSON.stringify(String(el.value).slice(0, 40)));
    for (const a of ['aria-expanded', 'aria-pressed', 'aria-selected', 'aria-checked'])
      if (el.getAttribute(a)) bits.push(a.replace('aria-', '') + '=' + el.getAttribute(a));
    if (/active|selected|checked|current/i.test(String(el.className))) bits.push('active-class');
    if (drag) { const r = el.getBoundingClientRect(); bits.push('draggable@' + Math.round(r.x + r.width / 2) + ',' + Math.round(r.y + r.height / 2)); }
    lines.push('[' + ref + '] ' + bits.join(' ') + (text ? ' "' + text + '"' : ''));
  }
  return lines;
}
"""

# ---------------------------------------------------------------- tools


@tool
@serial
async def goto(url: str) -> str:
    """Navigate the browser to a URL (housesigma.com only)."""
    host = urlparse(url).hostname or ""
    if host != ALLOWED_DOMAIN and not host.endswith("." + ALLOWED_DOMAIN):
        return f"Refused: only {ALLOWED_DOMAIN} is allowed."
    page = await session.get_page()
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    except PlaywrightError as e:
        return f"Navigation failed: {e}"
    await settle(page, 1500)
    return f"Opened {page.url} - title: {await page.title()}. Call snapshot() to see the page."


@tool
@serial
async def dismiss_popups() -> str:
    """Close guide/tip pop-ups that cover the page (e.g. 'New filters!' with a 'Got it' button).
    Runs automatically before every other browser tool; call it directly only to check."""
    page = await session.get_page()
    gone = await dismiss_popups_now(page)
    return ("Dismissed: " + "; ".join(gone)) if gone else "No pop-ups found."


@tool
@serial
async def snapshot() -> str:
    """List the visible interactive elements (buttons, links, inputs, custom widgets) with refs like [e12].
    Refs are only valid until the page changes - call again after clicking."""
    page = await session.get_page()
    lines = await page.evaluate(_SNAPSHOT_JS, SNAPSHOT_LIMIT)
    head = f"URL: {page.url}\nTitle: {await page.title()}\nVisible interactive elements:\n"
    note = f"\n(capped at {SNAPSHOT_LIMIT}; scroll or open a panel to see others)" if len(lines) >= SNAPSHOT_LIMIT else ""
    return head + "\n".join(lines) + note


@tool
@serial
async def click(ref: str) -> str:
    """Click the element with the given ref (e.g. 'e12') from the latest snapshot."""
    page = await session.get_page()
    el = target(page, ref)
    if await el.count() == 0:
        return STALE.format(ref=ref)
    text = await el.evaluate("e => e.getAttribute('aria-label') || e.innerText || ''")
    if BLOCKED_CLICK.search(text or ""):
        return f"Refused: clicking '{text.strip()[:40]}' is not allowed (contact/submit/account actions)."
    before = await body_lines(page)
    try:
        await el.click(timeout=5_000)
    except PlaywrightError as e:
        return f"Click failed: {str(e).splitlines()[0]}. Something may be covering it; try snapshot() again."
    await settle(page)
    return f"Clicked {ref}. {changed_text(before, await body_lines(page))} Call snapshot() to see the new elements."


@tool
@serial
async def type_text(ref: str, text: str, press_enter: bool = False) -> str:
    """Type text into the input with the given ref (replaces existing text)."""
    page = await session.get_page()
    el = target(page, ref)
    if await el.count() == 0:
        return STALE.format(ref=ref)
    try:
        await el.fill(text, timeout=5_000)
    except PlaywrightError:
        await el.click(timeout=5_000)
        await page.keyboard.press("Control+A")
        await page.keyboard.type(text)
    if press_enter:
        await page.keyboard.press("Enter")
    await settle(page)
    return f"Typed into {ref}. Call snapshot() to check the result."


@tool
@serial
async def select_option(ref: str, label: str) -> str:
    """Choose an option by its visible label in a native <select> with the given ref.
    For custom dropdowns, click the dropdown then click the option instead."""
    page = await session.get_page()
    el = target(page, ref)
    if await el.count() == 0:
        return STALE.format(ref=ref)
    try:
        await el.select_option(label=label, timeout=5_000)
    except PlaywrightError as e:
        return f"select_option failed ({str(e).splitlines()[0]}). If this isn't a native <select>, click it and click the option."
    await settle(page)
    return f"Selected '{label}' in {ref}."


@tool
@serial
async def press_key(key: str) -> str:
    """Press a keyboard key, e.g. 'Enter', 'Escape', 'Tab', 'ArrowDown'."""
    page = await session.get_page()
    await page.keyboard.press(key)
    await settle(page)
    return f"Pressed {key}."


@tool
@serial
async def scroll(direction: str = "down") -> str:
    """Scroll the page 'down' or 'up' by about one screen (mouse wheel over the page centre)."""
    page = await session.get_page()
    size = page.viewport_size or await page.evaluate("({width: innerWidth, height: innerHeight})")
    await page.mouse.move(size["width"] / 2, size["height"] / 2)
    await page.mouse.wheel(0, 700 if direction == "down" else -700)
    await settle(page, 500)
    return f"Scrolled {direction}. Call snapshot() to see new elements."


@tool
@serial
async def drag(ref: str, to_x: float, to_y: float | None = None) -> str:
    """Drag the element with the given ref (e.g. a slider knob marked 'draggable@x,y' in snapshot) so its
    centre ends at viewport coordinates (to_x, to_y). to_y defaults to the element's current y.
    Reports where the knob ended up and which page text changed (e.g. the slider's value label)."""
    page = await session.get_page()
    el = target(page, ref)
    if await el.count() == 0:
        return STALE.format(ref=ref)
    if not await el.bounding_box():
        return f"{ref} is not visible."
    track = await el.evaluate(
        "e => { const r = e.parentElement.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.right)]; }"
    )
    before = await body_lines(page)
    cx, cy = await drag_el(page, el, to_x, to_y)
    after = await body_lines(page)
    box2 = await el.bounding_box()
    now = f"{box2['x'] + box2['width'] / 2:.0f}" if box2 else "?"
    return (
        f"Dragged {ref} from x={cx:.0f} towards x={to_x:.0f}; it is now at x={now} "
        f"(its container spans x={track[0]}..{track[1]}). {changed_text(before, after)}"
    )


@tool
@serial
async def set_slider(ref: str, value: str) -> str:
    """Set ONE knob of a price-range slider to an exact value, e.g. set_slider('e73', '$600K') or '$800,000'.
    Searches by dragging the knob and reading the '$min - $max' label until it matches. Use it for each knob
    (the knob that moves away from the other one first, since knobs cannot cross)."""
    page = await session.get_page()
    el = target(page, ref)
    if await el.count() == 0:
        return STALE.format(ref=ref)
    try:
        want = parse_amount(value)
    except ValueError:
        return f"Could not parse '{value}' as an amount (use e.g. '$600K' or '$800,000')."
    info = await el.evaluate(
        """e => { const sibs = [...e.parentElement.children].filter(c => c.className === e.className);
                  const r = e.parentElement.getBoundingClientRect();
                  const o = sibs.filter(c => c !== e)[0]; const ob = o && o.getBoundingClientRect();
                  return {idx: sibs.indexOf(e), n: sibs.length, left: r.left, right: r.right,
                          other: ob ? ob.x + ob.width / 2 : null}; }"""
    )
    if info["n"] != 2:
        return "This doesn't look like a two-knob range slider; use drag() instead."
    idx = info["idx"]
    lo, hi = info["left"], info["right"]
    if info["other"] is not None:  # a knob cannot pass the other one
        if idx == 0:
            hi = min(hi, info["other"])
        else:
            lo = max(lo, info["other"])
    got = None
    for _ in range(14):
        mid = (lo + hi) / 2
        await drag_el(page, el, mid)
        rng = await read_range(page)
        if rng is None:
            return "Could not read a '$min - $max' label from the page after dragging; use drag() and look()."
        got = rng[idx]
        if got == want or abs(got - want) < 1:
            return f"Knob {ref} set: label now reads '{fmt_range(rng)}'."
        if got < want:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1:
            break
    return f"Closest reachable value was {got:,.0f} (wanted {want:,.0f}); label reads '{fmt_range(rng)}'. The slider may snap to steps."


def fmt_range(rng):
    hi = "Max" if rng[1] == math.inf else f"${rng[1]:,.0f}"
    return f"${rng[0]:,.0f} - {hi}"


@tool
@serial
async def where(text: str) -> str:
    """Find visible elements whose text contains `text` and return their centre coordinates, e.g. to locate
    tick labels along a slider ('$450K'). Returns up to 6 matches as 'text @x,y'."""
    page = await session.get_page()
    hits = await page.evaluate(
        """(t) => {
          const out = [];
          for (const el of document.querySelectorAll('body *')) {
            const own = (el.innerText || '').trim();
            if (!own.includes(t) || [...el.children].some(c => (c.innerText || '').includes(t))) continue;
            const r = el.getBoundingClientRect();
            if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.top > innerHeight) continue;
            out.push(own.replace(/\\s+/g, ' ').slice(0, 40) + ' @' + Math.round(r.x + r.width / 2) + ',' + Math.round(r.y + r.height / 2));
            if (out.length >= 6) break;
          }
          return out;
        }""",
        text,
    )
    return "\n".join(hits) if hits else f"No visible element contains '{text}'."


@tool
@serial
async def page_text() -> str:
    """Return the visible text of the page (use to read listing results)."""
    page = await session.get_page()
    text = await page.inner_text("body")
    text = "\n".join(line for line in text.splitlines() if line.strip())
    return text[:MAX_CHARS] + ("\n...[truncated]" if len(text) > MAX_CHARS else "")


@tool
@serial
async def look(question: str = "Describe what is on screen.") -> str:
    """Take a screenshot and ask the vision model a question about it (useful for maps/sliders)."""
    page = await session.get_page()
    png = await page.screenshot(type="png")
    b64 = base64.b64encode(png).decode()
    msg = HumanMessage(
        content=[
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    )
    return (await build_model().ainvoke([msg])).content


TOOLS = [goto, dismiss_popups, snapshot, click, type_text, select_option, press_key, scroll, drag, set_slider, where, page_text, look]


def build_agent():
    return create_deep_agent(model=build_model(), tools=TOOLS, system_prompt=SYSTEM_PROMPT)


# ---------------------------------------------------------------- run loop


def _trim(s, n=160):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."


async def run(task: str) -> str:
    agent = build_agent()
    final = ""
    async for chunk in agent.astream(
        {"messages": [{"role": "user", "content": task}]},
        config={"recursion_limit": 120},
        stream_mode="updates",
    ):
        for update in chunk.values():
            msgs = update.get("messages") if isinstance(update, dict) else None
            if not isinstance(msgs, list):
                continue
            for m in msgs:
                if isinstance(m, AIMessage):
                    for tc in m.tool_calls:
                        print(f"-> {tc['name']}({_trim(tc['args'], 100)})")
                    if m.content and not m.tool_calls:
                        final = m.content
                elif isinstance(m, ToolMessage):
                    print(f"   {_trim(m.content)}")
    return final


async def main():
    task = " ".join(sys.argv[1:]) or DEFAULT_TASK
    try:
        print(await run(task))
        if not os.environ.get("HEADLESS"):
            await asyncio.to_thread(input, "\nDone. Press Enter to close the browser... ")
    finally:
        await session.close()


if __name__ == "__main__":
    asyncio.run(main())
