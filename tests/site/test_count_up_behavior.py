# ruff: noqa: E501  # Embedded JavaScript keeps browser-like expressions intact.
from __future__ import annotations

import re

from tests.site.dom_helpers import browser_dom, dist_body
from tests.site.tsx_runner import run_tsx_json

# Count-up ships on the homepage proof strip.
_HOMEPAGE = "index.html"

# The contributor count is generated from GitHub, so it cannot be pinned; the
# server-rendered text is the contract.
_SERVER_COUNTER = re.compile(r'data-count-to="[^"]*"[^>]*>([^<]+)<')

# The contributor count is generated, so the counters are addressed by their
# server-rendered text rather than a pinned marketing number.

# Real markup driven via explicit init (no globalThis.document → the module's
# auto-init stays dormant, keeping each scenario's observer set deterministic).
_INIT = """
const doc = window.document;
const { initCountUp } = await import('./site/src/scripts/count-up.ts');
initCountUp(doc);
"""


def test_count_up_entrance_plays_once(built_site) -> None:
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + _INIT
        + """
const counters = [...doc.querySelectorAll('[data-count-to]')];
const finalText = counters.map((el) => el.textContent);
const main = counters[0];
const state = () => ({
  text: counters.map((el) => el.textContent),
  tracked: FakeIntersectionObserver.instances.some((o) => o.targets.includes(main)),
});

const atInit = state();
const observer = FakeIntersectionObserver.instances.find((o) => o.targets.includes(main));

// First entrance: the count runs from its server value to the exact text.
counters.forEach((el) => observer.emit(el, true));
advanceClock(300); globalThis.flushRaf();
const midCount = state();
for (let i = 0; i < 80; i += 1) { advanceClock(25); flushRaf(); }
const afterCount = state();
const targetsAfterCount = observer.targets.length;

// Scroll out and back in: the entrance is one-shot, so the value is stable.
counters.forEach((el) => observer.emit(el, false));
counters.forEach((el) => observer.emit(el, true));
advanceClock(300); globalThis.flushRaf();
const afterReentry = state();

console.log(JSON.stringify({
  atInit, midCount, afterCount, targetsAfterCount, afterReentry, finalText,
}));
"""
    )
    result = run_tsx_json(script)

    assert result["atInit"]["text"] == result["finalText"]
    assert result["atInit"]["tracked"] is True

    # The first entry animates: the stat is in flight, not still at its target.
    assert result["midCount"]["text"] != result["finalText"]

    # Every count lands exactly on its server-rendered text, then stops
    # observing (one-shot).
    assert result["afterCount"]["text"] == result["finalText"]
    assert result["targetsAfterCount"] == 0

    # Re-entry never replays a settled count.
    assert result["afterReentry"]["text"] == result["finalText"]


def test_count_up_reduced_motion_never_animates(built_site) -> None:
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + """
setReducedMotion(true);
const doc = window.document;
const { initCountUp } = await import('./site/src/scripts/count-up.ts');
initCountUp(doc);

console.log(JSON.stringify({
  text: [...doc.querySelectorAll('[data-count-to]')].map((el) => el.textContent),
  observerCount: FakeIntersectionObserver.instances.length,
}));
"""
    )
    result = run_tsx_json(script)

    # Reduced motion: numbers stay exactly as server-rendered — nothing waits
    # on an observer.
    assert result["text"] == _SERVER_COUNTER.findall(dist_body(_HOMEPAGE))
    assert result["observerCount"] == 0


def test_count_up_reduced_flip_settles_a_running_count(built_site) -> None:
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + _INIT
        + """
const counters = [...doc.querySelectorAll('[data-count-to]')];
const finalText = counters.map((el) => el.textContent);
const main = counters[0];
const state = () => counters.map((el) => el.textContent);
const observer = FakeIntersectionObserver.instances.find((o) => o.targets.includes(main));

counters.forEach((el) => observer.emit(el, true));
advanceClock(300); globalThis.flushRaf();
const midCount = state();

globalThis.setReducedMotion(true);
const afterFlip = state();
advanceClock(200); globalThis.flushRaf();
const afterSettleFlush = state();

// Reduced: scroll out/in stays settled — nothing re-animates.
counters.forEach((el) => observer.emit(el, false));
counters.forEach((el) => observer.emit(el, true));
advanceClock(300); globalThis.flushRaf();
const whileReduced = state();

// Flip back: a settled number is never re-animated.
globalThis.setReducedMotion(false);
counters.forEach((el) => observer.emit(el, false));
counters.forEach((el) => observer.emit(el, true));
advanceClock(300); globalThis.flushRaf();
const afterFlipBack = state();

console.log(JSON.stringify({
  midCount, afterFlip, afterSettleFlush, whileReduced, afterFlipBack, finalText,
}));
"""
    )
    result = run_tsx_json(script)

    # Mid-count the value is in flight; the flip skips to the final text.
    assert result["midCount"] != result["finalText"]
    assert result["afterFlip"] == result["finalText"]
    assert result["afterSettleFlush"] == result["finalText"]

    # A cancelled count never resumes, even after scrolling.
    assert result["whileReduced"] == result["finalText"]
    assert result["afterFlipBack"] == result["finalText"]


def test_count_up_reduced_flip_settles_unseen_content_permanently(
    built_site,
) -> None:
    """Turning reduced-motion on settles content for good: a stat the user
    had not scrolled to yet must not animate after the preference flips back."""
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + _INIT
        + """
const main = doc.querySelector('[data-count-to]');
const observer = FakeIntersectionObserver.instances.find((o) => o.targets.includes(main));
const beforeFlip = main.textContent;

// Reduced on, then off, before this stat ever enters the viewport.
globalThis.setReducedMotion(true);
globalThis.setReducedMotion(false);

// Now it enters: the settled state is final, so entry is inert.
observer.emit(main, true);
advanceClock(300); globalThis.flushRaf();

console.log(JSON.stringify({ beforeFlip, afterEnter: main.textContent }));
"""
    )
    result = run_tsx_json(script)

    assert result["beforeFlip"] == _SERVER_COUNTER.findall(dist_body(_HOMEPAGE))[0]
    # No restart after entry (a mid-flight value would differ).
    assert result["afterEnter"] == result["beforeFlip"]


def test_count_up_dormant_when_reduced_then_observes_on_flip(built_site) -> None:
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + """
globalThis.setReducedMotion(true);
"""
        + _INIT
        + """
const main = doc.querySelector('[data-count-to]');

const dormant = {
  observerCount: FakeIntersectionObserver.instances.length,
  text: main.textContent,
};

globalThis.setReducedMotion(false);
const started = FakeIntersectionObserver.instances.length;

const observer = FakeIntersectionObserver.instances.find((o) => o.targets.includes(main));
observer.emit(main, true);
advanceClock(1400); globalThis.flushRaf();

console.log(JSON.stringify({ dormant, started, afterCount: main.textContent }));
"""
    )
    result = run_tsx_json(script)

    # Reduced init: fully dormant, numbers stay server-rendered.
    assert result["dormant"] == {
        "observerCount": 0,
        "text": _SERVER_COUNTER.findall(dist_body(_HOMEPAGE))[0],
    }

    # Flip back to animated: observation starts fresh and the count runs.
    assert result["started"] > 0
    assert result["afterCount"] == result["dormant"]["text"]


def test_star_count_animates_on_first_reveal(built_site) -> None:
    """The live star fetch announces its numeric value after init, so the marked
    stat joins the same reveal contract: one animation, exact compact final
    text, then it stops observing."""
    script = (
        browser_dom(dist_body(_HOMEPAGE), expose_document=False)
        + _INIT
        + """
const star = doc.querySelector('[data-star-animate]');
const formatter = new Intl.NumberFormat('en', {
  notation: 'compact', maximumFractionDigits: 1,
});
const before = star.textContent;
window.dispatchEvent(new CustomEvent('chunkhound:star-count', {
  detail: {
    count: 1500,
    text: formatter.format(1500),
    format: (value) => formatter.format(value),
  },
}));
const observer = FakeIntersectionObserver.instances.find(
  (o) => o.targets.includes(star),
);
observer.emit(star, true);
advanceClock(300); globalThis.flushRaf();
const mid = star.textContent;
for (let i = 0; i < 80; i += 1) { advanceClock(25); flushRaf(); }
console.log(JSON.stringify({
  before,
  registered: observer !== undefined,
  mid,
  final: star.textContent,
  stillObserved: observer.targets.includes(star),
}));
"""
    )
    result = run_tsx_json(script)

    assert result["registered"] is True, "the star stat must join the reveal observer"
    assert result["before"] == "--", "the server placeholder stays until fetch"
    assert result["mid"] != "1.5K", "the value must be in flight before it settles"
    assert result["final"] == "1.5K"
    assert result["stillObserved"] is False, "the entrance is one-shot"
