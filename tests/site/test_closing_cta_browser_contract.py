"""Rendered closing CTA contrast and keyboard focus on the brand surface.

The close fills the star CTA with --brand-cta, so its label and live count must
clear AA on that fill in every link state. The setup guide is the muted
secondary tier: readable on --brand-surface, never in the page's --link accent.
Visited text is private to the browser, so the cascade is read from the shipped
rules and each declaration is resolved through the section's local tokens.
"""

from __future__ import annotations

import pytest

from tests.site.browser_helpers import homepage_probe
from tests.site.contrast_helpers import (
    assert_text_state_meets_aa,
    assert_visited_matches_resting,
    contrast_ratio,
)


@pytest.fixture(scope="module")
def closing_states(built_site) -> dict:
    return homepage_probe(
        """
const result = await homepageProbe(['light', 'dark'], async page => {
  // The shared star fetch is blocked in the probe; give the segment a value so
  // the digits are measured as they ship.
  await page.evaluate(() => {
    document.querySelector('.start-star-count').textContent = '1.5K';
  });
  return {
    star: await ctaSnapshot(page, '.start-star', '.start-action button'),
    count: await page.locator('.start-star-count').evaluate(paintedColors),
    guide: await ctaSnapshot(page, '.start-guide a', '.start-star'),
    surface: await page.locator('.start-here').evaluate(paintedColors),
  };
});
console.log(JSON.stringify(result));
"""
    )


def test_closing_cta_text_meets_aa(closing_states) -> None:
    for theme, states in closing_states.items():
        assert_text_state_meets_aa(theme, "count", states["count"])
        for name in ("star", "guide"):
            for state in ("normal", "hover"):
                assert_text_state_meets_aa(
                    theme, f"{name}/{state}", states[name][state]
                )
            assert_visited_matches_resting(
                theme, f"{name}/normal", states[name]["normal"]
            )


def test_closing_cta_keyboard_focus_is_visible(closing_states) -> None:
    # The ring is drawn outside the control, so it must contrast the brand
    # surface behind the CTA — not the star's own fill.
    for theme, states in closing_states.items():
        surface = states["surface"]["background"]
        for name in ("star", "guide"):
            focus = states[name]["focus"]
            normal = states[name]["normal"]
            assert focus["focusVisible"], f"{theme}/{name}: Tab must show focus"
            assert focus["outline"] and focus["outlineWidth"] >= 2
            assert focus["outlineOffset"] > 0
            assert focus["outline"] != normal["outline"]
            ratio = contrast_ratio(focus["outline"], surface)
            assert ratio >= 3, f"{theme}/{name}: focus contrast {ratio:.2f}:1"
