"""Rendered CTA contrast and keyboard focus, using the homepage's real cascade.

The hero carries two actions on the same dark surface: the primary setup CTA
(surface accent) and the quieter star link (muted). Both must clear AA in every
state, and both must show a visible focus ring. The star deliberately opts out
of the surface accent family, so its visited state may never turn cyan and
compete with the primary.
"""

import pytest

from tests.site.browser_helpers import homepage_probe
from tests.site.contrast_helpers import (
    assert_text_state_meets_aa,
    assert_visited_matches_resting,
    contrast_ratio,
)


@pytest.fixture(scope="module")
def cta_states(built_site) -> dict:
    return homepage_probe(
        """
const result = await homepageProbe(['light', 'dark'], async page => ({
  primary: await ctaSnapshot(page, '.hero-setup-link'),
  star: await ctaSnapshot(page, '.hero-star-link'),
}));
console.log(JSON.stringify(result));
"""
    )


def test_hero_cta_text_meets_aa(cta_states) -> None:
    for theme, links in cta_states.items():
        for name, states in links.items():
            for state in ("normal", "hover"):
                assert_text_state_meets_aa(theme, f"{name}/{state}", states[state])
            assert_visited_matches_resting(theme, f"{name}/normal", states["normal"])


def test_hero_cta_keyboard_focus_is_visible(cta_states) -> None:
    for theme, links in cta_states.items():
        for name, states in links.items():
            focus = states["focus"]
            assert focus["focusVisible"], f"{theme}/{name}: Tab must show focus"
            assert focus["outline"] and focus["outlineWidth"] >= 2
            assert focus["outlineOffset"] > 0
            assert focus["outline"] != states["normal"]["outline"]
            ratio = contrast_ratio(focus["outline"], focus["background"])
            assert ratio >= 3, f"{theme}/{name}: focus contrast {ratio:.2f}:1"
