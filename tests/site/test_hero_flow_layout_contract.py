"""Rendered layout contract for the hero's agent tiles."""

from tests.site.browser_helpers import page_probe


def test_agent_names_stay_inside_their_tiles(built_site) -> None:
    result = page_probe(
        "/",
        [961, 1024, 1152, 1280],
        """
const tiles = await page.evaluate(() =>
  [...document.querySelectorAll('.agent-card')].map(card => {
  const tile = card.getBoundingClientRect();
  const style = getComputedStyle(card);
  const padLeft = parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth);
  const padRight = parseFloat(style.paddingRight) + parseFloat(style.borderRightWidth);
  const contentLeft = tile.left + padLeft;
  const contentRight = tile.right - padRight;
  const name = card.querySelector('.agent-name');
  const label = name.getBoundingClientRect();
  return {
    id: card.dataset.agentId,
    name: name.textContent,
    overflowRight: label.right - contentRight,
    overflowLeft: contentLeft - label.left,
    clipped: name.scrollWidth - name.clientWidth,
  };
}));
return tiles;
""",
    )
    for width, tiles in result.items():
        assert tiles, f"{width}: no agent tiles rendered"
        for tile in tiles:
            label = f"{width}/{tile['name']}"
            right = tile["overflowRight"]
            left = tile["overflowLeft"]
            clipped = tile["clipped"]
            assert right <= 0, f"{label}: label exits right edge by {right:.1f}px"
            assert left <= 0, f"{label}: label exits left edge by {left:.1f}px"
            assert clipped <= 0, f"{label}: label clipped by {clipped}px"
