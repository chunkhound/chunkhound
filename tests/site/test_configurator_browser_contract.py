"""Copyable setup cannot silently drop invalid reranker overrides."""

from tests.site.browser_helpers import homepage_probe


def test_invalid_reranker_blocks_copy_until_corrected(built_site):
    result = homepage_probe("""
console.log(JSON.stringify(await homepageProbe(['light'], async page => {
  const section = page.locator('#configurator');
  await section.locator('[data-stage-trigger="retrieval"]').click();
  await section.locator('[data-retrieval="ollama-embed"]').check();
  const url = section.locator('[data-rerank-url]');
  const format = section.locator('[data-rerank-format]');
  const copy = section.locator('#config-copy-btn');
  await format.selectOption('tei');
  await url.fill('http:/invalid');
  const invalid = { disabled: await copy.isDisabled(),
    payload: await copy.getAttribute('data-copy') };
  await url.fill('HTTPS://example.com/Rerank?Key=Value');
  const valid = { disabled: await copy.isDisabled(),
    payload: await copy.getAttribute('data-copy') };
  return { invalid, valid };
})));
""")
    assert result["light"]["invalid"] == {"disabled": True, "payload": None}
    assert result["light"]["valid"]["disabled"] is False
    assert "https://example.com/Rerank?Key=Value" in result["light"]["valid"]["payload"]


def test_bench_stays_one_viewport_and_switching_pickers_does_not_grow_it(built_site):
    """The setup bench is one compact card with a picker always open: it fits
    one desktop viewport, and switching layers swaps the left column without
    stretching the card."""
    result = homepage_probe("""
console.log(JSON.stringify(await homepageProbe(['light'], async page => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const section = page.locator('#configurator');
  const bench = page.locator('.setup-bench');
  const retrievalOpen = {
    bench: Math.round((await bench.boundingBox()).height),
    expanded: await section.locator('[data-stage-trigger="retrieval"]')
      .getAttribute('aria-expanded'),
    listBounded: await page.locator('[data-provider-list="retrieval"]')
      .evaluate((list) => list.scrollHeight > list.clientHeight),
    notesVisible: await section.locator('.setup-notes').isVisible(),
  };
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const swapFrames = await page.evaluate(async () => {
    document.querySelector('[data-stage-trigger="research"]').click();
    const frames = [];
    for (let frame = 0; frame < 24; frame += 1) {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      frames.push({
        bench: Math.round(document.querySelector('.setup-bench').getBoundingClientRect().height),
        research: Math.round(document.querySelector('#picker-research').getBoundingClientRect().height),
        retrieval: Math.round(document.querySelector('#picker-retrieval').getBoundingClientRect().height),
      });
    }
    return frames;
  });
  // Let the drawer collapse/expand settle before measuring the bench.
  await section.locator('.setup-config').evaluate(async (config) => {
    const animations = [...config.querySelectorAll('.layer-picker, .layer-picker-content')]
      .flatMap((element) => element.getAnimations());
    await Promise.all(animations.map((animation) => animation.finished.catch(() => {})));
  });
  const researchOpen = {
    bench: Math.round((await bench.boundingBox()).height),
    expanded: await section.locator('[data-stage-trigger="research"]')
      .getAttribute('aria-expanded'),
    listBounded: await page.locator('[data-provider-list="research"]')
      .evaluate((list) => list.scrollHeight > list.clientHeight),
  };
  return {
    retrievalOpen, researchOpen, swapFrames,
    section: Math.round((await section.boundingBox()).height),
  };
})));
""")
    light = result["light"]
    assert light["retrievalOpen"]["bench"] <= 620
    assert light["retrievalOpen"]["expanded"] == "true"
    assert light["retrievalOpen"]["listBounded"] is True
    assert light["retrievalOpen"]["notesVisible"] is True
    assert light["researchOpen"]["expanded"] == "true"
    assert light["researchOpen"]["listBounded"] is True
    assert abs(
        light["researchOpen"]["bench"] - light["retrievalOpen"]["bench"]
    ) <= 40
    bench_heights = [frame["bench"] for frame in light["swapFrames"]]
    assert max(bench_heights) - min(bench_heights) <= 1, (
        f"bench height moved during the drawer swap: {bench_heights}"
    )
    assert any(
        0 < frame["research"] < light["researchOpen"]["bench"]
        and 0 < frame["retrieval"] < light["retrievalOpen"]["bench"]
        for frame in light["swapFrames"]
    ), "the swap did not animate both drawers"
    assert light["section"] <= 900



