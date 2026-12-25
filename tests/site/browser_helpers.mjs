import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { resolve, sep } from 'node:path';
import { chromium } from '../../site/node_modules/playwright/index.mjs';

const dist = resolve(fileURLToPath(new URL('../../site/dist/', import.meta.url)));
const types = { '.css': 'text/css', '.js': 'text/javascript', '.html': 'text/html', '.svg': 'image/svg+xml' };

async function serve(request, response) {
  const pathname = decodeURIComponent(new URL(request.url, 'http://local').pathname);
  const path = resolve(dist, `.${pathname}`);
  if (!path.startsWith(dist + sep) && path !== dist) return response.writeHead(403).end();
  // resolve() drops the trailing slash, so the URL decides whether this is a directory.
  const file = pathname.endsWith('/') || path === dist ? resolve(path, 'index.html') : path;
  try {
    const body = await readFile(file);
    const extension = file.slice(file.lastIndexOf('.'));
    response.writeHead(200, { 'Content-Type': types[extension] || 'application/octet-stream' });
    response.end(body);
  } catch (error) {
    response.writeHead(error.code === 'ENOENT' ? 404 : 500).end();
  }
}

async function withServer(probe) {
  const server = createServer(serve);
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  try {
    return await probe(`http://127.0.0.1:${server.address().port}`);
  } finally {
    await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  }
}

// Opt-in production-font mode: Base.astro is the only font authority, so the
// fixture stylesheet is generated from its request. Inter maps to the brand's
// vendored face; other families map to latin-subset WOFF2 fixtures. External
// requests stay aborted.
const FONT_BASE = 'https://fonts.gstatic.com/';
// Families whose local file is not the default latin WOFF2 subset.
const FONT_FILES = {
  inter: { file: '../../brand/fonts/inter-variable.ttf', format: 'truetype', type: 'font/ttf' },
};
let fontFixtures;

async function fixtureFonts() {
  if (fontFixtures) return fontFixtures;
  const href = (await readFile(new URL('../../site/src/layouts/Base.astro', import.meta.url), 'utf8'))
    .match(/fonts\.googleapis\.com\/css2\?[^"\s]+/)?.[0];
  if (!href) throw new Error('Base.astro no longer links the Google Fonts stylesheet the font fixtures mirror');
  const files = new Map();
  const css = new URL('https://' + href).searchParams.getAll('family').flatMap(entry => {
    const [family, wght] = entry.split(':wght@');
    const slug = family.toLowerCase().replaceAll(' ', '-');
    const local = FONT_FILES[slug] ?? { file: `fixtures/fonts/${slug}-latin.woff2`, format: 'woff2', type: 'font/woff2' };
    const name = `${slug}.${local.format === 'truetype' ? 'ttf' : 'woff2'}`;
    files.set(name, local);
    return (wght ? wght.split(';') : ['400']).map(weight =>
      `@font-face { font-family: '${family}'; font-style: normal; font-weight: ${weight}; font-display: swap; src: url(${FONT_BASE}${name}) format('${local.format}'); }`);
  });
  return (fontFixtures = { css: css.join('\n'), files });
}

async function fixtureFont(url) {
  const fixtures = await fixtureFonts();
  if (url.host === 'fonts.googleapis.com') return { contentType: 'text/css', body: fixtures.css };
  const local = url.host === 'fonts.gstatic.com' && fixtures.files.get(url.pathname.slice(1));
  if (!local) return null; // other gstatic URLs fall through to the abort
  return { contentType: local.type, body: await readFile(new URL(local.file, import.meta.url)) };
}

async function withPage(browser, origin, options, probe) {
  const context = await browser.newContext({
    colorScheme: options.dark ? 'dark' : 'light', reducedMotion: 'reduce', serviceWorkers: 'block',
    ...(options.width ? { viewport: { width: options.width, height: 1000 } } : {}),
  });
  try {
    await context.route('**/*', async route => {
      const url = new URL(route.request().url());
      const fixture = options.fonts && await fixtureFont(url);
      if (fixture) return route.fulfill({ status: 200, headers: { 'access-control-allow-origin': '*' }, ...fixture });
      // Return the action so the route is settled before the callback resolves.
      if (url.origin === origin) return route.continue();
      return route.abort();
    });
    if (options.setting) await context.addInitScript(value => localStorage.setItem('theme', value), options.setting);
    const page = await context.newPage();
    await page.goto(origin + (options.path ?? ''), { waitUntil: 'networkidle' });
    if (options.setting) assert.equal(await page.locator('html').getAttribute('data-theme-setting'), options.setting);
    if (options.width) await page.evaluate(() => document.fonts.ready);
    return await probe(page);
  } finally {
    await context.close();
  }
}

async function probePages(keys, fonts, options, probe) {
  return withServer(async origin => {
    const browser = await chromium.launch();
    try {
      const result = {};
      for (const key of keys) result[key] = await withPage(browser, origin, { ...options(key), fonts }, probe);
      return result;
    } finally {
      await browser.close();
    }
  });
}

// Each setting gets real shipped scripts/styles and private storage, never synthetic CSS.
export const homepageProbe = (settings, probe, fonts = false) =>
  probePages(settings, fonts, setting => ({ dark: true, setting }), probe);

// Layout contracts for any built page: one fresh light-theme page per width, so
// geometry is measured against real shipped CSS and never a mocked rule.
export const pageProbe = (pagePath, widths, probe, fonts = false) =>
  probePages(widths, fonts, width => ({ path: pagePath, width }), probe);

export function paintedColors(element) {
  const style = getComputedStyle(element);
  // Computed colours arrive in several spaces (rgb, oklab from color-mix). Fill
  // a 1x1 canvas and read the pixel: the raster is the resolved sRGB value, so
  // every space normalises through one path and translucency is visible.
  const hex = color => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.fillStyle = '#000';
    context.fillStyle = color;
    context.fillRect(0, 0, 1, 1);
    const [red, green, blue, alpha] = context.getImageData(0, 0, 1, 1).data;
    if (alpha !== 255) throw new Error(`Expected opaque sRGB: ${color}`);
    return '#' + [red, green, blue].map(v => v.toString(16).padStart(2, '0')).join('');
  };
  let surface = element;
  while (surface && getComputedStyle(surface).backgroundColor === 'rgba(0, 0, 0, 0)') surface = surface.parentElement;
  if (!surface) throw new Error('No painted background for CTA');
  if (getComputedStyle(surface).backgroundImage !== 'none') throw new Error('Contrast probe needs a flat surface');
  return { color: hex(style.color), background: hex(getComputedStyle(surface).backgroundColor),
    outline: style.outlineStyle === 'none' ? null : hex(style.outlineColor),
    outlineWidth: parseFloat(style.outlineWidth), outlineOffset: parseFloat(style.outlineOffset),
    focusVisible: element.matches(':focus-visible') };
}

export function visitedDeclarations(element) {
  // Privacy hides visited computed colors; inspect active stylesheet rules and
  // keep only the winning declaration by importance, specificity, and order.
  const compareSpecificity = (a, b) => {
    for (let index = 0; index < a.length; index += 1) {
      if (a[index] !== b[index]) return a[index] - b[index];
    }
    return 0;
  };
  const splitTopLevel = (value, separator) => {
    const parts = [];
    let start = 0;
    let depth = 0;
    for (let index = 0; index < value.length; index += 1) {
      if (value[index] === '(' || value[index] === '[') depth += 1;
      else if (value[index] === ')' || value[index] === ']') depth -= 1;
      else if (value[index] === separator && depth === 0) {
        parts.push(value.slice(start, index));
        start = index + 1;
      }
    }
    parts.push(value.slice(start));
    return parts;
  };
  const matchingParen = (value, open) => {
    let depth = 0;
    for (let index = open; index < value.length; index += 1) {
      if (value[index] === '(') depth += 1;
      else if (value[index] === ')') {
        depth -= 1;
        if (depth === 0) return index;
      }
    }
    return value.length;
  };
  const addSpecificity = (target, value) => {
    for (let index = 0; index < 3; index += 1) target[index] += value[index];
  };
  const selectorSpecificity = selector => {
    const result = [0, 0, 0];
    let index = 0;
    while (index < selector.length) {
      const char = selector[index];
      if (char === '#' || char === '.') {
        const match = selector.slice(index + 1).match(/^[\w-]+/);
        if (match) {
          result[char === '#' ? 0 : 1] += 1;
          index += match[0].length + 1;
        } else index += 1;
      } else if (char === '[') {
        result[1] += 1;
        let depth = 0;
        while (index < selector.length) {
          if (selector[index] === '[') depth += 1;
          else if (selector[index] === ']') {
            depth -= 1;
            if (depth === 0) { index += 1; break; }
          }
          index += 1;
        }
      } else if (char === ':') {
        const isPseudoElement = selector[index + 1] === ':';
        const start = index + (isPseudoElement ? 2 : 1);
        const match = selector.slice(start).match(/^[\w-]+/);
        if (!match) { index += 1; continue; }
        index = start + match[0].length;
        let argument = null;
        if (selector[index] === '(') {
          const end = matchingParen(selector, index);
          argument = selector.slice(index + 1, end);
          index = end + 1;
        }
        if (isPseudoElement) result[2] += 1;
        else if (match[0] === 'where') { /* zero specificity */ }
        else if (match[0] === 'is' || match[0] === 'not' || match[0] === 'has') {
          if (argument !== null) {
            const best = splitTopLevel(argument, ',').map(selectorSpecificity)
              .reduce((current, candidate) =>
                compareSpecificity(candidate, current) > 0 ? candidate : current, [0, 0, 0]);
            addSpecificity(result, best);
          }
        } else result[1] += 1;
      } else if (/[a-zA-Z]/.test(char)) {
        const match = selector.slice(index).match(/^[a-zA-Z][\w-]*/);
        result[2] += 1;
        index += match ? match[0].length : 1;
      } else index += 1;
    }
    return result;
  };
  const matches = [];
  let order = 0;
  const walk = rules => {
    for (const rule of rules) {
      if (rule.media && !matchMedia(rule.media.mediaText).matches) continue;
      if (rule.constructor.name === 'CSSSupportsRule' && !CSS.supports(rule.conditionText)) continue;
      order += 1;
      if (rule.cssRules) walk(rule.cssRules);
      if (!rule.selectorText || !rule.style.color) continue;
      const matching = splitTopLevel(rule.selectorText, ',').map(selector => selector.trim())
        .filter(selector => selector.includes(':visited'))
        .map(selector => selector.replaceAll(':visited', ':link'))
        .filter(selector => element.matches(selector));
      if (!matching.length) continue;
      const specificity = matching.map(selectorSpecificity)
        .reduce((best, current) => compareSpecificity(current, best) > 0 ? current : best);
      matches.push({
        declaration: rule.style.color,
        important: rule.style.getPropertyPriority('color') === 'important',
        specificity,
        order,
      });
    }
  };
  for (const sheet of document.styleSheets) {
    // External font sheets are blocked, not part of the local color cascade.
    if (sheet.href && new URL(sheet.href).origin !== location.origin) continue;
    walk(sheet.cssRules);
  }
  matches.sort((a, b) =>
    Number(a.important) - Number(b.important) ||
    compareSpecificity(a.specificity, b.specificity) ||
    a.order - b.order);
  return matches.length ? [matches.at(-1).declaration] : [];
}

export function visitedBackgroundDeclarations(element) {
  // A visited-only fill would invalidate the unvisited background contrast probe.
  const declarations = [];
  const walk = rules => {
    for (const rule of rules) {
      if (rule.cssRules) walk(rule.cssRules);
      if (!rule.selectorText?.includes(':visited')) continue;
      const declaration = rule.style.background || rule.style.backgroundColor;
      if (!declaration) continue;
      if (element.matches(rule.selectorText.replaceAll(':visited', ':link'))) declarations.push(declaration);
    }
  };
  for (const sheet of document.styleSheets) {
    // External font sheets are blocked, not part of the local color cascade.
    if (sheet.href && new URL(sheet.href).origin !== location.origin) continue;
    walk(sheet.cssRules);
  }
  return declarations;
}


async function settleTransitions(locator) {
  await locator.evaluate(element => Promise.allSettled(
    element.getAnimations().map(animation => animation.finished)));
}

export async function ctaSnapshot(page, selector = '.hero-setup-link', anchorSelector = null) {
  const cta = page.locator(selector);
  await settleTransitions(cta);
  const normal = await ctaState(cta);
  await cta.hover();
  await settleTransitions(cta);
  const hover = await ctaState(cta);
  await page.mouse.move(0, 0);
  await settleTransitions(cta);
  await keyboardFocus(page, cta, anchorSelector);
  const focus = await cta.evaluate(paintedColors);
  return { normal, hover, focus };
}

function resolvedVisitedColors(element, declarations) {
  // Computed custom properties include local overrides and resolve nested var() references.
  const style = getComputedStyle(element);
  const colors = document.createElement('canvas').getContext('2d');
  return declarations.map(declaration => {
    const token = declaration.match(/^var\((--[\w-]+)\)$/)?.[1];
    const value = token ? style.getPropertyValue(token).trim() : declaration;
    if (token && !CSS.supports('color', value)) throw new Error(`Invalid CTA token ${token}: ${value}`);
    if (!CSS.supports('color', value)) return { declaration, color: null };
    colors.fillStyle = value;
    return { declaration, color: colors.fillStyle };
  });
}

async function ctaState(cta) {
  const declarations = await cta.evaluate(visitedDeclarations);
  const visited = await cta.evaluate(resolvedVisitedColors, declarations);
  const backgroundDeclarations = await cta.evaluate(visitedBackgroundDeclarations);
  const visitedBackgrounds = await cta.evaluate(resolvedVisitedColors, backgroundDeclarations);
  return { ...await cta.evaluate(paintedColors), visited, visitedBackgrounds };
}

export async function keyboardFocus(page, target, anchorSelector = null) {
  await target.scrollIntoViewIfNeeded();
  // A page that puts the CTA far down the tab order passes the control just
  // before it: one Tab from there proves keyboard reachability without walking
  // every interactive element above.
  if (anchorSelector) {
    await page.locator(anchorSelector).focus();
    await page.keyboard.press('Tab');
    if (await target.evaluate(element => element === document.activeElement)) return;
  }
  for (let step = 0; step < 100; step++) {
    await page.keyboard.press('Tab');
    if (await target.evaluate(element => element === document.activeElement)) return;
  }
  throw new Error('CTA is not reachable with Tab');
}
