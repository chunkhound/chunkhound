import svg from "../../../brand/logo.svg?raw";

// The logo ships as one standalone SVG for README and brand use. The site
// inlines its path once per page instead of fetching the SVG file: corporate
// proxies can block image/svg+xml requests as active content.
type ViewBox = { minX: number; minY: number; width: number; height: number };

function parseViewBox(raw: string): ViewBox {
  const parts = raw.trim().split(/\s+/).map(Number);
  if (parts.length !== 4 || parts.some((part) => !Number.isFinite(part))) {
    throw new Error(`brand-mark: invalid viewBox in logo.svg: ${raw}`);
  }
  const [minX, minY, width, height] = parts;
  if (width <= 0 || height <= 0) {
    throw new Error(`brand-mark: empty viewBox in logo.svg: ${raw}`);
  }
  return { minX, minY, width, height };
}

const rawViewBox = svg.match(/\bviewBox="([^"]+)"/)?.[1];
if (!rawViewBox) throw new Error("brand-mark: missing viewBox in logo.svg");
const box = parseViewBox(rawViewBox);

const rawInner = svg
  .replace(/^[\s\S]*?<svg\b[^>]*>/, "")
  .replace(/<\/svg>\s*$/, "")
  .replace(/\sstyle="fill:#[0-9a-fA-F]+"/g, ' fill="currentColor"');
if (!rawInner.trim()) throw new Error("brand-mark: empty logo.svg");

// A zero-origin viewBox on both the symbol and the outer svg keeps <use>
// mapping idempotent; a non-zero origin would be translated twice and clip.
export const BRAND_MARK_VIEWBOX = `0 0 ${box.width} ${box.height}`;
export const BRAND_MARK_INNER =
  `<g transform="translate(${-box.minX} ${-box.minY})">${rawInner}</g>`;
