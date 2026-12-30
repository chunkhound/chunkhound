/**
 * Renders the PNG favicons from the brand SVG sources.
 *
 * Corporate proxies can block image/svg+xml responses; PNG favicons keep the
 * mark visible on the same networks.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Resvg } from "@resvg/resvg-js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const brandDir = resolve(__dirname, "..", "..", "brand");
const publicDir = resolve(__dirname, "..", "public");

const outputs = [
  ["favicon-light.svg", "favicon-light.png", 32],
  ["favicon-dark.svg", "favicon-dark.png", 32],
  ["favicon-light.svg", "apple-touch-icon.png", 180],
];

for (const [source, target, width] of outputs) {
  const svgPath = resolve(brandDir, source);
  const pngPath = resolve(publicDir, target);
  if (!existsSync(svgPath)) throw new Error(`Favicon source not found: ${svgPath}`);
  const svg = readFileSync(svgPath, "utf-8");
  const png = new Resvg(svg, { fitTo: { mode: "width", value: width } }).render().asPng();
  writeFileSync(pngPath, png);
  console.log(`✓ Generated ${pngPath} (${(png.length / 1024).toFixed(1)} KB)`);
}
