/**
 * Build the TypeScript path-choice task into public/ for Vercel.
 * Run: npm run build
 */
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const src = resolve(root, 'src/path-choice');
const outDir = resolve(root, 'public');
const tmp = resolve(root, 'build/path-choice');

mkdirSync(tmp, { recursive: true });
mkdirSync(outDir, { recursive: true });

await esbuild.build({
  entryPoints: [resolve(src, 'main.ts')],
  bundle: true,
  format: 'esm',
  target: ['es2022'],
  outfile: resolve(tmp, 'main.js'),
  sourcemap: true,
  logLevel: 'info',
});

cpSync(resolve(src, 'styles.css'), resolve(tmp, 'styles.css'));
let html = readFileSync(resolve(src, 'index.html'), 'utf8');
// Deployed page loads assets from site root.
html = html
  .replace('href="./styles.css"', 'href="/styles.css"')
  .replace('src="./main.js"', 'src="/main.js"');
writeFileSync(resolve(tmp, 'index.html'), html);

cpSync(resolve(tmp, 'index.html'), resolve(outDir, 'index.html'));
cpSync(resolve(tmp, 'styles.css'), resolve(outDir, 'styles.css'));
cpSync(resolve(tmp, 'main.js'), resolve(outDir, 'main.js'));
cpSync(resolve(tmp, 'main.js.map'), resolve(outDir, 'main.js.map'));

console.log('Built path-choice task -> public/index.html');
