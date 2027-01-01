#!/usr/bin/env node
/**
 * Syncs ALL documentation content from docs/ into Starlight's
 * src/content/docs/ tree.
 *
 * ARCHITECTURAL RULE: src/content/docs/ is 100% GENERATED.
 * ─────────────────────────────────────────────────────────
 * Every page — whether "hand-written" or transformed from repo docs —
 * originates in docs/.  Nothing is ever authored directly in
 * src/content/docs/.  The entire directory is .gitignored.
 *
 * This eliminates the confusion where Claude Code (or humans) write
 * content into docs-site/src/content/docs/ instead of docs/, only to
 * have it ignored by .gitignore or overwritten by this script.
 *
 * Content categories:
 *   1. SITE pages  (docs/site/*.mdx) — copied verbatim (already have frontmatter)
 *   2. SYNCED docs (docs/**\/*.md)   — H1 extracted as title, frontmatter added,
 *                                      image paths & links rewritten
 *   3. ROOT files  (CHANGELOG.md, etc.) — same transform as synced docs
 *
 * Run automatically via `npm run build` / `npm run dev`.
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync, cpSync, rmSync } from 'fs';
import { dirname, join, posix } from 'path';

const REPO = join(import.meta.dirname, '..');
const DOCS = join(REPO, 'docs');
const OUT  = join(import.meta.dirname, 'src', 'content', 'docs');
const BASE = '/mtl5';  // Astro base path

// Starlight builds each page's "Edit page" link from editLink.baseUrl plus the
// GENERATED path (src/content/docs/...), which does not exist in the repo. So
// every page gets an editUrl pointing at the file it was made from.
const EDIT = 'https://github.com/stillwater-sc/mtl5/edit/main';

// ── Site pages (MDX with Starlight components) ────────────────────
// These are copied verbatim — they already contain frontmatter.
const SITE_FILES = {
  'site/index.mdx': 'index.mdx',
  'site/contributing/index.md': 'contributing/index.md',
  'site/algorithms/givens-householder-explorer.mdx': 'algorithms/givens-householder-explorer.mdx',
  'site/modernization/examples.mdx': 'modernization/examples.mdx',
};

// ── Synced docs (source path relative to docs/ → dest relative to content/docs/) ──
const FILE_MAP = {
  // ── Getting Started ─────────────────────────────────────────────
  'getting-started/index.md':        'getting-started/index.md',
  'getting-started/build-options.md': 'getting-started/build-options.md',
  'getting-started/microcontrollers.md': 'getting-started/microcontrollers.md',

  // ── Architecture ────────────────────────────────────────────────
  'architecture/index.md':           'architecture/index.md',
  'architecture/concepts.md':        'architecture/concepts.md',
  'architecture/aggregate-types.md': 'architecture/aggregate-types.md',
  'architecture/exact-accumulator.md': 'architecture/exact-accumulator.md',
  'architecture/error-free-transformations.md': 'architecture/error-free-transformations.md',
  'architecture/accuracy-architecture.md': 'architecture/accuracy-architecture.md',

  // Container & view type architecture (sidebar: Architecture > Containers)
  'architecture/memory-spaces.md':                              'architecture/memory-spaces.md',
  'architecture/metal-backend.md':                              'architecture/metal-backend.md',
  'architecture/cuda-backend.md':                               'architecture/cuda-backend.md',
  'architecture/hip-backend.md':                                'architecture/hip-backend.md',
  'architecture/vulkan-backend.md':                             'architecture/vulkan-backend.md',
  'architecture/containers/dense2d-architecture.md':            'architecture/containers/dense2d-architecture.md',
  'architecture/containers/compressed2d-architecture.md':       'architecture/containers/compressed2d-architecture.md',
  'architecture/containers/coordinate2d-architecture.md':       'architecture/containers/coordinate2d-architecture.md',
  'architecture/containers/ell-matrix-architecture.md':         'architecture/containers/ell-matrix-architecture.md',
  'architecture/containers/dense-vector-architecture.md':       'architecture/containers/dense-vector-architecture.md',
  'architecture/containers/sparse-vector-architecture.md':      'architecture/containers/sparse-vector-architecture.md',
  'architecture/containers/strided-vector-ref-architecture.md': 'architecture/containers/strided-vector-ref-architecture.md',
  'architecture/containers/unit-vector-architecture.md':        'architecture/containers/unit-vector-architecture.md',
  'architecture/containers/block-matrix-view-architecture.md':  'architecture/containers/block-matrix-view-architecture.md',

  // ── Linear Algebra Algorithms ───────────────────────────────────
  'algorithms/overview.md':                     'algorithms/overview.md',
  'algorithms/eigenvalues.md':                  'algorithms/eigenvalues.md',
  'algorithms/choosing-a-factorization.md':     'algorithms/choosing-a-factorization.md',
  'algorithms/blis-gemm-blocking.md':           'algorithms/blis-gemm-blocking.md',
  'algorithms/on-node-threading.md':            'algorithms/on-node-threading.md',
  'algorithms/mixed-precision-kernels.md':      'algorithms/mixed-precision-kernels.md',
  'algorithms/measuring-solver-accuracy.md':    'algorithms/measuring-solver-accuracy.md',
  'algorithms/accumulation-configurations.md':  'algorithms/accumulation-configurations.md',
  'algorithms/idr-s.md':                        'algorithms/idr-s.md',
  'numerical/index.md':                         'numerical/index.md',
  'numerical/summation-order-in-cholesky.md':   'numerical/summation-order-in-cholesky.md',
  'numerical/householder-reflector-forms.md':   'numerical/householder-reflector-forms.md',
  'algorithms/klu.md':                          'algorithms/klu.md',
  'algorithms/nested-dissection.md':            'algorithms/nested-dissection.md',
  'algorithms/matrix-functions.md':             'algorithms/matrix-functions.md',
  'algorithms/sylvester.md':                    'algorithms/sylvester.md',
  'algorithms/sqrtm.md':                        'algorithms/sqrtm.md',
  'algorithms/logm.md':                         'algorithms/logm.md',
  'algorithms/frechet.md':                      'algorithms/frechet.md',
  'algorithms/expm-multiply.md':                'algorithms/expm-multiply.md',
  'algorithms/simd-exp.md':                     'algorithms/simd-exp.md',
  'algorithms/gemmt.md':                        'algorithms/gemmt.md',
  'algorithms/gemmt-origins.md':                'algorithms/gemmt-origins.md',
  'algorithms/givens-householder-history.md':   'algorithms/givens-householder-history.md',
  'algorithms/givens-householder-pictures.md':  'algorithms/givens-householder-pictures.md',
  'algorithms/givens-householder-study.md':     'algorithms/givens-householder-study.md',
  'algorithms/supernodal-ldlt.md':              'algorithms/supernodal-ldlt.md',

  // ── Benchmarking ────────────────────────────────────────────────
  // The harness README itself is synced from the repo root; see ROOT_FILE_MAP.
  'benchmarks/systems.md':                      'benchmarks/systems.md',
  'benchmarks/i7-12700k.md':                    'benchmarks/i7-12700k.md',
  'benchmarks/ryzen-9-8945hs.md':               'benchmarks/ryzen-9-8945hs.md',
  'benchmarks/jetson-orin.md':                  'benchmarks/jetson-orin.md',
  'benchmarks/arduino-ventuno-q.md':            'benchmarks/arduino-ventuno-q.md',
  // mtl5_bench capability cards, one page per machine, written by
  // benchmarks/publish_platform.cmake (which also adds the entry here).
  'benchmarks/cards/ryzen-9-8945hs-large.md':   'benchmarks/cards/ryzen-9-8945hs-large.md',
  'benchmarks/cards/xeon-e5-2420v2-large.md':   'benchmarks/cards/xeon-e5-2420v2-large.md',
  'benchmarks/cards/i7-12700k-large.md':        'benchmarks/cards/i7-12700k-large.md',
  'benchmarks/cards/arduino-ventuno-q.md':      'benchmarks/cards/arduino-ventuno-q.md',
  'benchmarks/cards/jetson-orin.md':            'benchmarks/cards/jetson-orin.md',
  'benchmarks/cards/ryzen-7-8845hs.md':         'benchmarks/cards/ryzen-7-8845hs.md',
  'benchmarks/cards/i7-12700k.md':              'benchmarks/cards/i7-12700k.md',
  'benchmarks/cards/ryzen-7-2700x.md':          'benchmarks/cards/ryzen-7-2700x.md',
  'benchmarks/cards/ryzen-9-8945hs.md':         'benchmarks/cards/ryzen-9-8945hs.md',
  'benchmarks/cards/xeon-e5-2420v2.md':         'benchmarks/cards/xeon-e5-2420v2.md',
  // The interleave width across the machines (#780), its tables written by
  // benchmarks/interleave_table.py.
  'benchmarks/interleave-width.md':             'benchmarks/interleave-width.md',
  // The column sweep against the row kernel across the machines (#884), its
  // tables written by benchmarks/column_sweep_table.py.
  'benchmarks/column-sweep.md':                 'benchmarks/column-sweep.md',
  // The direct solvers against CHOLMOD and PARDISO (#810).
  'benchmarks/direct-solver-references.md':     'benchmarks/direct-solver-references.md',
  // Analyses moved out of systems.md (#799).
  'benchmarks/cache-blocking-ab.md':            'benchmarks/cache-blocking-ab.md',
  'benchmarks/register-tile-sweep.md':          'benchmarks/register-tile-sweep.md',
  'benchmarks/run-contract.md':                 'benchmarks/run-contract.md',
  // Wall-clock tracking of main on the machines (#944), written by
  // benchmarks/tracking/track_sessions.py page.
  'benchmarks/tracking.md':                     'benchmarks/tracking.md',
  // The device backends against the host (#1034), written by
  // benchmarks/platform/backends_page.py.
  'benchmarks/backends.md':                     'benchmarks/backends.md',
  // The unified-memory machines' CPUs against the i7-12700K (issue 1034),
  // written by benchmarks/platform/cpu_page.py.
  'benchmarks/unified-memory-cpus.md':          'benchmarks/unified-memory-cpus.md',
  // OpenBLAS's factorizations slower on 8 threads than 1 on the Ryzen 9 (issue 1063).
  'benchmarks/lapack-thread-scaling.md':        'benchmarks/lapack-thread-scaling.md',
  // One 128 x 1024 x 128 product and three, cold as an application runs them, on the
  // i7, the Jetson Orin Nano and the IQ8275 (issues 1222, 1223, 1224).
  'benchmarks/small-gemm-e2e.md':               'benchmarks/small-gemm-e2e.md',
  // The Adreno 623 on Turnip and on Qualcomm's own Vulkan driver (issue 1088).
  'benchmarks/adreno-vulkan-drivers.md':        'benchmarks/adreno-vulkan-drivers.md',

  // ── Design ──────────────────────────────────────────────────────
  'sparse-direct-solvers-design.md':            'design/sparse-direct-solvers.md',
  'position-mixed-precision-acceleration.md':   'design/mixed-precision-acceleration.md',
  'design/expression-template-architecture.md': 'design/expression-template-architecture.md',
  'design/operation-dispatch-architecture.md':  'design/operation-dispatch-architecture.md',
  'design/accelerator-backend-architecture.md': 'design/accelerator-backend-architecture.md',
  'design/iterative-solvers-architecture.md':   'design/iterative-solvers-architecture.md',
  'design/eigensolvers-architecture.md':        'design/eigensolvers-architecture.md',
  'design/smoothers-architecture.md':           'design/smoothers-architecture.md',
  'design/multigrid-architecture.md':           'design/multigrid-architecture.md',
  'design/dense-direct-solvers-architecture.md': 'design/dense-direct-solvers-architecture.md',
  'design/blas-kernel-architecture.md':         'design/blas-kernel-architecture.md',
  'performance/multicore-scaling-investigation.md':  'performance/multicore-scaling-investigation.md',
  'design/parallelization-patterns-and-pitfalls.md': 'design/parallelization-patterns-and-pitfalls.md',
  'design/concurrency-runtime-ownership.md':    'design/concurrency-runtime-ownership.md',
  'performance/issue-297-threading-benchmark-plan.md': 'performance/issue-297-threading-benchmark-plan.md',
  'performance/issue-297-threading-results.md': 'performance/issue-297-threading-results.md',
  'performance/benchmarking-methodology.md':  'performance/benchmarking-methodology.md',
  'performance/cache-blocking-ab-study.md':    'performance/cache-blocking-ab-study.md',
  'performance/ikj-gemm-and-crs-dense.md':     'performance/ikj-gemm-and-crs-dense.md',
  'performance/blocking-and-scheduling-assessment.md': 'performance/blocking-and-scheduling-assessment.md',
  'performance/mc-critical-panels.md':         'performance/mc-critical-panels.md',
  'performance/hardware-expansion-plan.md':    'performance/hardware-expansion-plan.md',
  'performance/arm64-simd-neon-sve.md':        'performance/arm64-simd-neon-sve.md',
  'design/mixed-precision-custom-types-SIMD.md': 'design/mixed-precision-custom-types-simd.md',

  // ── Modernization ──────────────────────────────────────────────────────
  'modernization/advanced-itl-components.md':                  'modernization/advanced-itl-components.md',
  'modernization/mtl4-modernization.md':                       'modernization/mtl4-modernization.md',
  'modernization/element-wise-transcendental-functions.md':    'modernization/element-wise-transcendental-functions.md',
  'modernization/vector-and-insertion-utilities.md':           'modernization/vector-and-insertion-utilities.md',

  // ── Examples ────────────────────────────────────────────────────
  'examples/expression-templates.md':    'examples/expression-templates.md',
  'examples/numerical-examples.md':      'examples/numerical-examples.md',
  'examples/ukf-cholesky-vs-ldlt.md':   'examples/ukf-cholesky-vs-ldlt.md',
  'examples/gmres-restart.md':          'examples/gmres-restart.md',
  'examples/circuit-matrix-klu.md':     'examples/circuit-matrix-klu.md',
  'examples/sparse-visualization.md':   'examples/sparse-visualization.md',
  'examples/accurate-sum-dot.md':       'examples/accurate-sum-dot.md',
  'examples/zero-copy-overlay.md':      'examples/zero-copy-overlay.md',

  // ── Generators ──────────────────────────────────────────────────
  'generators/strengthen-LA-tests-with-generator-matrices.md': 'generators/strengthen-tests.md',
  'generators/tier1-2-matrices.md':                            'generators/tier1-2-matrices.md',
  'generators/tier3-spectral-control.md':                      'generators/tier3-spectral-control.md',
  'generators/ill-conditioned.md':                             'generators/ill-conditioned.md',
};

// ── Root files (relative to repo root) ────────────────────────────
// The benchmark harness README lives next to the code it documents
// (benchmarks/), so it is synced from the repo root rather than docs/.
const ROOT_FILE_MAP = {
  'CHANGELOG.md': 'changelog.md',
  'CONTRIBUTORS.md': 'contributing/contributors.md',
  'CODE-OF-CONDUCT.md': 'contributing/code-of-conduct.md',
  'benchmarks/README.md': 'benchmarks/index.md',
};

// ── Link lookup ───────────────────────────────────────────────────

function buildLinkLookup() {
  const lookup = {};
  for (const [src, dest] of Object.entries(FILE_MAP)) {
    const slug = dest.replace(/\.md$/, '').replace(/\/index$/, '/');
    const url = `${BASE}/${slug.endsWith('/') ? slug : slug + '/'}`;
    lookup[src] = url;
    // Root files (ROOT_FILE_MAP) sit one level above docs/, so a link from one
    // of them into docs/ normalizes with a leading "../docs/". Register that
    // form too, so e.g. benchmarks/README.md can link to a docs/ page with a
    // path that is correct on GitHub *and* rewritten for the site.
    lookup[`../docs/${src}`] = url;
  }
  // Site pages are MDX, copied verbatim; a docs/ page can still link to one
  // by its source path (../site/<section>/<page>.mdx), which GitHub resolves.
  for (const [src, dest] of Object.entries(SITE_FILES)) {
    const slug = dest.replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '$1');
    lookup[src] = `${BASE}/${slug === '' || slug.endsWith('/') ? slug : slug + '/'}`;
  }
  for (const [src, dest] of Object.entries(ROOT_FILE_MAP)) {
    const slug = dest.replace(/\.md$/, '').replace(/\/index$/, '/');
    lookup[`../${src}`] = `${BASE}/${slug.endsWith('/') ? slug : slug + '/'}`;
  }
  return lookup;
}

const LINK_LOOKUP = buildLinkLookup();

// ── Transforms ────────────────────────────────────────────────────

function rewriteLinks(content, srcRelative) {
  const srcDir = posix.dirname(srcRelative);
  // Match ](path.md) and ](path.md#anchor), or .mdx for a site page; the path
  // is resolved via the link lookup and a trailing #section anchor (if any) is
  // preserved verbatim, so cross-page section links survive the rewrite
  // instead of 404-ing.
  return content.replace(/\]\(([^)#]+\.mdx?)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (target.startsWith('http://') || target.startsWith('https://')) return match;
    const resolved = posix.normalize(posix.join(srcDir, target));
    const url = LINK_LOOKUP[resolved];
    return url ? `](${url}${anchor})` : match;
  });
}

function extractTitle(content) {
  const match = content.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : 'Untitled';
}

function stripFirstHeading(content) {
  return content.replace(/^#\s+.+\n*/m, '');
}

function rewriteImagePaths(content) {
  // Source pages use a relative "../img/..." path so the images also render in
  // GitHub's raw markdown view (relative to docs/<section>/). Collapse any
  // leading "../" segments to the site-absolute "/mtl5/img/..." for the built
  // site. A bare "img/..." (older convention) is still accepted via the * .
  return content
    .replace(/\]\((?:\.\.\/)*img\//g, `](${BASE}/img/`)
    .replace(/```bib/g, '```text');
}

function addFrontmatter(content, srcRelative, editPath) {
  const title = extractTitle(content);
  let body = stripFirstHeading(content);
  body = rewriteImagePaths(body);
  body = rewriteLinks(body, srcRelative);
  const safeTitle = title.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  // A capability card sits in the sidebar's "Capability cards" group, where
  // its machine name is label enough (#799).
  const card = srcRelative.match(/^benchmarks\/cards\/([a-z0-9.-]+)\.md$/);
  const sidebar = card ? `sidebar:\n  label: "${card[1]}"\n` : '';
  return `---\ntitle: "${safeTitle}"\n${sidebar}editUrl: "${EDIT}/${editPath}"\n---\n\n${body}`;
}

// A site page keeps its own frontmatter; add the editUrl unless it sets one.
function addEditUrl(content, editPath) {
  // Astro accepts frontmatter after a UTF-8 BOM; keep the BOM in front.
  const bom = content.startsWith('\uFEFF') ? '\uFEFF' : '';
  const text = content.slice(bom.length);
  const fm = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  // editUrl as a top-level key, bare or quoted.
  if (!fm || /^(['"]?)editUrl\1[ \t]*:/m.test(fm[1])) return content;
  return bom + text.replace(/^---\r?\n/, (open) => `${open}editUrl: "${EDIT}/${editPath}"${open.slice(3)}`);
}

// ── File operations ───────────────────────────────────────────────

function writeOut(destRelative, content) {
  const destPath = join(OUT, destRelative);
  mkdirSync(dirname(destPath), { recursive: true });
  writeFileSync(destPath, content);
}

function syncMarkdown(srcPath, srcRelative, destRelative, editPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return;
  }
  const content = readFileSync(srcPath, 'utf-8');
  writeOut(destRelative, addFrontmatter(content, srcRelative, editPath));
}

function copySitePage(srcPath, destRelative, editPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return;
  }
  const content = readFileSync(srcPath, 'utf-8');
  writeOut(destRelative, addEditUrl(content, editPath));
}

// ── Main ──────────────────────────────────────────────────────────

// Clear stale Astro data store cache
const astroCache = join(import.meta.dirname, 'node_modules', '.astro');
if (existsSync(astroCache)) {
  rmSync(astroCache, { recursive: true });
}

// Wipe the entire output directory — it's 100% generated
if (existsSync(OUT)) {
  rmSync(OUT, { recursive: true });
}
mkdirSync(OUT, { recursive: true });

console.log('Syncing docs/ → docs-site/src/content/docs/ ...');

// 1. Copy site pages (MDX with components, already have frontmatter)
for (const [src, dest] of Object.entries(SITE_FILES)) {
  copySitePage(join(DOCS, src), dest, `docs/${src}`);
  console.log(`  site: ${src} → ${dest}`);
}

// 2. Sync docs/ markdown files (add frontmatter, rewrite links)
for (const [src, dest] of Object.entries(FILE_MAP)) {
  syncMarkdown(join(DOCS, src), src, dest, `docs/${src}`);
  console.log(`  sync: ${src} → ${dest}`);
}

// 3. Sync repo-root files
for (const [src, dest] of Object.entries(ROOT_FILE_MAP)) {
  syncMarkdown(join(REPO, src), `../${src}`, dest, src);
  console.log(`  root: ${src} → ${dest}`);
}

// 4. Copy images to public/ (served as static assets at /mtl5/img/)
const PUB = join(import.meta.dirname, 'public');
const imgSrc = join(DOCS, 'img');
const imgDest = join(PUB, 'img');
if (existsSync(imgSrc)) {
  mkdirSync(imgDest, { recursive: true });
  cpSync(imgSrc, imgDest, { recursive: true });
  console.log('  Copied docs/img/ → public/img/');
}

console.log('Done.');
