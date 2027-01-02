# Hosting the viewer at cells.eidosoma.ai, and an API for its data

Status: **a review for the owner, 19 November 2026, with the owner's answers of the same day.**
Sections 1 to 8 are the review as it was written: they recommend kinds of service and the
properties that matter; where a product is named, it is an example, not a choice, and nothing
about it was checked. **Section 9 records what the owner then decided, and what each decision
changes in the sections before it; where the two differ, section 9 stands.** Nothing is set up,
bought or deployed yet. It is tooling: the viewer runs no engine model, so by the project's rules
this work needs the owner's explicit approval as tooling.

The numbers are measured on the staged folder of **Version 47**, the last published page (8
species), unless they are marked otherwise. The branch's head (f6e8e391) adds the frog, the ninth
species; its figures are read from `tools/references/fetches.json` and `docs/XENOPUS.md`, not
measured, because no staged folder holds it yet. Compression was measured on every file of the
staged folder (Node's own zlib: gzip at levels 6 and 9, brotli at qualities 5 and 11). **Gzip**
and **brotli** are the two ways browsers accept files compressed: the server sends the smaller
form and the browser unpacks it, with no change to the file itself.

**Measured since, on the staged folder of Version 48** (published 19 November 2026, with the
frog; gzip level 6, brotli quality 11): 467 files, 168.3 MB raw, 58.2 MB with gzip (34.6%), 45.0 MB
with brotli (26.7%). The page is 5,059,860 bytes raw, 879,407 with gzip and 593,925 with brotli.
The frog's eight files are 12.1 MB raw, 1.7 MB with gzip and 1.2 MB with brotli. The headline
numbers below were also measured a second time, by another script, and agree.

## In short

- **Since 21 December 2026 (section 12):** each file a page fetches stands in a store the releases share, at an address
  made of its content, so that a file that does not change between releases keeps its address and stays in a reader's
  cache; the server needs nothing new for it.
- **Decided since (section 9):** the site is served from a machine of the project's own, in a
  container the owner sets up, not from a rented store; releases are marked by tags in the
  repository; the site serves three.js and the fonts itself; and the API's only user, for now,
  is the viewer. The three points below are the review's own, as it was written.
- **Host** the staged folder as a static site: files in object storage behind a content delivery
  network, each release in a folder of its own that never changes, and a small root page that
  names the current release. A release is one command from the staged folder; a rollback is
  rewriting that root page.
- **Build** once. The artifact and the site are published from the same staged folder, byte for
  byte; the site adds only a document wrapper, a base address and a short host profile, each
  written by a tool and held by a test.
- **The API starts as files.** Document the files the site already serves (each already carries a
  versioned `format`), add an index of what exists, JSON Schemas for the formats, open
  cross-origin reads and a written promise of what will not change. Add a read-only service only
  when the queries outgrow files built ahead of time. Leave runs on request to the engine's owner.

Three measured numbers drive most of the choices:

| | Raw | gzip (level 6) | brotli (quality 11) |
| --- | ---: | ---: | ---: |
| One release: the page and 458 files beside it | 155.5 MB | 56.5 MB (36.3%) | 43.8 MB (28.2%) |
| A first visit to the opening view (page, three.js, the planarian's loop; fonts not counted) | 5.15 MB | 1.02 MB | 0.75 MB |
| The run files, three quarters of the bytes (341 files) | 114.5 MB | 49.1 MB (42.9%) | 38.3 MB (33.5%) |

A first visit costs about a fifth of its raw size when the host compresses; of the 1.02 MB, the
site itself would send 0.85 MB (0.61 MB with brotli), and three.js comes from cdnjs. The runs
compress worst because their numbers are binary arrays written as **base64** (binary bytes spelt
out in 64 letters and signs, a third larger) inside JSON. And the project
publishes often: `artifacts.json` records 69 versions from 14 to 19 November 2026, between 5 and
23 a day, and in four of the last five publishes only 4.3 to 8.9 MB of the 155 MB changed.

---

## 1. What is being hosted

**In brief.** The site would serve exactly what the artifact serves: one page of 4.3 MB that
carries the viewer's code and its scene, and 458 data files beside it, 155.5 MB in all. Compression
would cut what a visitor downloads about five-fold on a first visit. The artifact host's limits
shaped how the files are cut, but nothing in them stops the same files working on a site of their
own.

### The files, by kind (Version 47, measured)

| Kind | Files | Raw bytes | gzip 6 | brotli 11 | Fetched |
| --- | ---: | ---: | ---: | ---: | --- |
| The page (`cells-architecture.html`) | 1 | 4,341,505 | 813,995 (18.7%) | 582,170 (13.4%) | every visit |
| Runs and their parts (`runs/`) | 341 | 114,486,668 | 42.9% | 33.5% | when a run or a layer is shown |
| Species' own proteins (`proteins/<species>/`) | 70 | 31,144,309 | 15.7% | 11.6% | when a species' proteins are shown or searched |
| Machine shapes (`shapes/`) | 21 | 3,085,131 | 34.8% | 25.5% | at a machine's Shape level |
| Machine benches (`catalogue/`) | 8 | 1,632,066 | 12.0% | 8.8% | when a species' bench is shown |
| The assembly's runs (`models/gard/`) | 2 | 275,894 | 37.0% | 31.4% | the assembly's view |
| Stills of the landing's cards (`stills/`, JPEG) | 14 | 277,203 | 96.3% | 95.1% | near the screen on the landing |
| The landing's cards (`cards.json`) | 1 | 164,078 | 14.3% | 11.5% | the Experiments landing |
| A machine's closer view (`machines/`) | 1 | 64,963 | 22.6% | 19.1% | "Look closer" |
| **All** | **459** | **155,471,817** | **56,494,242** | **43,809,266** | |

Gzip at level 9 gains almost nothing over level 6 (36.2% against 36.3%). Brotli at quality 11 is
about a fifth smaller than gzip; quality 5, the kind of setting a server uses when it compresses as
it sends, sits between them (33.4%). The pictures are JPEG already and do not compress.

The median file is 256 KB and nine in ten are under 775 KB. The largest are the page (4.3 MB;
5.06 MB at head) and the species' search files (`names.json`, up to 1.8 MB; the frog's is 2.7 MB at
head). With the frog, a release would hold 467 files: its shelves, six members' files and its names
file, about 12 MB more, by `docs/XENOPUS.md`.

**What is inside the page.** The page is self-contained apart from three.js and two web fonts:

| Part | Raw | gzip 6 | brotli 11 |
| --- | ---: | ---: | ---: |
| The scene, a JSON block (its largest part, `entities`, is 1.6 MB) | 2,406,573 | 297,714 | 184,228 |
| The viewer's code, one module script, not minified (the site's is since 28 December 2026, section 12) | 1,928,664 | 513,966 | 397,895 |
| The page's style | 5,482 | | |

Minifying the code (esbuild's own option, measured on the head's code) takes it from 1.86 MB to
1.12 MB, and from 501 KB to 371 KB gzipped: about 130 KB less on every first visit, on either
host. That is independent of where the page is hosted.

**Loaded from elsewhere on every visit:** three.js from cdnjs (0.170.0: 691,648 bytes; 172,158
gzipped, 139,117 brotli, measured on the same file in `node_modules`; since 29 December 2026
0.188.0, whose two files cdnjs sends in 291,362 with brotli, for it holds the larger one as its
makers wrote it; the site sends its own in 166,214), and the Inter and Space
Grotesk fonts from Google Fonts (a style sheet and its font files, not measured). These are the
only requests to other parties; they matter for privacy (section 6).

### What a first visit to each tab fetches

The page is fetched at every address. Beside it:

| Address | Fetched beside the page | Raw | gzip / brotli | Basis |
| --- | --- | ---: | ---: | --- |
| Scope, the site's first entry | the planarian's looping run and the parts its flux draws, about 5 files | about 120 KB (bound 133,000) | about 33 KB / 27 KB | the fetch budget, and the five files the flux draws, from the code |
| Experiments landing (`lens=experiments`) | `cards.json` (the cards' faces) and the first band's two stills | 141,289 (3 files; bound 156,000) | 89,777 / 87,175 | raw measured by `fetches`, 20 November 2026, the cards split into faces and details; compressed, summed from a staged release's `.gz` and `.br` copies, the stills sent as they are; the faces are 67,327 of it raw, and 15,815 / 13,213 compressed (the cards whole were 189,140 the same morning) |
| A card's detail (`select=card:fr1`) | the faces, `cards.details.json` (every card whole, once) and the stills near the screen | 347,697 (5 files; bound 383,000, and 422,000 since 22 December 2026, when it measured 383,578 in 6 files) | 136,632 / 128,950 | raw measured by `fetches`, 20 November 2026; compressed, summed the same way; the details are 186,709 raw, and 27,156 / 22,076 compressed |
| The tumour tissue's card (`part=gap-junction-tissue-sheet`) | the sheet's and the line's runs and parts | 2,817,063 (10 files) | not measured | measured by the gate |
| The assembly (`example=gard`) | its two files | 275,894 | 102,181 / 86,765 | the fetch budget, and file sizes |
| A single run of the networks | its own file | under 40,000 | | the fetch budget |
| Machines, planarian | the planarian's bench | 313,297 | 23,697 / 17,575 | from the code (`machines_card.js`) and file sizes, not measured in a browser |
| Proteins, planarian | its shelves as the tab opens, whichever of its two modes is drawn (`setMode` in `proteins.js`); a family's members' file (up to 1.1 MB) when one opens; the names file (1,127,815) when the search is used | 640,492 | 121,890 / 87,567 | from the code and file sizes, not measured in a browser |
| Engine, Laws | nothing | 0 | | from the code, not measured |

A first visit to Scope therefore moves 5.15 MB raw (the page, three.js, the run), 1.02 MB with
gzip and 0.75 MB with brotli, not counting the fonts, in about ten requests (the page, three.js,
the font style sheet and its font files, about five run files). The page never fetches every experiment at once:
`tools/check_fetches.mjs` holds each address to `tools/references/fetches.json`.

### What the artifact host forces today, and what a site of our own would not

| The artifact host | What it led to | On a site of our own |
| --- | --- | --- |
| At most 511 files and 256 MB in a version, and 255 files and 64 MB in one publish | A full set goes up in several uploads (`tools/stage_publish.py` orders removals first and counts every upload). The parts of a run are packed into one or two files (`parts_together`, 341 files for 112 runs). Members of the largest catalogues are cut 2,000 to a file, the frog's 6,000, "since the page holds at most 511" (`docs/XENOPUS.md`). The machines' shapes, one file a machine in the tree, are published in packs by source and group under 400 KB each (104 shapes in 46 files, 13 December 2026: `schema/MACHINE_SHAPES.md`) | No practical limit on files. The packing can stay as it is (section 3) |
| No query strings: only the outer link's `#name` reaches the page | A view can be linked by its tab's name and nothing finer: a card's detail, a run, a species or a selected part has no shareable link | `?lens=…&select=…&entry=…` work as they do on the local server: the viewer already reads them and writes them back |
| Unknown compression | The page could not be measured as delivered; budgets are in raw bytes | Compression is set, and checked in the read-back |
| Scripts only from a short list of CDNs; fonts from Google Fonts | three.js from cdnjs; the fonts from Google | three.js and the fonts could be served by the site itself |
| The host wraps the page in a document of its own (a short head read back each time) | `tools/lib/build_page.mjs` copies that wrapper for local previews (`wrap`) | The same wrapper, written by the release tool |
| A link can be updated only from the account that published it | The page has stood at more than one link; `artifacts.json` records them | One address, kept |
| Its own response headers and content policy | The page is checked locally under an approximation of the frame's policy; the real frame's policy is checked only by eye | The site sets its own headers (section 6) |
| Private by default, shared from its own menu | | Public by default, unless the owner wants it otherwise |

One measurement is worth keeping for later. In a sample of 35 of the 341 run files, 94.6% of the
bytes are the base64 text of the arrays. Served as raw binary beside the same files' other text,
the sample would compress to 4.6 MB with gzip and 3.0 MB with brotli, where the JSON files
compress to 5.2 MB and 4.0 MB: 11% to 25% less on the wire. That would need a new packaged format,
so it is an option, not a step.

---

## 2. Hosting cells.eidosoma.ai

**Recommendation.** Serve the staged folder as a static site: the files in object storage behind a
content delivery network, each release under a folder of its own that never changes
(`/r/v48/`), and a root page that names the current release. A release is one command run on the
machine that made the staged folder; rolling back is rewriting the root page, in seconds. Pick a
provider whose network compresses JSON files of up to about 5 MB as it sends them, or that serves
compressed copies the release uploads beside the files.

Terms used here. **Object storage** keeps files ("objects") under names, behind an interface for
uploading and listing them. A **content delivery network (CDN)** is a set of servers near visitors
that keeps copies of the files and answers for them. The server the CDN fetches from is the
**origin**. **Egress** is the bytes sent out to visitors, which most providers charge for. A file
that **never changes** can be cached by browsers and the CDN for a year, so a repeat visit costs
almost nothing.

### One fact shapes every option

**A release cannot be built from the repository alone.** The run files are remade from the
engine's frozen evidence, which is not in git (`out/runs/` is ignored; README, "From a fresh
checkout"); the scene is extracted from a checkout of the engine at a reviewed revision; and the
members' and names files are written by the page builder. So "deploy from the repository" means,
for every option, **build and stage on the machine that has the evidence, then upload the staged
folder.** A platform that builds the site from git on its own servers cannot make this site. This
also decides who can deploy (section 6).

### The options

**A. Object storage behind a CDN.** The release tool uploads the staged folder under `/r/<id>/`
and then rewrites the root page. Examples of the kind: a cloud provider's storage with its CDN in
front, or a CDN company's own storage.

**B. A static-site platform, fed a prebuilt folder.** The platform's command-line tool uploads the
folder as a "deploy"; the platform keeps every deploy, can put any earlier one back, gives each
one a preview address, compresses and sets headers from a file in the folder. Examples of the
kind: Netlify, Cloudflare Pages, Vercel, GitHub Pages. What is said of the kind here (keeping
every deploy, preview addresses, which headers a site may set) is typical of the kind and is to be
verified for any one platform; none was looked up for this review.

**C. A small server of our own**, a virtual machine or a container running a web server (Caddy and
nginx are examples) with a CDN in front, serving the folder and choosing between precompressed
copies itself.

| Criterion | A. Storage and CDN | B. Static-site platform | C. Own server |
| --- | --- | --- | --- |
| Release in one step from the staged folder | Yes: one script (upload, check, move the pointer) | Yes: the platform's upload command | Yes: copy the folder and switch a link on the server |
| Versioned releases that never change, at our own address | Yes: `/r/<id>/` folders stay | Typically each deploy is kept at the platform's own preview address, not under our domain (to verify). Keeping older releases under `/r/` would then mean uploading them again in every deploy, which multiplies files | Yes |
| A "latest" pointer and instant rollback | Rewrite the root page (seconds, plus clearing it from the CDN's cache) | Built in: put an earlier deploy back | Switch a link |
| Compression | Depends on the CDN: check which types and sizes it compresses as it sends (our files reach 5.1 MB), or upload compressed copies with the right headers | Usually automatic; check the size limit | Full control: compress once at release, serve the copies |
| Headers (cache, content policy, cross-origin) | Per file at upload, or by CDN rules | From a headers file in the folder | Full control |
| Real addresses (query strings, later paths) | Query strings: yes. Paths: a rewrite rule at the CDN | Query strings: yes. Paths: a rewrite rule in the platform's file | Yes |
| File-count limit | None in practice | Per deploy: look up the platform's limits against 467 files, a largest file of 5.1 MB and 168 MB a deploy | None |
| Cost drivers | Storage per GB-month, egress per GB, requests | Often a plan with a bandwidth allowance: look up the allowance and what happens past it | The machine's rent, plus CDN egress |
| Operations burden | Low to medium: storage policy, CDN rules, certificate, one script | Lowest: the platform does certificates, caching and rollback | Highest: updates, certificates, uptime, attacks, backups |
| Staging against production | A new release is reachable at `/r/<id>/` before the pointer moves | Preview deploys | A second folder or name |

**Why A.** It is the only option that gives, at once, releases under our own address that never
change, no file limits, full control of headers, and almost no software to keep up. Releases that
never change matter here for the same reason `artifacts.json` exists: a link to a release shows
what was published that day, and the record can say which release a statement was made on. B is
the simpler choice if the owner does not need old releases under our own domain; C only earns its
burden once there is a service to run anyway (Stage 1 or 2), and even then the files are better
served from storage and the server kept for the service.

**What would change this recommendation.** If the chosen provider's CDN will not compress files of
this size and cannot serve uploaded compressed copies, choose another provider, or C. If a
platform of kind B turns out to keep older deploys reachable under our own domain, or the owner
wants no cloud account to manage and accepts older releases at the platform's own addresses, B. If
traffic turns out large enough that egress prices dominate, compare a flat-rate plan.

### The layout

```
/index.html                       the pointer: a copy of the current release's root.html
/r/v48/index.html                 the release's page, wrapped as the artifact host wraps it
/r/v48/root.html                  the same page with <base href="/r/v48/">, to be copied to /index.html
/r/v48/runs/…  proteins/…  …       the files, at the same paths as beside the artifact
/r/v48/release.json               what the release is (section 4)
/r/v47/…                          the release before, unchanged
/formats/<format>/<major>.schema.json   the formats, once Stage 0 exists
```

Every file the page fetches is addressed relative to the page (`loadBeside` in
`src/lenses/protein_shelves.js`, `loadRun` and `loadPart` in `src/replay/source.js`, the cards and
stills in `src/ui/landing.js`). So the page at `/r/v48/` works with no change, and the root page
works with one line more, a `<base href="/r/v48/">`, which sends its fetches to the release it
came from. That matters: a visitor who opened the page an hour before a release keeps fetching
the files of their own release, which still exist, and never a mix of two. A base address also
changes how the page's own relative addresses resolve. A search of the viewer's code found one
place that must change (section 3) and no other: no link to an anchor, no link made of a query
alone, and no SVG reference to a fragment (`url(#…)`, `<use>`), which browsers have not always
resolved alike under a base address. A few click scenarios on the root page must confirm it
(section 4).

Two other ways to make the pointer, weighed and not recommended: a redirect from `/` to
`/r/v48/` (simplest, but every address a visitor copies names a release), and a CDN rewrite of `/`
to the current release without a base address (clean addresses, but an open page would then fetch
the next release's files after a release).

### Headers

| Path | Cache-Control | Also |
| --- | --- | --- |
| `/r/<id>/*` | `public, max-age=31536000, immutable` | the right content type; compression for HTML, JSON and JavaScript |
| `/index.html` (the pointer) | `no-cache` for browsers (they ask each time and get a short "not modified" while it is current); at the CDN a short time, or until the release clears it | the content policy (section 6) |
| `/formats/*` | `public, max-age=86400` | |

Data files under `/r/` also get `Access-Control-Allow-Origin: *` once Stage 0 exists (section 5).
The CDN should ignore the query string when it looks a page up, so that `?lens=engine` and
`?lens=laws` share one cached copy of the page; the page reads the query itself.

### Addresses

Query strings first: the viewer already reads `lens`, `select`, `entry`, `species`, `run`, `part`,
`example`, `machine`, `slow` and more, and writes `select=` and `entry=` back with
`history.replaceState` (`src/ui/viewer.js`). On the site, a card's detail
(`?lens=experiments&select=card:<id>`) becomes a link that can be sent. Path-style addresses
(`/experiments/e07-v1`) need a rewrite rule that serves the page for those paths, and the base
address above; leave them until someone needs them. A link that shows its own picture and title
when it is pasted into a chat or a post needs a page per address with its own tags, made at
release or by a function at the edge; also later.

### Cost drivers (measured; no prices)

| Quantity | Value | What to look up |
| --- | --- | --- |
| Stored per release | 155.5 MB (168 MB with the frog); compressed copies add 56.5 MB (gzip) and 43.8 MB (brotli) if uploaded | price per GB-month |
| Releases | 69 in 6 days (14 to 19 November 2026), 5 to 23 a day | |
| Changed per release | 4.3 to 8.9 MB in four of the last five (Version 43 re-packed 200 files, 97 MB) | whether the store copies an object within itself without charge, so that only changed files are uploaded |
| Per first visit | about 1.0 MB with gzip, 0.75 MB with brotli, 5.15 MB if nothing is compressed; of it the site's own share (the page and the run files) is 0.85 MB with gzip, 0.61 MB with brotli, 4.46 MB raw, and three.js comes from cdnjs | price per GB of egress |
| Requests per first visit | about 10 (page, three.js, the font style sheet and font files, about five run files) | price per million requests |
| A visitor or crawler that fetches everything | 155.5 MB raw, 56.5 MB gzip, 43.8 MB brotli | whether the provider offers a hard spending cap, or only alerts |

Kept whole, every release costs 155 MB of storage: at five releases a day, as on 19 November, about
0.8 GB a day; at 23, as on 17 November, about 3.6 GB. Two ways to bound it, for the owner to choose: keep the last N releases and every
release that was announced or tagged, removing the rest after a stated time; or store each
distinct file once and map releases to files, which needs a function at the edge and is worth
building only if every release must be kept forever.

### Staging and production

A release is reachable at `https://cells.eidosoma.ai/r/<id>/` as soon as it is uploaded, before the
pointer moves. That address is the staging: the gate's looks are made there, then the pointer
moves. A separate staging name (`staging.cells.eidosoma.ai`, its own pointer over the same
releases) is optional. Release pages under `/r/` should carry `X-Robots-Tag: noindex` and point to
the root as canonical, so that search engines list one page.

---

## 3. One build, two targets

**Recommendation.** Keep one export and one staged folder. The site's release is made from that
folder by a tool that adds a document wrapper, a base address and a short host profile, and
changes nothing else of it; a test holds that the page inside is the artifact's page byte for byte.
The site keeps the artifact's packing of files, so its read-back is file-by-file identity (and,
since 11 December 2026, a release also carries the replay packages the site's list names, which
the artifact does not, each file of them in its `release.json` too: section 11), and the page
learns what its host allows from the host profile, never by looking at its own hostname.

```
npm test → npm run export → npm run stage -- --new out/publish-vN   (as today)
                                   │
                ┌──────────────────┴───────────────────┐
         the artifact: uploads              the site: tools/stage_site (new) writes
         from the staged folder             out/site-vN/r/vN/  (the files, index.html, root.html, release.json)
         (as today)                         then tools/release_site (new) uploads, checks, moves the pointer
```

### What differs between the two

| | Artifact | Site | Where it is made |
| --- | --- | --- | --- |
| Document around the page | Added by the host | `wrap()` of `tools/lib/build_page.mjs`, which already copies the host's wrapper | the site's staging |
| Addresses | `#name` only | query strings and `#name` | nothing: the viewer handles both |
| File packing | the 511-file packing | **the same** | the export, once |
| three.js | cdnjs | cdnjs at first; later, optionally, the site's own copy (below) | |
| Fonts | Google Fonts | Google Fonts at first; later, optionally, the site's own copies (section 6) | `src/page.html` |
| Base address | none | `<base href="/r/vN/">` in the root page only | the site's staging |
| Host profile | none | one small JSON block (below) | the site's staging |
| Content policy | the frame's | the site's own headers | the release tool |
| `<meta name="claude:viewport-fit-sides">` in `src/page.html` | meant for the host | ignored by browsers | nothing |

**Absolute paths.** None in the page but three: the cdnjs address of three.js, the Google Fonts
style sheet, and links out to public databases, which are the same on both hosts. `THREE_LOCAL`
(`/vendor/three.module.min.js`, and the file it imports beside it) is the local server's alone. Every file beside the page is fetched
by a path relative to it.

**Keep the packing.** The site could cut files more finely (no 511 limit), but every byte that
differs between the two targets is something that can drift and must be checked twice. The cuts
cost little: the frog's members' files of 6,000 proteins are 1.0 to 1.6 MB raw and 118 to 204 KB
gzipped, by `docs/XENOPUS.md`. Re-packing is worth it only where a measured visit gains, and then
it should change the export for both targets.

**How the page learns its host.** Not by its hostname, which would grow two code paths. The site's
staging writes one block into the page, and the artifact page has none:

```html
<script type="application/json" id="cells-host">
{"format": "cells.visualizer.host@1", "release": "v48", "links": "query", "api": null}
</script>
```

The viewer reads capabilities from it: `links` says whether an address with a query string can be
shared (offer "Copy a link to this view" only then), `api` where a Stage 1 service answers (none
on the artifact), `release` what to show in the page's stamp, and `packages` (since 11 December
2026, section 11) where a release holds the replay packages it carries. With no block, the viewer
behaves as on the artifact today, and offers no package. One reader, one set of defaults, one test.

**three.js.** Two ways keep one bundle for both targets: leave it on cdnjs for both (the site's
content policy then names cdnjs), or have the bundle import the bare name `three` and let a small
**import map** (a short JSON block in the page that tells the browser which address a module's
name stands for) say where it comes from (cdnjs on the artifact, the site's own
`/vendor/three/0.170.0/` on the site). Whether the artifact's frame allows an import map is not
known and would have to be tried. Start with cdnjs for both.

### What would change in the viewer

| File | Change | Needed for |
| --- | --- | --- |
| `src/ui/viewer.js` | `setLens` writes the tab with `history.replaceState(null, "", "#" + id)`; under a `<base href>` that relative address resolves to the release's folder and would move the visitor's address. Build it from `new URL(location.href)` with only the hash set, as `writeAddress` already does. Read the host profile; offer a link to the view where `links` is `query` | the pointer page; shareable links |
| `src/lenses/protein_shelves.js`, `src/replay/source.js`, `src/ui/landing.js`, `src/lenses/machine_shape.js` | Nothing while files are addressed relative to the page and the base address is used. If a data root other than the page's folder is ever wanted, one resolver used by every loader, not one per loader | |
| `src/page.html` | The fonts' `<link>`, if the site serves its own fonts (the site's staging may rewrite that one line, held by the test) | privacy |
| `tools/lib/build_page.mjs` | `wrap()` takes the site's extra head (title, description, canonical link); an option to write the host profile; optionally minify (both targets) | the site's staging |
| `tools/stage_site.*` (new) | From the staged folder: `r/vN/index.html` (the page, wrapped), `r/vN/root.html` (the same with its base address, to become the root page), the files as they are, `release.json`, the headers for each path | releases |
| `tools/release_site.*` (new) | Upload to `r/vN/` (copying unchanged files from the previous release inside the store where the store allows it), read back, move the pointer, roll back | releases |
| `tools/check_fetches.mjs` | A mode that serves a staged site folder with compression on (or reads a live release) and records bytes as sent, beside the raw budget | the read-back |
| `tests/` | One test, run in `npm test`: the page inside the site's release equals the staged page, apart from the declared insertions; every file of the release is the staged folder's | no drift |

The standalone file (`npm run export -- --standalone`) is a third target already, and is unaffected.

---

## 4. Releases and checks

**Recommendation.** A site release rests on the same gate as an artifact publish and on the same
staged folder. Its read-back is a listing of the release's folder compared file by file with the
staged folder, plus a check of headers on one file of each kind through the CDN; only then does
the pointer move. Each release that the pointer moves to is recorded in `artifacts.json`, beside
the artifact's versions, and its commit tagged (those of v61 to v77 were recorded from their tags
on 1 January 2027).

### A release, step by step

1. **The gate, as today** (README, "Publishing"): a clean copy of the branch's head, `npm test`,
   the click suite (`npm run check:all`), `npm run export`, `npm run stage`. For `/r/vN/` the site
   adds no gate of its own: it serves the same bytes. The root page is the one variant that
   differs (its base address changes how relative addresses resolve), so a few click scenarios
   run on it in the site's layout, served locally: a tab pressed, a card's detail opened and
   closed, a species chosen, a family opened, a still coming into view. They run before the first
   release and again whenever the viewer's address code changes.
2. **Stage the site** from that folder (`tools/stage_site`), which refuses a folder that holds
   anything the export did not list (as `tools/stage_publish.py` does) and runs the identity test.
3. **Upload** to `/r/vN/`. A release folder is written once: the tool refuses to write into a
   release that exists.
4. **Read back, before the pointer moves:**
   - list `/r/vN/` from the store, with sizes and checksums, and compare it with the staged folder:
     the same paths, the same bytes, nothing more;
   - fetch through the CDN, asking for compression, the page and one file of each kind (a run, a
     part file, shelves, members, names, a bench, a shape, a still, the cards) and check the
     status, content type, compression, cache header, cross-origin header and, for the page, the
     content policy; decompress and compare each with its staged file;
   - load `/r/vN/` and the addresses of the fetch budget with the fetch check in its site mode, and
     record bytes as sent as well as raw.
5. **Looks by eye** at `https://cells.eidosoma.ai/r/vN/` and a few addresses with query strings
   (a card's detail, a species, a run), as the publish notes record looks today.
6. **Move the pointer**: copy `/r/vN/root.html` to the root `index.html`, clear it from the CDN,
   then fetch `/` and check that it names `vN`.
7. **Record**: a `site` entry in `artifacts.json` with the release id, the date, the viewer commit,
   the engine revision the map reads, the staged folder it came from (the same folder the
   artifact's version names, when both are published), the gate, file count and bytes, the
   read-back's result, the release the pointer moved from, and what was looked at.

`release.json` in each release carries the same facts in machine-readable form, with each file's
path, format, bytes and checksum, written by the staging tool. It is also the index of Stage 0
(section 5).

### Rolling back

Copy the earlier release's `root.html` (kept in its own release folder, so a rollback needs
nothing from the release machine's disk) to the root `index.html`, clear it from the CDN, check
`/`, and record the move with its reason. Pages already open keep working: their release's files
are still there. Nothing is deleted in a rollback.

### What stays manual

The decision to release; the looks by eye; the command that moves the pointer (kept apart from the
upload, so that an upload never goes live by itself); removing old releases under the retention
rule; and the artifact publish, which stays as it is.

---

## 5. The API, in stages

**Recommendation.** Start with Stage 0: make the files the site already serves a documented,
read-only interface, with an index of what exists, a JSON Schema for each format, open
cross-origin reads and a written promise of what will not change; where a query is common, answer
it with a file built at release. Build Stage 1, a small read-only service, only when queries
outgrow such files; when it comes, prefer a service over a database file built at each release.
Stage 2, runs on request, belongs to the engine's owner, who decides first what may be run.

### Who would use it, and for what

1. **The viewer itself**: searching across species, which today would mean fetching every
   species' names file (6.8 MB raw and 1.5 MB compressed for the six species with one in Version
   47; 9.5 MB raw with the frog's).
2. **Scientists and students** who want what the viewer shows as data: a species' proteins with
   their membrane side, family and the evidence for each; the machines of a species and their
   parts; a run's recorded arrays and events, under the experiment's own names; the standing of
   each experiment as the record words it.
3. **Developers of other tools** who want to link into the viewer or show its data in their own
   pages: stable addresses, the formats and their schemas.
4. **The project's own tools and notebooks**, reading published releases instead of a checkout.
5. **Later, people who want a simulation run** (Stage 2).

Nobody outside is known to be waiting for an API today; that is the owner's to say (section 8).

### Stage 0: the files are the API

Every published file already names its format, which is versioned: `cells.visualizer.replay@1`,
`replay_part@1`, `replay_parts@1`, `species_proteins@1`, `species_protein_members@1`,
`species_protein_names@1`, `machine_bench@1`, `machine@1`, `machine-shape@1`, `assembly_run@1`,
`experiment_cards@1` (since 20 November 2026 `experiment_cards@2`, the cards' faces, and `experiment_card_details@1`,
each card whole, fetched the first time a card's detail is asked for); inside a replay, the engine's own `cells.run_view@1`. Each has a contract
under `schema/`. What is missing is what makes files an interface:

| Needed | Proposal |
| --- | --- |
| Stable addresses | `https://cells.eidosoma.ai/r/<release>/<path>` never changes. The root names the newest release and moves |
| An index of what exists | `/r/<release>/release.json`: every file with its path, format, bytes, checksum and where its sources are; and `/releases.json`, the list of releases with their dates |
| Cross-origin access | A browser lets a page on another site read a file only if the file's response allows it (**cross-origin** access). `Access-Control-Allow-Origin: *` on data files: they are public, need no credentials and the site uses no cookies, so the open setting is safe. Not on the pages |
| A machine-readable description | **JSON Schema** (draft 2020-12), one per format, at `/formats/<format>/<major>.schema.json`, each file's response pointing to it (`Link: <…>; rel="describedby"`). JSON Schema describes documents, which is what static files are; OpenAPI describes operations (paths, parameters, responses) and since version 3.1 uses JSON Schema 2020-12 as it is. So the schemas are written once now, and Stage 1's OpenAPI description refers to the same files |
| A promise about change | Below |

**The promise**, for the owner to adopt or change:

- A release's files never change and are not removed while the release is kept (the retention
  rule says how long).
- Within a format's major version (`@1`), changes only add: new optional fields, new values a
  reader can ignore. Readers must ignore what they do not know.
- Removing or renaming a field, or changing its meaning or unit, is a new major (`@2`), recorded in
  a list of changes, announced in the index, and kept beside the old one for a stated time.
- **Formats are promised; the cutting of files is not.** Names such as `members-03.json` and
  `.parts-2.json` exist because of the artifact's 511 files, and the frog's were cut differently
  for that reason. A reader finds files through the index and the shelves' own `file` and `at`, not
  by guessing names.
- These are the viewer's formats, shaped for drawing (members as rows of columns, quantised arrays
  marked `quantised` that the viewer never prints as numbers). If outside users need a shape of
  their own, publish a separate dataset format then, rather than freezing the viewer's.

**Licences and attribution.** The rule of `tests/licence_classes.test.mjs` already holds every data
record: only permissive sources stand behind a value; a non-commercial source or one with no stated
terms is a pointer in words, never data. The API must carry attribution with the data, and today
only some files carry their sources:

| Carries its `sources` | Does not; where its sources are |
| --- | --- |
| a species' `shelves.json`; a machine's file; the assembly's runs | members' and names files (their species' `shelves.json`); benches (the catalogue's core, inside the page's scene); shapes (the catalogue's sources, from the Protein Data Bank entry each names); runs and parts (Cells' own runs: the project's own terms); `cards.json` (the project's own record) |

So Stage 0 needs, for each file without its own sources, a pointer to the file that holds them
(in the index, and in the file where its format allows an added field), and a stated licence for
the project's own data (runs, cards, shapes, the catalogue's words). Three things the licence test
holds for the page are for the owner to confirm before the data is offered for reuse: the ruling
that a value read from an open database stands on that database's terms even where a restricted
tool computed it (D178); the decision of 18 November 2026 on CDD, which states no terms; and
NCBIfam's share-alike licence, which may require that what is derived from it be offered under the
same terms. The test calls its ruling "the project's rule and not a legal opinion".

**Example.**

```
GET /r/v48/proteins/human/shelves.json
Accept-Encoding: br, gzip

200 OK
Content-Type: application/json
Content-Encoding: br
Cache-Control: public, max-age=31536000, immutable
Access-Control-Allow-Origin: *
Link: </formats/cells.visualizer.species_proteins/1.schema.json>; rel="describedby"

{"format": "cells.visualizer.species_proteins@1", "species": "human", …,
 "sources": [{"name": "UniProt", "release": "2026_04", "licence": "CC BY 4.0",
              "class": "permissive", "cite": "The UniProt Consortium, …", …}, …]}
```

**Limits and abuse.** Static files behind a CDN need little: the CDN absorbs load, and files that
never change are served from its cache. A crawler that takes everything costs 44 to 56 MB of
egress a release if compression is on; publishing one archive of each release for bulk users
(compressed, about that size) is cheaper for everyone than 459 requests. A per-address request
limit at the CDN, set high, guards against a runaway client.

**Answers built at release.** Many of the queries a service would answer are fixed for a release
and are files already, or can be: a family's members are reached through its shelves' `file` and
`at` (19,594 families across the six species that have families in Version 47); the runs of an
experiment are in the scene's catalogue; a machine's parts are in its bench. What is missing is a
search across species: an index cut by the first letters of a gene, a name or an accession, some
hundreds to a few thousand small files, so that a search fetches a few kilobytes and not 1.5 MB
of names files. On
the artifact such files would press on the 511 limit; on the site they cost nothing but storage. A tool that cuts a search index into small files for a static site
exists (Pagefind is an example of the kind); the names files' own rows would be the input.

### Stage 1: a small read-only service

**When.** When a query cannot be answered by a file made at release: free text across all species
with ranking, combined filters (a side, a family and an evidence level at once), or paging through
results whose order the caller chooses. A threshold to watch: when the files one search needs
grow past a few hundred kilobytes compressed (the names files alone are 1.5 MB today, 2 MB with
the frog), or when the questions asked combine filters that cannot be listed ahead of time, a
service is cheaper to keep correct than more files.

**Resources** (all `GET`, all read-only, under `/api/v1/`):

| Resource | Answers |
| --- | --- |
| `/api/v1/releases` | the releases, newest first |
| `/api/v1/species` | each species: its counts, shelves and sources |
| `/api/v1/proteins?q=&species=&side=&family=&limit=&after=` | search and filter across species, paged |
| `/api/v1/species/{species}/families/{family}` | a family and its members, paged |
| `/api/v1/machines?species=` and `/api/v1/machines/{species}/{machine}` | a bench, a machine and its parts with their proteins |
| `/api/v1/experiments` and `/api/v1/experiments/{id}/runs` | experiments with their standing, and their runs, linking to the run files |

Every answer names the release it was read from; `release=` pins one. Paging is by a cursor
(`after=`), with a largest page (for example 100).

**Example** (the row is the human file's own).

```
GET /api/v1/proteins?q=KCNJ2&species=human&limit=20

200 OK
Content-Type: application/json
Cache-Control: public, max-age=300
Access-Control-Allow-Origin: *

{"format": "cells.api.protein_search@1", "release": "v48",
 "query": {"q": "KCNJ2", "species": ["human"], "limit": 20},
 "results": [{"species": "human", "id": "P63252", "gene": "KCNJ2",
              "label": "Inward rectifier potassium channel 2", "side": "in",
              "family": "IPR003271", "units": ["U19"],
              "file": "/r/v48/proteins/human/members-05.json"}],
 "next": null,
 "sources": [{"name": "UniProt", "licence": "CC BY 4.0", "cite": "…", "url": "https://www.uniprot.org/"}, …]}
```

**The options.**

| | Functions at the edge over prebuilt indexes | A small service over a database file built at release | A conventional server with a database |
| --- | --- | --- | --- |
| What it is | Short functions the CDN runs near the visitor, reading index files the release wrote | A small program answering from one read-only database file (SQLite with its full-text search is an example), built by the release tool from the same files and published with the release; Datasette is an example of a ready-made server of the kind | A server process and a database server kept running, loaded from the files |
| To run | Billed per call; no machine | One small machine or a container that sleeps when idle | A machine and a database to keep up, back up and patch |
| To keep correct | The indexes are files of the release, checked like the others; the logic is small but spread over a runtime of the provider's | The database is a file of the release, its contents compared with the files by a test; one release, one database, nothing to migrate | Migrations, loading, drift between the database and the release |
| Good for | Lookups and simple filters | Full-text search, combined filters, paging | Writes: accounts, saved views, runs on request |
| Ties to a provider | Strong | Weak | Weak |

**Recommendation for Stage 1:** the small service over a database file built at each release. It is
correct by construction (the database is made from the release's files and published with them),
it has nothing to migrate, and moving it between providers is moving a container and a file. The
conventional server is for Stage 2, when something has to be written.

**How the viewer uses it, and still works without it.** The viewer asks the service only where the
host profile names one (`api`), and falls back to what it does today when the profile names none or
the service does not answer: the names file of the species shown. The artifact's frame very likely
does not let the page call another site (the local copy of its policy allows connections to the
page's own origin only; the real frame's policy has not been read), so on the artifact the page
keeps its files and its own search, as now.

**Versioning, limits, licences.** The path carries the API's major (`/api/v1/`); responses carry a
format like the files; the same promise as Stage 0. Answers are cached at the CDN by their full
address; a per-address rate limit (a token bucket at the CDN or the service: so many requests a
minute, then `429 Too Many Requests` with `Retry-After`); a largest page size, a longest query,
no regular expressions; a timeout on every query. Each response carries the sources behind its
rows, and nothing from a non-commercial source, or one with no stated terms, is served as data,
exactly as the test holds the files.

### Stage 2: runs on request

Not designed here; this is what it would need and what must be decided first.

**What it needs.** An identity for every caller (no anonymous computing), with a quota each. A
queue of jobs, and workers that run the engine out of process as the project's detached jobs do
today, each in its own unit with a memory cap, a processor share and a time limit, and the engine's
own jobs on the graphics card first. A request names a published experiment definition and values
for a stated list of its parameters, never code, and is validated against a schema before it is
queued. Limits on world size, simulated time and wall time. Each run recorded as the project
records runs: the engine's revision, any uncommitted change and the frozen snapshot. The run view
(`cells.run_view@1`, written by `src/cells/records/run_view.py`) as the contract between the engine
and the viewer, and the packaging the viewer already reads. Endpoints to follow a job (queued,
running, finished, failed, with its log) and to fetch its saved view. Storage with a retention
rule. Cost control: a global cap on concurrent runs, a daily budget, and a switch that stops new
jobs. Workers with no outbound network.

**What the engine's owner decides first.** Which models and experiments may be run on request, and
which of their parameters; whether runs on request use the project's machines or rented ones;
how such a run is labelled (presumably a development run, not judged, in the viewer's ladder of
words); whether its results are public; who may run, and how much. The run-view writer's first
version covers one model family (`resolved_pump_composite@1` over `resolved_pump_tissue@3`, and
`resolved_pump_tissue@3` alone) and refuses the others, so the families offered are bounded by
what it can write.

**A sketch, for illustration only** (names and fields are placeholders, not a design):

| Resource | Does |
| --- | --- |
| `POST /api/v1/runs` | asks for a run: an experiment definition and values for its offered parameters; answers `202 Accepted` with the job's address |
| `GET /api/v1/runs/{job}` | the job's state (queued, running, finished, failed), its place in the queue, its limits and, once finished, its run's address |
| `GET /api/v1/runs/{job}/view` | the saved run view, in the packaged form the viewer reads |

```
POST /api/v1/runs
Authorization: Bearer <a key issued to the caller>
{"experiment": "<a published definition>", "parameters": {"<name>": <value>}}

202 Accepted
Location: /api/v1/runs/<job>
{"format": "cells.api.run_job@1", "job": "<job>", "state": "queued",
 "limits": {"wall_s": …, "memory": "…"}, "engine_revision": "…"}
```

Versioning: the run view's own format (`cells.run_view@1`, and the viewer's packaging of it) is the
contract; the API's major is in its path. Limits: a quota per key, a cap on runs at once and in
the queue, a ceiling on what one run may use. Licences: a run is the project's own output, offered
under the licence the owner chooses for the project's data (section 8), and any value it carries
from a source keeps that source's terms.

---

## 6. Security and privacy

**In brief.** The site would hold no secrets and the repository none of its credentials; only the
release machine would upload, and moving the pointer would be a separate step. The site would set
a strict content policy of its own, open its data to other sites for reading only, count visits
from its own logs without identifying visitors, and be protected from a spike by caching and by
limits on the API.

- **No secrets in the repository.** Upload credentials live on the release machine (or in a
  secret store), never in a file that is committed. Prefer short-lived credentials issued per
  release over long-lived keys. The repository is public: if releases are ever made by continuous
  integration, credentials must never reach builds of outside pull requests.
- **Who can deploy.** The owner, and whoever the owner names. Split the rights: one may write new
  release folders and cannot delete; one may write the pointer; deleting old releases is a third,
  used rarely. Turn on the store's own versioning or deletion protection for `/r/`.
- **Cross-origin rules.** `Access-Control-Allow-Origin: *` on data files and the API's answers,
  which need no credentials; nothing on the pages; no cookies anywhere.
- **Content policy** (a `Content-Security-Policy` header: the list of places a page may load
  scripts, styles, pictures and data from, which the browser enforces; the site's own, stricter
  than the frame's):
  `default-src 'none'`; scripts from the site itself, plus a hash of each inline script computed
  by the staging tool for each release (the boot script and the viewer's module; the JSON blocks
  are not run and need none), plus cdnjs while three.js comes from there; styles from the site and
  inline (the viewer sets style attributes); images from the site and `data:`/`blob:`; connections
  to the site and the API; no workers (the viewer starts none); fonts from the site (or Google's,
  while used); `frame-ancestors 'self'`
  unless other sites may embed the viewer (a question for the owner); `base-uri 'self'`. Also
  `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `Referrer-Policy:
  strict-origin-when-cross-origin`, and a `Permissions-Policy` that turns off camera, microphone
  and location.
- **Other parties.** Every visit today asks cdnjs for three.js and Google for the fonts, which
  tells both of the visit. The site can serve both itself: three.js from `node_modules` (MIT
  licence, pinned); the fonts from their own releases, after confirming their licences
  allow it (both are, as far as is known, under the SIL Open Font License). Then a visit asks
  nobody else.
- **Counting visits without tracking.** No cookies, no scripts of others, no identifiers. Count
  requests for the page and for each kind of file from the CDN's logs, with addresses of visitors
  shortened or dropped and the logs kept for a short, stated time. If more is wanted, a counter
  that keeps no identifiers and sets no cookies (GoatCounter and Plausible are examples of the
  kind), served from the site. The viewer's one use of the browser's storage (the landing's opened
  bands) stays in the browser and is never sent.
- **A spike.** The files never change, so after the first request the CDN answers from its
  cache and the store sees little. The cost is egress: a first visit is about 1 MB compressed, so
  the bill grows with visits, not with requests to the store. Set budget alerts, and a hard cap if
  the provider has one (look it up: an alert alone does not stop the spending). The API:
  per-address limits, answers
  cached at the CDN, a ceiling on concurrent queries, and a switch that turns it off while the site
  and its files keep working.

---

## 7. A plan in steps

Each step can be done and checked on its own. The sizes of work are rough estimates.

| Step | What | Needs from the owner | Work | Checked by |
| --- | --- | --- | --- | --- |
| 1 | Choose the kind of hosting and a provider; set the retention rule and the release names | decisions (section 8) | | |
| 2 | Open the account; storage, CDN and certificate for `cells.eidosoma.ai`; serve a placeholder page | the provider's account; control of the domain's DNS | half a day | the address answers over HTTPS with the intended headers |
| 3 | The site's staging tool, the host profile and the change to `src/ui/viewer.js`; the identity test; a local server of the staged site with compression on | | about a day | `npm test`; the page at `/` and at `/r/vN/` locally, its fetches |
| 4 | The release tool: upload, read-back, pointer, rollback | credentials scoped as in section 6 | about a day | a test release to a scratch prefix, rolled back |
| 5 | The first release, from the next staged folder; record it in `artifacts.json` | the approval to make it public (or unlisted first) | an hour, after the gate | the read-back, the looks, `/` names it |
| 6 | The fetch check's site mode: bytes as sent | | half a day | its record beside the raw budget |
| 7 | Headers hardened: content policy with hashes; three.js and the fonts from the site (if chosen); minifying the code (both targets) | decisions on other parties | about a day | the policy reports nothing in the click suite; the fetch check |
| 8 | Stage 0: `release.json` as the index, `releases.json`, schemas for the formats most asked for first (species' proteins, members, benches, replays), cross-origin headers, a page that documents them and states the promise and the licences | the promise; the data licence; the licence questions | two to four days | each published file validates against its schema in `npm test` |
| 9 | Answers built at release (a search index cut into small files, a family's members, a machine's parts), if a user asks | a user's need | about two days | sizes and fetches measured |
| 10 | Stage 1, if the measures say so | a decision; where it runs | about a week | answers compared with the files, release by release |
| 11 | Stage 2 | the engine owner's decisions first | not estimated | |

**Left for later on purpose:** path-style addresses and link previews per card; storing each
distinct file once across releases; a binary packaging of runs; re-cutting files for the site
only; analytics beyond log counts; anything that writes.

---

## 8. Questions only the owner can answer

They were answered on 19 November 2026: section 9.

1. Which is the public face: the site, the artifact, or both? Should the site open publicly at
   once, or unlisted while it is tried?
2. Which provider, under whose account, and who may release and move the pointer?
3. Should every release stay reachable forever, or the last N and the announced ones?
4. Should the site serve three.js and the fonts itself, so that a visit asks nobody else, at the
   cost of one line that differs from the artifact's page?
5. Under what licence does the project offer its own published data (runs, cards, shapes, the
   catalogue's words)? Do the ruling on values read through open databases (D178), the decision on
   CDD and NCBIfam's share-alike terms extend to offering the data for reuse through an API?
6. Who is the API for first: the viewer alone, or outside users the owner has in mind?
7. Visits counted from the CDN's logs only, or a counter that keeps no identifiers?
8. May other sites embed the viewer in a frame?
9. What spending ceiling, per month, should stop the site's or the API's growth?
10. For the engine's owner: may runs ever be started on request, and if so, which?

## What could not be determined

- Whether the artifact host compresses what it serves, and what the real frame's content policy
  is: neither was read (the local policy is an approximation).
- What the Machines, Proteins, Engine and Laws tabs fetch on a first visit, measured in a browser:
  those rows come from the code and file sizes. Font requests were not measured.
- The frog's fetches in a browser. Its release was measured after this review was written (above).
- Traffic, and every price: no figure here is a cost.
- Each provider's limits (file sizes it compresses, files per deploy, spending caps): to be looked
  up against the quantities above.


---

## 9. What the owner decided (19 November 2026), and what follows

The owner answered the ten questions of section 8 on the day of the review, and three points that
were left open (how many releases the site keeps, the public data's licence, the cost of visits)
later the same day. Each answer is given here in plain words, with what it changes.

| | Decided | What it changes |
| --- | --- | --- |
| 1 | The site will be the public face. Nothing is public yet; the artifact stays the working copy, published as before | The artifact and the site are both kept; the site is what others are sent to |
| 2 | The site is served from a machine of the project's own, in a container, and the owner sets that up | Option C of section 2, not A: no object storage and no upload. A release is a folder on that machine's disk, and the server compresses and sets headers itself |
| 3 | Releases are marked by tags in the repository, and the site keeps three releases | The site does not keep every release. It keeps the current one and the two before it, for pages that are open and for rolling back |
| 4 | The site serves three.js and the fonts itself | A visit to the site asks no other party. The artifact keeps cdnjs and Google Fonts, the only places its frame allows |
| 5 | The demonstration data is public, under a Creative Commons licence. Private data will come later and will not be public | Two classes of data, never in one folder (below). The public data's licence is taken as CC BY 4.0, the Creative Commons Attribution licence, unless the owner names another; whatever is read from a source keeps that source's own terms and its attribution (section 5, "Licences and attribution") |
| 6 | The API's only user, for now, is the viewer | Stage 0 without its public side: the index is still made, because the release and its check need it; the schemas, the written promise and open cross-origin reads wait for an outside user |
| 7 | Visits are counted from the server's own logs, and perhaps with a counter that keeps no identifiers | No cookies and no identifiers, as section 6 has it |
| 8 | Other sites may show the viewer in a frame | The site's content policy does not limit who may frame it |
| 9 | Nothing is to be spent on services for other users; the marginal cost of visits is not a concern | No paid service stands in front of the site. What the machine's own provider bills for outgoing traffic grows with visits (a first visit sends about 1 MB compressed, section 2), and is accepted |
| 10 | No runs on request yet; later, behind a login | Stage 2 waits for a login, which the private data needs as well |
| 11 | Nothing on the machine terminates HTTPS (said the same evening) | The server obtains and renews its own certificate: the example's `https` form (`deploy/`). The domain's DNS must point at the machine, and the machine's own firewall and its provider's must admit ports 80 and 443, before the certificate can be issued |

**30 November 2026.** The public Cells entry page uses the Eidosoma Plausible snippet. The shared
dashboard can filter by `cells.eidosoma.ai`, and the versioned previews omit the snippet.

### The layout on the machine

The layout of section 2 stands, with a folder on disk where it had a store:

```
<site>/index.html          the pointer: a copy of the current release's root.html
<site>/r/v49/…             the current release: the page, its files, three.js and the fonts, release.json
<site>/r/v48/…             the release before, unchanged, until the retention rule removes it
```

The container serves `<site>` and nothing else, read-only. A release is made in three steps that
stay apart: the release folder is written beside the others (a folder that exists is never
written into); it is read back through the server (every file's bytes against the staged folder,
and the headers of one file of each kind); only then is the pointer copied into place. Rolling
back is copying an older release's `root.html` over the pointer, as section 4 has it, for as long
as that release is kept.

### Tags, and what a tag can and cannot give back

Each published version is tagged `viewer-vNN`, an annotated tag on the commit the release was made of (up to v60,
on the commit that recorded it); `viewer-v48` is the first. Its message says the day and what the version brings, and the version's entry in
`artifacts.json` follows in a later commit. **A tag marks the viewer's code, not a folder that can be rebuilt
from the repository alone:** the run files are made from
the engine's saved evidence, which is not in git (section 2, "One fact shapes every option"). So
going back to a release the site no longer keeps means staging it again, on a machine that has
that evidence, from the tag's code. If that should ever be needed without the evidence, the
release folders themselves would have to be kept somewhere, which is a decision for then.

### Public and private data

Everything the artifact and the site serve today is the public demonstration data. Private data,
when it comes, needs three things this design does not have yet, and they are not built now:

- a login, and a server that checks it before it sends a private file: a static file server
  cannot (so Stage 1's small service, or the server's own access rules, would hold that door);
- a folder of its own, outside the public release folder, with its own catalogue: the public export lists every file it publishes by name (`out/cells-architecture.files.json`), and a
  release refuses any file the export did not list, and carries a replay package only where the
  site's tracked list names it (section 11), so a private file cannot enter a public release by
  standing in the wrong folder;
- its own rule in the licence test, which today knows one class of published data.

Until then the rule is the simple one: nothing private is staged, and the public folder holds only
what the public export lists and the replay packages the site's list names, each refused where its
manifest marks it private or states no licence (section 11).

**An unlisted experiment** (the owner's decision of 11 December 2026). Until a login exists, the owner
may give an address of the form `/experiments/<UUID>/` that opens a package marked private, where the
owner has put its files in a folder of unlisted experiments on the server, outside the public folder
(section 11). **It is an unlisted link, not a login.** Whoever has the address can open the experiment
and pass it on; the address stands in the visitor's browser history and in the logs of anything in
front of the server; it is withdrawn by taking the folder away. Private data still needs the three
things above, and a login is not built.

### What the server must do (for whoever sets up the container)

These are properties, not a product; any static file server that can do them will serve.

- Serve the site folder read-only, and nothing else of the machine. No secret, key or
  credential inside the container or the folder.
- Compress HTML, JSON, JavaScript and font style sheets as it sends them, or serve compressed
  copies the release wrote beside the files (a replay package's binary resources have copies too,
  and are not compressed as they are sent: section 11). The largest file is the page, 5.1 MB.
- Headers as in section 2: files under `/r/` cached for a year and marked immutable; the pointer
  page revalidated on every visit.
- A content policy as in section 6, without a limit on framing, and with scripts and fonts from
  the site itself.
- Logs without visitors' full addresses kept past a short, stated time.
- Limits of its own: a cap on memory and processors, so that the site cannot take them from the
  project's own jobs on the same machine, and a limit on requests from one address.
- HTTPS for `cells.eidosoma.ai`, with the certificate renewed by the server or a proxy before it.

A machine that also holds the project's working files is a larger thing to expose than a rented
static host: the container's isolation, the read-only folder and prompt updates of the server
are what stand between the two. A caching proxy in front of the machine would also hide its
address and absorb a spike; whether to use one is the owner's choice, and nothing here needs it.

### The plan, as it now stands

| Step | What | Who |
| --- | --- | --- |
| 1 | The site's staging tool: from the staged folder, one release folder with the page wrapped, its `root.html`, the files, three.js and the fonts beside them, and `release.json`; the test that the page inside is the artifact's page but for the declared lines | the viewer's side |
| 2 | The one change in `src/ui/viewer.js` (section 3) and the host profile | the viewer's side |
| 3 | An example container and server configuration that does what the list above asks, in the repository, for the owner to run or replace | the viewer's side writes it; the owner runs it |
| 4 | The machine, the container, the domain's DNS and the certificate | the owner |
| 5 | The release steps on that machine (write, read back, move the pointer), the record in `artifacts.json`, the tag | the viewer's side, once step 4 stands |
| 6 | The fetch check's site mode: bytes as sent | the viewer's side |
| Later | A login and private data; Stage 1; a visit counter; runs on request | decided then |

---

## 10. What is built (19 November 2026)

Steps 1 to 3 of the plan above, and the local half of step 6. Nothing is deployed, and nothing touches DNS,
certificates or accounts.

- **`tools/stage_site.mjs`** makes a release folder from the folder staged for the artifact, which it only reads. It
  writes `<site>/r/<id>/` once: a folder that exists is refused, and a new one is written under a hidden name and
  moved into place whole. The release holds:
  - `index.html`: the staged page in the artifact host's wrapper (`wrap`), with `lang`, a title, a description, the
    root as canonical and the host profile;
  - `root.html`: the same with `<base href="/r/<id>/">`;
  - the staged files at the same paths, the same bytes (the `upload-N.json` lists are left out; a file the export
    does not publish is refused, and `--files` holds the folder to the export's own list);
  - `vendor/three/<version>/` (from `node_modules`, at the version the page names) and `vendor/fonts/`;
  - `release.json`;
    - with `--compress`, `.br` and `.gz` copies;
  - with `--packages DIR` (since 11 December 2026), the replay packages the site's list names, under `packages/`, with
    their list (section 11).

  Two rewrites are counted. Every occurrence of three.js's cdnjs address becomes the release's own copy, and the tool
  stops unless the count equals the imports in the page's module script (8 on Version 49). The one Google Fonts link
  becomes the release's sheet, and the tool stops unless every family and weight it asks for has a face there. The test
  holds that undoing both gives back the staged page byte for byte. `--release` moves the pointer: the release's
  `root.html` over `index.html`, with its compressed copies beside it where the release has them, so that the page
  every visitor opens first is sent as small as the rest. `--retain 3` (`--remove`) lists, or removes, the releases
  beyond the newest three, never the pointer's.
- **The viewer.** `setLens` writes the tab's name onto the page's own address (`new URL(location.href)`), so that under
  the root page's base address a press keeps the visitor at `/`. The host profile is read by `src/core/host.js` into
  `viewer.host`, with the artifact's defaults where a page has none; nothing new is shown by it yet. A search of the
  viewer found no other address that a base address moves.
- **The fonts**, under `vendor/fonts/`: Inter 4.1 (its three static web files for 400, 500 and 600, 340,428 bytes) and
  Space Grotesk 2.0.0 (its variable file for 300 to 700, 49,256 bytes). Each is taken unmodified from its family's
  release archive, under the SIL Open Font License 1.1, whose text stands beside it. The archives are kept, with a
  manifest each, in the project's data folder outside the repository; `vendor/fonts/fonts.css` names each file's source.
- **`tools/check_site.mjs`** is the acceptance check. It serves a site folder on 127.0.0.1 as the example server does,
  opens the root page and `/r/<id>/` at three addresses each in headless Chrome, and holds five things: no request to
  another host, no missing file, no console error, the host profile read, and a tab press that keeps the address. It
  records bytes as sent beside raw. Where a release carries replay packages, it holds them too, with faults planted
  (section 11). A release is staged twice: as a candidate before the merge on main, and under its own name after it. With
  `--passed RECORD`, the candidate's own `site-check.json`, the second is checked only in what is new (its own files, its
  pages' words and headers, one opening each of the root page and its own), where it is the candidate again: the same
  objects of the store, the same pages but for the name and the date, and the same files of the viewer, each read from the
  site's folder and not from the record (`tools/lib/site_passed.mjs`): 45 rows in 66 seconds beside 279 rows in 16
  minutes (2 January 2027, one run of each on one machine). Otherwise it runs every row, and says why.
- **What the site says of itself** (20 November 2026, for Version 53). Each release's `index.html` and `root.html` carry,
  from the About words the staged page carries (`data/site/about.json`, which the staging holds equal to the tracked file),
  a title and a description; `https://cells.eidosoma.ai/` as canonical (`SITE` in `tools/stage_site.mjs`, the one place the
  address is stated); link-preview tags with the release's own `share.jpg` (1200 by 630, the page's scene with no words);
  structured data for the site and its source code, whose one name is Eidosoma, an organisation, as the site's publisher
  and the code's author; and the About text as HTML ahead of the page for a reader with no script (the source code linked,
  its licence not). While the page loads, a visitor with script sees none of it (the owner's choice, 20 November 2026,
  after the text was measured covering the window for some 2 seconds on a good line and 4 to 5 on a slow one): a cover
  in the page's own background (`siteStyle`, its colours read from the page's own sheet, light or dark from the first
  paint, as the sheet's own rules) with one ring in the window's middle, still and slowly fading where less motion is
  asked for, and a status in the page's own loading words; the text is hidden, out of the keyboard's reach. The page
  puts both away once it has drawn (`src/ui/about.js`). If it has not drawn 20 seconds after the cover's first paint, the
  cover lets the About words through by its sheet alone (`COVER_WAIT`), and the page puts them away if it draws after
  all. A reader with no script gets the words at once and no cover (`<noscript>` in the head holds a style), and a
  reader of the raw HTML finds them as text; the site adds no script that runs, so the release's inline-script hashes
  are the page's own. A visitor whose script is blocked by a policy (an extension's) rather than switched off gets the
  cover, then the words after 20 seconds. Each release holds `robots.txt` (everything allowed, `/r/` never
  closed, the sitemap named), `sitemap.xml` (the root) and `llms.txt` (the site for an agent); `--release` writes those three
  at the site's root before the pointer, each beside and moved into place, and removes them where a release has none.
  `tools/check_site.mjs` holds each of them, on both pages, the cover on a slow line by the browser's own throttling.
- **`deploy/`** is an example container (Caddy with a rate-limit module, in two forms: behind a proxy, or with its own
  certificate). It has not been validated or started.
- **`tests/stage_site.test.mjs`** runs in `npm test`, in about a second, and some 6 seconds more since the replay
  packages and unlisted experiments (section 11) came in: the packager and the two validators run on each way a package
  is refused, and on the owner's tool's checks.

**Measured on Version 49** (the staged folder of the artifact's Version 49, staged with `--compress`, 121 s):

- The release holds 478 files and 174.9 MB; the copies add 45.6 MB (brotli) and 58.8 MB (gzip).
- A first visit to the root page's opening view makes 11 requests, all to the site: 6.18 MB raw, and 1.33 MB as sent
  while the pointer had no compressed copy and went out gzipped as it was sent. The pointer step now moves the
  release's copies with the pointer. Measured again so, on a trial release staged from the head the same day (the
  page 5.15 MB with the frog's life stages): 11 requests, all to the site, 6.24 MB raw and 1.05 MB as sent, the
  pointer 613 kB of it as its brotli copy.
- The fonts are 275 kB of that, sent as they are: woff2 does not compress further.
- The page of Version 49 predates the change to `setLens`, so on its root page a tab press still moves the address
  into `/r/v49/`, and its viewer reads no profile (9 of the check's 42 checks). A release staged from a page exported
  with this round's viewer passes all 42.

**A release, step by step** (`tools/release.mjs`, since January 2027; its settings are a file outside Git that says where
things stand on the machine, in the form of `tools/release.settings.example.json`):

1. **Check** a head under a candidate's id, `node tools/release.mjs check vNN-c1`. In a clean tree of that commit: every Node test
   file by itself; the files that read the engine, on main with the head merged on trial; the browser's release set, which waits
   for a free graphics card and gives way to another's work on it. When all of it is good, the site is staged from the same tree
   (the page exported, the packages of the site's list made, `tools/stage_site.mjs` into `SITE/r/vNN-c1/` and the store) and the
   whole of `tools/check_site.mjs` run on it, and its views are photographed beside the public release's for the eye
   (`tools/check_pictures.mjs`). One page of results, `results.txt`, names what is at fault, what was run twice and what
   was passed over. A second call runs only what has no good result yet.
2. **Stage** the release once the head is merged, `node tools/release.mjs stage vNN`: main's head, made the same way, and refused
   where its viewer is not the candidate's (the tests were not run on it). Where it is the candidate staged again, the site's check is the short one (above); otherwise it is the whole one, and says why. It ends with a page on what
   will change for a visitor, and nothing is public.
3. **Publish**, with the owner's word only: `node tools/release.mjs publish vNN --agreed DAY --what "one line"`. It refuses without the
   day, or with a day before the candidate (or a release that is not the candidate again) was staged; without a check that this very release passed; and where the pointer names another
   release than when it was staged. It keeps the root's files, moves the pointer, and asks the public address (`tools/check_public.mjs`:
   bytes, headers, and each view opened once in a browser). Only when that is good are the release's commit tagged `viewer-vNN`, that one tag
   pushed, the entry written in `artifacts.json` (to be committed) and a draft of the note made.
4. **Back**, if it must be: `node tools/release.mjs back` moves the pointer to the release that the last one took the place of, and the
   record says so. The tag stays.

An id is used once: one that stands in `r/`, has a tag or is on record is refused. The pointer of the unlisted page is no part of a release
and is held to be as it was. Old releases are taken away by hand, `node tools/stage_site.mjs --site SITE --retain 3 --remove`.

**Still the owner's:** the machine, the container (from `deploy/` or another server, in the form with its own
certificate: decision 11), pinning the images, DNS, opening the ports, and making the site public. **Still open:** the
content policy allows inline scripts, and the hashes that would replace that are in each `release.json` but not sent.
The fonts are whole files, every script each family covers. Google Fonts sends subsets cut by script, but the checks'
logs hold no sizes for them, so the two are not compared. No font tool is installed to cut the files.

---

## 11. Replay packages on the site (11 December 2026)

The owner asked on 11 December 2026 for the site to carry replay packages, so that a visitor sees what revision 2.0 of
the spatial replay draws, and later the same day for an unlisted experiment, opened by its own link (below). This
section is what was built for both, on the branch `visualizer-site-packages` (from `spatial-replay-20` at
`af190ff14`). It changes no file the engine's gate watches: nothing of `src/spatial/`, the schema,
the two validators, the packager, the fixtures' maker, `tests/spatial_replay.test.mjs`, `tests/engine-packages/` or
`visualizer/package.json`. **Nothing is staged on the live site**: that step is the lane lead's, on the owner's word.

### How a package enters a release

A package enters a release by a tracked list, never by standing in a folder.

- **The list**, `data/site/packages.json` (`cells.visualizer.site_packages@1`), names each package the site carries: its
  id on the site, and where it is made from in the checkout. That is one of three places:
  - a source package under `tests/engine-packages/` (`"from": { "source": "tests/engine-packages/<name>" }`);
  - a fixture of the fixtures' maker, by its name (`"from": { "fixture": "<name>" }`);
  - the one source package a maker of the checkout writes (`"from": { "maker": "tools/<name>.py" }`, a Python tool
    directly under `tools/`, by a plain name; since 12 December 2026).

  An entry may also say `"listed": false` (below, "A package carried and not listed"); absent, it is listed. A `listed`
  that is not `true` or `false`, or a maker anywhere but directly under `tools/`, is refused as the list is read. As it
  ships the list names three, two listed and one carried and not listed:

  | Id on the site | Made from | What it is |
  | --- | --- | --- |
  | `m0-free-rotor` | `tests/engine-packages/m0-free-rotor` | The engine's own run of Milestone 0, packed at staging time. After promotion that folder holds the lead's recording, and the site carries it with no change here |
  | `bodies-in-medium` | the fixture `bodies-in-medium` | The whole picture: 32 bodies in one medium, its document of hints with the four additions to an opening, invented numbers, said to be an example by its own manifest. It is the fixture as the maker writes it, not the variant that names an organism |
  | `demo-swimmers` | the maker `tools/make_demo_swimmers.py` | A demonstration of the viewer's whole picture on many whole cells: 32 swimmers in a glucose field, drawn as the viewer's model of a rod-shaped bacterium, every number invented and said to be by its own manifest (`docs/spatial_replay_v2/DEMO_SWIMMERS.md`). **Carried and not listed** (the owner's decision of 12 December 2026): it plays at `?lens=experiments&package=demo-swimmers` and is on no list a visitor is led to |

- **The step that makes them**: `node tools/make_site_packages.mjs --out DIR` (`tools/lib/site_packages.mjs`,
  `makeSitePackages`). Each package is packed by the packager (`tools/pack_replay.py`), from its source package, from
  the fixture the fixtures' maker writes, or from what a maker writes. A maker is run as the fixtures' maker is,
  isolated (`python3 -I tools/<name>.py <folder>`), and given an empty folder of its own. It must write exactly one
  source package there, in a folder of its own. Anything else it leaves is refused in words: no package, two, or a file
  beside the one. The package it writes is then held to everything the others are held to; nothing is loosened for it.
  They are the packager's own play packages: nothing is computed and nothing is filled in. DIR then holds exactly the
  list's packages. `--makers DIR` stands for the checkout's `tools/` where a list names a maker. A test or a check gives
  it, for a maker of its own written into its scratch; the site's own list never needs it.
- **The staging**: `tools/stage_site.mjs --packages DIR`, or `--no-packages` for a release that carries none (one of the
  two is asked for wherever the list names packages). Before anything is written, each package is held
  (`sitePackages`) to:
  - its place on the list: a folder the list does not name, or anything else beside the packages, is refused by name,
    and so is a package the list names that was not made;
  - its manifest's terms (`stagingRefusal`: marked public, a licence stated) and its level (play);
  - the cap (below);
  - the tools' validator and the reader's whole check (`checkPackage`), which must both find it sound;
  - its files: exactly the files the reader's whole check reads. A file under a package's folder that no reader reads
    belongs to no package, and is refused by name.

  A package in the staged folder (the artifact's) is refused by name, as before. Then each package is copied to
  `r/<id>/packages/<package>/`. `packages/index.json` is written by `listPackages` of `tools/serve.mjs`, the function the
  local server lists with, run on the folders as they stand in the release, so the two lists cannot drift. The release
  names the packages it carries and does not list, and the function gives each of those with `"listed": false`; the
  local server names none. Every file of every package is in `release.json` with its bytes and SHA-256, as every file
  of a release is. `release.json` also says which list it was (its digest), the caps, and each package's id, title,
  terms, size and `listed`, with a sentence on what not listed means.
- **What the release says of them.** `llms.txt` has a section, "Replay packages": each package the release lists, by
  its title and its address, whether it is an example, its terms and its manifest. Their files are said by format with
  the rest. A package carried and not listed is named nowhere in `llms.txt`, nor are its files: the section on the files
  says that such a package's files are left out there and listed in `release.json`. The sitemap names the root alone,
  as it names no card and no file: every page's canonical address is the root.
- **The cap.** `PACKAGE_CAP_BYTES` is 256 MiB a package (its files' bytes as they stand), and
  `RELEASE_PACKAGES_CAP_BYTES` is 1 GiB for all of one release's packages together, four at the cap. The site keeps
  three releases, each with its own copy, so at most 3 GiB of packages, with their compressed copies beside them. Both
  numbers are for the owner to confirm.

### What the page does with them

One fact used to mean two things (`packagesBase()` in `src/ui/viewer.js`). They are now kept apart:

- **Whether the page has packages** (`packagesBase`). On a local page, its server says so in its head (`<meta
  name="cells-packages">`, as before). On a site's release, its host profile says so (`"packages": "packages/"`, read by
  `src/core/host.js`): a folder relative to the page.
- **Whether the page is local** (`localPage`): only a page with the local server's word and no host profile. A page that
  carries a host profile is never local, whatever its head says, so the local server's word written into a release does
  not turn the public page into a local one.

A third kind of page, an unlisted experiment's, is below ("Unlisted experiments"). On a site's public page:

- lists the packages staged with it on the Experiments landing, above the first path's cards, under "Replays in 3D".
  Each is listed by its own title, with its words of an example where its manifest says it is one
  (`src/ui/landing.js`, `stagedSection`). A package its list gives with `"listed": false` is left out
  (`listedPackages`). `package=<id>` in the address opens any package the release carries, listed or not, and the page
  writes `package=` for those packages only;
- offers neither open action: no folder of this machine, and no package by an address. A package the release's list
  does not name is refused in words as it is read ("This page carries no package “…”: it plays only the packages
  published with it"), and nothing of it is fetched (`stagedOnly`);
- refuses a manifest marked private, or one that states no licence, whatever else is true of it, in the reader's path.
  The package's view (`src/lenses/spatial.js`) is made with `local` false, and refuses in `stagingRefusal`'s own words.
  The staging's refusal is the first door and the page's the second;
- keeps the site's own rules for a page: the host profile, the content policy, and the one analytics script on the live
  entry page only.

A package opened from the landing's list writes no `package=` into the address, as on the local page: a visitor who
copies the address then shares the landing, and the link to a package is `?lens=experiments&package=<id>`. Whether
the site's page should write it is for the lane's lead to decide.

The local page is as it was, and loads no analytics. The artifact's page has no profile and no word of a server, and
offers no package.

### Addresses and the base

A package's files are fetched at `packages/<id>/…`, relative to the page. On `/r/<id>/` that is the release's own
folder. On the root page, its `<base href="/r/<id>/">` sends the same fetches into the same folder, and keeps sending
them there after the pointer has moved on. A shared link `?lens=experiments&package=<id>`, with the viewer's other
words, opens cold at both.

### A package carried and not listed (the owner's decision of 12 December 2026)

The owner will look at a demonstration package on a candidate release by its link, and decided: "lets not put this one
in the menu but all the code around it can be public". A list entry that says `"listed": false` gives such a package.

- **It is carried as every other.** It is made, held to the same terms, caps and checks, and copied to
  `r/<id>/packages/<package>/`. Every file of it is in `release.json` with its bytes and SHA-256.
- **It plays by its address**, `?lens=experiments&package=<package>`, cold, at `/r/<id>/` and at the root page. The
  page writes `package=` for it as for the others, and its card says what it says of any staged package.
- **How the page knows it may play it.** The release's `packages/index.json` gives it, with `"listed": false`. The
  page's guard (`stagedOnly` in `src/ui/viewer.js`) lets it read any package that list gives, as before. The landing
  leaves out every entry given with `"listed": false`.
- **It is listed nowhere a visitor or a reader of the site is led**: not on the Experiments landing, not in
  `llms.txt` (neither the package nor its files), not in the sitemap.
- **It is not secret.** `release.json` names it, as a package carried and not listed, and names its files, since a
  release hides no file it serves. `packages/index.json` names it, and anyone who has the release's files can find it.
  A link to it can be shared. On the local page nothing changes: it lists its own server's packages, every one.

It is not an unlisted experiment (below). That is a package **marked private**, outside every release, opened by a
link no file of the site names. This is a public package of the release, left off its lists and named in its records.

For a maker of the checkout, the entry the lead adds on the merged head is of this form (`id` and `why` the lead's):

```json
{
  "id": "demo-swimmers",
  "from": { "maker": "tools/make_demo_swimmers.py" },
  "listed": false,
  "why": "A demonstration with invented numbers, looked at by its link: not on the landing (the owner's decision of 12 December 2026)."
}
```

### Compression and caching

A package's JSON documents and its binary resources both get `.br` and `.gz` copies (`--compress`: `COMPRESSIBLE` now
includes `.bin`). A copy is sent with its `Content-Encoding` where the request accepts it, and the browser hands the page
the file's own bytes, so a resource arrives as the bytes the reader holds to its digest, compressed or not. Nothing
binary is compressed as it is sent: the example server's `encode gzip` compresses text alone.

On the two packages as the list ships (staged on a scratch site from `3e41eabb6`): 17 JSON documents, 650,279 bytes
raw and 23,612 as their brotli copies; 20 binary resources, 260,176 bytes raw and 9,275 as their brotli copies. These are
invented and recorded numbers that compress very well; a real run's arrays may compress far less.

Everything under `/r/` is cached for a year and immutable, packages too. But the reader asks for a package's files with
`cache: "no-store"` (`src/spatial/resolver.js`, which the gate watches and this round does not change), so the browser's
own cache keeps none of them.

Since section 12, the page keeps a package's data files itself (`src/lenses/spatial_keep.js`):

- **What is kept.** A package's data files, each by its SHA-256, in the browser's Cache Storage: one cache for each
  package, named by the package's hash in the store (`cells-keep-2-<hash>`), so that a release carrying the same package
  finds it kept. The reader holds each kept copy to its digest before it gives it, and lets go of one that is not that
  digest's bytes and fetches the file. A visitor who opens a package again in the same browser fetches none of its data
  files again; its documents (the manifest, each run's documents) are fetched again.
- **The bound.** All the packages kept together hold at most the least of 768 MiB (three packages at the cap) and half
  of the room the browser's own estimate gives the site. A file that would go over it first lets go of the package
  least lately used, whole, then the next, never the one open in that page; where it still does not fit, it is not kept.
  Packages opened in turn in one page are held to the one bound together, and so are pages open at once.
- **One count for every page of the browser** (23 December 2026, after a review: each page counted by itself, and two open
  at once kept more than the bound and wrote over each other's records). Every change of what is kept is made under one Web
  Lock (`cells-keep`) and begins by reading the packages' records again; a file is counted before it is put, and a package
  is taken off the count only once its cache is gone. A page whose package another page let go fetches from then on. A page
  waits for another's lock two seconds at most, once, then asks for it no more, keeps nothing more and plays on. A browser with no Web Locks keeps nothing.
  The caches of the release before (`cells-keep-1-<hash>`), whose records may say too little, are let go at the first use.
- **Where it is never given.** An unlisted page, a local page, the artifact's page, a release with no files block (staged
  before the store), a folder the visitor chose; nor where Cache Storage is missing or refuses (a private window): there
  the page plays as before and keeps nothing, and a visitor who opens a package again fetches it again.
- **What a visitor is told, and how they forget it.** Where a keep can stand, About ends with a part "Kept in this
  browser": the About words' sentence (`kept` in `data/site/about.json`), how much is kept now, and a button "Forget
  kept replay data", which lets every cache of the keep go and keeps nothing more until the page is opened again; a
  package open then goes on playing, its files fetched. The site's text without script and `llms.txt` do not carry the
  sentence.
- **What is unchanged.** The reader's own fetch (`cache: "no-store"`) and its whole check of each run at open.

### What a visit costs

The page runs the whole check of each run it shows, so a visitor who opens a package fetches every file of it that a
player reads: all of it but the packager's report, which the staging's whole check reads and no player does. Measured by
`tools/check_site.mjs` on a release staged from this branch, each address opened cold (the page and its own files
included; "the package's own" counts its files alone):

| Package | Page | To the first picture | To the check's end | The package's own files, to the check's end |
| --- | --- | --- | --- | --- |
| `m0-free-rotor` | the root page | 25 requests, 7,416.5 kB raw, 1,642.2 kB sent | the same | 17 requests, 75.6 kB raw, 13.8 kB sent |
| `m0-free-rotor` | `/r/<id>/` | 25 requests, 7,416.2 kB raw, 1,642.3 kB sent | the same | 17 requests, 75.6 kB raw, 13.8 kB sent |
| `bodies-in-medium` | the root page | 17 requests, 8,091.7 kB raw, 1,644.0 kB sent | 26 requests, 8,110.1 kB raw, 1,645.2 kB sent | 18 requests, 769.2 kB raw, 16.8 kB sent |
| `bodies-in-medium` | `/r/<id>/` | 17 requests, 8,091.4 kB raw, 1,644.1 kB sent | 26 requests, 8,109.8 kB raw, 1,645.3 kB sent | 18 requests, 769.2 kB raw, 16.8 kB sent |

Nearly all of a cold visit is the page with three.js and the fonts (the page is 6.26 MB raw); the packages' own files
are sent as their brotli copies. "The first picture" is when the check, which looks every quarter
second, first saw the view built: a bound from above. Milestone 0's run is read whole before its first picture.

A package at the cap would cost a visitor up to 256 MiB raw on every visit, less as sent where it compresses, before
every run of it is said to be sound; on a slow line, minutes. For a large package to be worth staging, the reader's check
on the page would have to read less than the whole package. One way: hold each resource to its digest as the view
fetches it (as the reader already does), and leave the whole check (every row of every field) to the staging and to the
release's digests in `release.json`, which a page could trust for the release it was served from. That is not built:
the reader's whole check at open is unchanged. What is built (section 12) is the other half: on a site's public page
with the files block, a package's data files are kept in the visitor's browser, so a second visit in the same browser
fetches none of them (the keep above); the first visit still fetches the whole package.

The site's check keeps no byte budget for a visit, and none is added: what it holds is that a visit to a package fetches
every file of that package, at its address in the store (section 12), and nothing of another. The fetch check's budgets
(`tools/references/fetches.json`) are the artifact's page's, which carries no package.

### What the site's check holds

`tools/check_site.mjs` serves a scratch site as the example server does, and where the release carries packages it
holds them too:

- **Without a browser.** `packages/index.json` as served is `listPackages`'s own list of the packages' folders as they
  stand in the store (told which are not listed), and names exactly the packages `release.json` says were carried. Both pages'
  host profile names `packages/`, and no page of the release carries the local server's word. `llms.txt` names each
  package the release lists by its title, its address and its manifest. A package carried and not listed is given with
  `"listed": false` by `packages/index.json` and by `release.json`, and `llms.txt` and the sitemap name it nowhere (its
  address, its folder, or its title where no listed package or card has it). The release matches its `release.json`.
- **In the browser, at the root page and at `/r/<id>/`.** The Experiments landing lists exactly the packages carried
  and listed (none that is not listed), each by its title and its words of an example, with no open action (no folder,
  no file input, no words of this machine), and the page says it is not local; a press on a listed package opens it. Each package, opened cold at its
  address: its first picture drawn, every run's whole check ended sound, played (the playhead moves, and the address
  names the package and stays where it was); every file a player reads fetched at its address in the store, as the files
  block gives it (section 12), nothing of another package, no file missing; no data file fetched twice; no host but the
  site's own, no console error. Each such visit clears the site's Cache Storage first. A package whose document of hints names a field drawn opens on what its hint names of the whole picture and
  on no more of it (the marks of what moved, every body's trail and a body's card only where the hint names them);
  `bodies-in-medium` opens on all four by its hint alone. The bytes and requests to the first picture and to the
  check's end are recorded.
- **The page's list of its packages dropped by the browser**, as a connection lost. Dropped once, a package's link opens
  all the same: the page asks again by itself. Dropped at every try, the package's card and the landing each say that it
  did not arrive, and “Try again” brings it.
- **Faults planted, each caught.**

  | Planted | Caught by |
  | --- | --- |
  | The list's ask that did not arrive handed on at once, as before the thirty-fourth head | The row of a package's link: the package is refused |
  | A package marked private, among the packages to stage | The staging (`sitePackages`), by name and reason |
  | A package that states no licence | The staging, by name and reason |
  | A package over the cap (the cap given one byte less than the package) | The staging, with its bytes and the cap |
  | A package the list does not name | The staging, by name |
  | A stray file in a package's folder, and one beside the packages | The staging, each by name |
  | A file of a package changed after staging (one byte of a binary resource, in its object in the store) | The release's own check (`verifyRelease`), and the page: its reader refuses the run |
  | A package marked private put into the release's `packages/` and its list by hand, after staging | The release's own check, and the page: the reader refuses it in `stagingRefusal`'s words (the second door) |
  | A package that states no licence, put there in the same way | The release's own check, and the page, in its words |
  | A package put into `packages/` that the release's list does not name | The release's own check, and the page: refused unread, nothing of it fetched |
  | A package carried and not listed, its line written into `llms.txt` | The check's rule of what names a package (its address, its folder, its title) |
  | The same package's address written into the sitemap | The same rule |
  | Its mark (`"listed": false`) taken out of a copy of the release's list | The landing then lists it, which the landing's row finds |
  | A package marked private, put into `packages/` and its list as not listed | The page refuses it by its address, as before |
  | The local server's word (`<meta name="cells-packages">`) written into the release's root page | The release's own check, and the page: it does not turn local (no folder offered, its packages the release's own, the private package still refused) |
  | The artifact's page (the release's page without its host profile and its files block) | The page offers and opens no package, and fetches nothing of any package |
  | The analytics script put into the unlisted page | The check: the page holds a script of analytics (its route's content policy would also block it) |
  | An unlisted experiment named in a list (its UUID written into the release's `packages/index.json`) | The check's search of every file of the release for an unlisted experiment's UUID |
  | The unlisted page opening a package named by a word of its address (its own address line changed to take `package=`, in a changed copy of the page's script that the planted page names) | The check: it fetched a package of the release |
  | A public page playing a manifest marked private (the root page with its reader's refusal taken out, in the same way) | The check: the package marked private was played |
  | The route answering an address above a package's folder (its path joined as it came) | The check: another experiment's manifest was sent |

- **Unlisted experiments**, on a scratch folder of them beside the site, made by the owner's tool, each a copy of the
  first carried package's own files: one marked private, one public, one marked private that states no licence. The tool
  says the page would play each. The release's `unlisted.html` has its base, its profile of the kind `unlisted`,
  `noindex, nofollow` and `no-referrer`, and no analytics script; the route answers its address with it and with those
  headers, and its files `no-store`; twelve other addresses (a UUID with no folder, a malformed one, in capitals, of
  another version, the address without its slash, the prefix alone, a folder's own address, a folder of the package,
  paths above the package's folder spelt three ways, the pointer by its own name) are answered as any missing page; and
  no file of the release names an unlisted experiment. In the browser, each opens cold at its address, its first picture
  drawn and every run's check sound; it plays, and the address it writes stays at its path and names no package; its
  card says what it is, and its visibility and licence; no analytics script, no analytics request and no other host; it
  fetches its package from its own folder alone; a word of the address naming a package of the release is not taken; the
  Engine tab works and keeps the path; `?lens=engine` opens cold there; the landing's place says what it is; the release's
  unlisted page at another address opens nothing; and the public pages refuse that same package however it is asked for.
  All of it on the candidate release, before either pointer moves.

  The staging's own refusals are held in `npm test` too (`tests/stage_site.test.mjs`): a folder the list does not
  name, a file beside the packages, a file no reader reads, private, no licence, a source package, a resource changed
  after it was made (the tools' validator), a package the list names that was not made, over either cap; and the list's
  own form, with a maker outside `tools/` and a `listed` that is not a boolean. There too:
  - a maker of the test's own: exactly one package packed; none, two, or a file beside the one, each refused in words,
    as is a maker that is not there;
  - a release that carries it and does not list it: its files the same bytes, each in `release.json`; `release.json`
    and `packages/index.json` give it with listed false; the landing's choice (`listedPackages`) leaves it out; the
    local server's list is as it was;
  - `llms.txt` and the sitemap name it nowhere. Planted and found: its line in `llms.txt`, its address in the sitemap,
    and its mark taken out of the list.

### Two findings, for the owner

- **The licence.** The owner said on 19 November 2026 that the site's public data is under a Creative Commons licence
  (section 9, decision 5, taken as CC BY 4.0). Both packages state `MIT`: the engine's driver writes it for Milestone 0
  (`validation/spatial_replay/m0_rotor.py`), and the fixtures' maker for the fixture. What knows of it today:
  - the site's licence test (`tests/licence_classes.test.mjs`) holds the sources behind the viewer's data records under
    `data/`, one class of published data. It reads no package, and knows nothing of a package's terms;
  - the staging holds only that a package states a licence (`stagingRefusal`), not which one;
  - the page says a package's terms on its card as the package states them (among its sources: "The package's own
    files · public", MIT), and `llms.txt` says them for each package ("Terms: MIT, marked public"). Nothing on the site
    names CC BY for any data.

  For the packages to stay MIT, the site's own words (About, `llms.txt`) would say that its data is under CC BY 4.0
  except where a file states terms of its own, and the licence test would gain a rule for a package's terms. For them to
  take CC BY 4.0, the engine's driver and the fixtures' maker (which the gate watches) would write it, and the staging
  could refuse a package whose terms are not the site's. Neither licence is changed here.
- **The bodies' picture.** On the public page as built, a visitor can draw the example's bodies with one of the viewer's own
  species models. The body switch ("Drawn as") offers one, the viewer's model of the rod-shaped bacterium with flagella
  that its Scope view draws. The package opens with its own recorded shapes and says why: "The run names a model of the
  kind “rod_bacterium” for its bodies, and no organism whose sizes the picture could take: it opens with its own recorded
  shapes. “Drawn as” offers the model." Chosen by the switch or by `body=` in the address, the bodies are drawn with that
  model, and the page says the model is the viewer's own ("The viewer's model of …: the cell its Scope view draws, whole
  and to scale"), with what the run records of its 32 rods and their 160 turning parts. Nothing on the page says the
  example's bodies are of that organism, but the picture then shows them as one. No rule is built; the owner decides.

### Unlisted experiments (the owner's decision of 11 December 2026)

Later, private experiments will stand behind a login. Until then, for an experiment that will be published soon, the
owner can give an address of the form `https://cells.eidosoma.ai/experiments/<UUID>/` that opens a package marked
private, **where the owner has put that package's files in the right folder on the server**. Whoever has the address can
open it; nothing on the site leads to it. **It is an unlisted link, not a login.**

**Three kinds of page.** The page decides which it is from its host profile and nothing else (`pageKind` in
`src/ui/viewer.js`):

| Kind | What makes a page one | What it plays | Open actions | A package marked private |
| --- | --- | --- | --- | --- |
| Local | the local server's word in its head, and no host profile | its server's packages | a folder of this machine, a package by an address | played |
| Public | a release's host profile (its `index.html` and `root.html`) | the packages staged with its release (`packages/`) | none | refused, however it is asked for |
| Unlisted | a release's host profile of the kind `unlisted` (its `unlisted.html`) | the one package at its own address, `/experiments/<UUID>/package/` | none | played; a package marked public plays there too |

A page with no host profile and no word of a local server (the artifact's page, a file on disk) has no package.

**The unlisted page.** Each release writes `unlisted.html`: the same page as its `index.html` after the head, with the
release's folder as its base address (as the root page's), a host profile of the kind `unlisted` (which names no
packages), `<meta name="robots" content="noindex, nofollow">` and `<meta name="referrer" content="no-referrer">`, and **no
analytics script at all**: its address is the secret, and the live entry page's script would send it. It is a page of its
own that never holds the script, rather than a page whose script decides not to send. It has no canonical address, no
link preview and no structured data. The page:

- reads the UUID from its own path (`/experiments/<UUID>/`, exactly), holds it to the form of a version 4 UUID in lower
  case (`unlistedIdOf` in `src/core/host.js`), and opens nothing where the form does not hold. It takes no package from
  a word of the address, and offers no open action;
- plays that package whether its manifest marks it private or public. The public page's refusal stays whole: a package
  marked private under a release's `packages/`, or reached by any address from a public page, is refused as before;
- says what it is, first on its card: "An unlisted experiment, opened by its link: it is not part of the public site, and
  nothing on the site leads to it", and the package's own visibility and licence as its manifest gives them (since 14
  December 2026 in one line in view, "Unlisted, opened by its link", those whole words a press away under it, so that the
  card's choices stand in the window: VIEWER_AND_PACKAGER.md, section 20.13). In the
  landing's place it says the same, offers that one experiment again, and lists nothing;
- lists nothing: no unlisted experiment is named on the Experiments landing, in `packages/index.json`, `release.json`,
  the sitemap or `llms.txt`, and there is no list of them anywhere, on the page or on the server. An unlisted page cannot
  find another;
- is otherwise the whole viewer: its other tabs work as on the site, and the address it writes stays under
  `/experiments/<UUID>/` with the viewer's usual words, so a shared address with those words opens cold.

**A package that states no licence.** The contract asks every manifest to state a licence, and both validators say so
of one that states none (`manifest.licence`): the public staging refuses it, and so does the public page. The page's
reader opens such a manifest all the same (it is a word of the package's terms, not of its data, and every run's whole
check still holds the data), so the unlisted page plays it, as the owner asked, and its card says that it states no
licence. The owner's tool says both.

**Where the files stand, and how the server reaches them.** Outside the release and outside the site's public folder:

```
<site>/index.html              the public pointer: a release's root.html
<site>/.unlisted.html          the unlisted page's pointer: a release's unlisted.html (a hidden name, served by its route alone)
<site>/r/<id>/unlisted.html    each release's unlisted page
<unlisted>/<UUID>/             a folder of unlisted experiments beside the site: one folder a UUID, a play package as the packager writes it
```

Nothing there is staged, copied, compressed or listed by any tool of the site: the owner puts the files there. The
unlisted page's pointer moves with a step of its own, `node tools/stage_site.mjs --site SITE --id vNN --unlisted`, apart
from the public pointer (`--release`). So the owner can open an unlisted experiment on a candidate release before the
public pointer moves: move the unlisted pointer to the candidate, open the link, and move it back to the live release if
the candidate is not released. The retention (`--retain`) never removes the release either pointer names.

The example server (`deploy/caddy/site.caddy`, `deploy/compose.yaml`, `deploy/README.md`; the owner applies it):

- `/experiments/<UUID>/`, whatever the query, is answered with `.unlisted.html`, and only where the folder of that UUID
  holds a manifest; `/experiments/<UUID>/package/<file>` with that folder's file, the folder as its root, so nothing
  above it is reached. No folder is listed, nothing hidden is served, and any other address under `/experiments/` (a
  UUID not in its form or with no folder, a folder's own address, a path that leaves the package's folder) is answered
  exactly as any missing page. The UUID's form is the page's own (`UUID_V4`), held equal by the test;
- both send `X-Robots-Tag: noindex, nofollow`, `Referrer-Policy: no-referrer`, and a content policy that allows no
  analytics (`sitePolicy({ unlisted: true })`). The page is `no-cache`; a package's files are `no-store` (never kept by
  a cache: the owner may replace them, or take them away). They are the owner's files as they stand, with no compressed
  copies: text is compressed as it is sent;
- the folder of unlisted experiments is mounted read-only at `/srv/unlisted` (`CELLS_UNLISTED`);
- the access log writes `/experiments/-` in place of the UUID (a log filter of Caddy 2.6 or later).

`robots.txt` does not name the prefix, on purpose. A `Disallow` would keep a search engine from fetching the page, and so
from seeing its `noindex`, while an address it found elsewhere could still be listed by its bare link. It would also tell
every reader of `robots.txt` where unlisted experiments stand. The `noindex` in the page's head and in its header is what
keeps an unlisted page out of an index.

**The owner's tool**, `tools/unlisted_experiment.mjs`:

- `new --root DIR` makes a fresh version 4 UUID from the system's randomness and its empty folder, and prints the
  address and where the package's files go;
- `check --root DIR --id UUID` runs both validators on what stands there, and says in words whether the page would play
  it, with its manifest's visibility and licence.

It copies nothing, reads nothing but that folder, refuses a root inside the checkout, a release or a site's folder, and
writes no path of a machine into any file.

**What it protects, and what it does not.** An unlisted link is not a login. Whoever has the address can open the
experiment, and pass it on. The address stands in the visitor's browser history, in anything that saw the visitor's
traffic, and in the logs of anything in front of the server (the example's own log leaves the UUID out). A UUID of 122
random bits cannot be guessed, but it can be shared. It is withdrawn by taking the folder away: the address then answers
as any missing page. A login is what private data needs, and it is not built.

**What a visit costs here.** The page's whole check fetches the whole package, as on the public page. No cap applies to
an unlisted package, since no tool of the site stages it: a large one costs every visitor all of its bytes on every
visit (its files are `no-store`), before every run of it is said to be sound. Measured on the scratch release: a cold visit to an unlisted experiment
that is a copy of Milestone 0's package makes 24 requests, 7.41 MB raw and 2.03 MB as sent by the check's server. That
server compresses the unlisted page as it sends it; the example server sends the pointer's brotli copy, as for the root
page, and the owner's files as they stand, the JSON documents compressed as they are sent.

### Not changed here

`src/spatial/` is not changed. The gate watches the whole folder, `staging.js` with it, although this round's brief
said `staging.js` stood outside the gate's lists. `visualizer/package.json` is watched too, so no npm script is added.
The specification's sections 13.1 and 14, and the row of `MILESTONE_0.md` on the staging refusal, are the data
builder's documents: the words they would need are in the round's report.

---

## 12. The store: files addressed by their content (21 December 2026)

The aim: if code, a 3D asset or a replay does not change between releases, it stays in a reader's cache. Until
this section, every file a release served stood in the release's own folder, `r/<id>/`, so a reader who came back after a
new release fetched everything again, unchanged files too, under the new release's address. Now each file a page
fetches stands at an address made of its own content, in a store the releases share, and keeps that address for as long
as its bytes are the same. Where this section and an earlier one differ, this section stands; a release staged before it
stays exactly as it was (below).

### The store

`SITE/r/store/`, beside the releases. `store` is the store's name and never a release's id (the staging, `--release` and
`--unlisted` refuse it). Two kinds of object:

- **A file object**, at `/r/store/<hash>/<name>`: `<hash>` is the first 32 lower-case hex characters of the SHA-256 of its
  bytes, and `<name>` the file's own last segment.
- **A folder object**, at `/r/store/<hash>/<folder>/…`, for files that name each other by relative paths and so stay
  together: `<hash>` is the first 32 characters of the SHA-256 of the folder's **listing**, one line for each file of
  the folder,

  ```
  <its SHA-256, 64 lower-case hex characters><two spaces><its path inside the folder, with "/">\n
  ```

  in the order of the paths' UTF-8 bytes, the last line ending in a line feed too; the folder's own name is not in it,
  and the compressed copies (`.br`, `.gz`) are left out. It is what `sha256sum` writes for the folder's files sorted
  bytewise (`find . -type f ! -name '*.br' ! -name '*.gz' | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum`, run
  inside the folder), which the store's test holds on the tracked fonts.

An object is written once and never changed. Nothing of a release (its id, its date, its base address) is in any object,
so two releases that hold the same bytes hold the same object. What goes where:

| Where | What |
| --- | --- |
| A file object each | every file the staged folder holds beside the page: the runs, the shapes, the proteins, the machines, the models, the catalogue, the cards and their details, the claims (`laws/claims.json`), the stills; three.js (`three.module.min.js` and the `three.core.js` it imports, each written short from the package's own) and its licence; the page's own module script (`viewer.js`) and its scene (`scene.json`) |
| A folder object each | each play package the release carries (`packages/<id>/` before); the fonts (the tracked `vendor/fonts/`: the families' files, their licences and `fonts.css`, which names them relatively) |
| The release's own folder, `r/<id>/` | `index.html`, `root.html`, `unlisted.html`, `share.jpg`, `robots.txt`, `sitemap.xml`, `llms.txt`, `packages/index.json` (the list the page reads), `release.json`, and their compressed copies |
| Never in the store | an unlisted experiment's package, which stays in its own folder outside the site's (section 11) |

### Writing an object, and holding one that stands

The staging works out every object the release needs before it writes anything. An object that stands already is held
to its bytes (a file's; a folder's every file, and nothing more than its files and their compressed copies; each
compressed copy unpacking to its file's bytes) and is not written again. **An address that stands with other bytes is
refused, never written over**, and the staging then writes nothing, the release's folder included. A new object is
written under a hidden name inside its hash's folder (`.<name>.writing-<process>`, which the example server answers as a
missing page) and moved into place whole: a file by a hard link, which never replaces anything that stands, its
compressed copies placed before it; a folder by one rename. So an object is there complete or not at all, and a
reader never gets half of one. Two stagings that write the same object at once both end with the one object: the second
finds it standing and holds it.

With `--compress`, a new object gets its `.br` and `.gz` copies beside each file where they are smaller, as a release's
own files do, and `--compress-cache` keeps them by the file's SHA-256 as before. An object that stands keeps the copies it
was written with: none are added later (the staging says how many objects stand without copies; the server compresses
text as it sends it).

**Nothing is ever removed from the store** by any step of the staging. `--retain` counts and removes releases alone, and
says that the store is no release. `node tools/stage_site.mjs --site SITE --store` lists every object with its bytes, and
the objects no release standing in `r/` names, with theirs; it removes nothing. Removing an object is the owner's step
by hand, and only one that `--store` says no standing release names.

### The files block

Each page a release writes (`index.html`, `root.html`, `unlisted.html`) carries one block in its head, directly after the
host profile, never inside `<cells-viewer>` (whose first JSON block, on the artifact, is its scene):

```html
<script type="application/json" id="cells-files">{"format":"cells.visualizer.files@1","store":"/r/store/","files":{"cards.json":"<hash>","packages/m0-free-rotor/":"<hash>","runs/sheet--a.json":"<hash>"}}</script>
```

Each key is a path as the page asks for it, relative to its base; its value is its object's hash. A key that does not end
in `/` is a file, at `store + hash + "/" + its last segment`; one that ends in `/` is a folder object, and a path under it
is at `store + hash + "/" + the folder's last segment + "/" + the rest`. The exact file key is looked for first, then the
longest folder key. **A path with no entry is asked as it is**, relative to the page's base: `packages/index.json` is one,
and every path on a page with no block (the artifact, the local server, a release staged before the store). A block
that cannot be read is as no block, and what was wrong is kept for the checks. The page's reader of it is
`src/core/files.js`.

A key has one form: no leading `./` or `/`, no `..` or `.` segment, no empty segment, no query or fragment, no backslash,
and each segment of letters, digits and `- . _ ~ ! $ & ' ( ) * + , ; = @` alone (the characters the page reads a key's
segment of: a block with any other key is no block to it). The staging refuses any other key by name.

`index.html` and `root.html` name every file the page fetches beside it and every package the release carries;
`unlisted.html` the same files and no package. three.js and the fonts are not in the block: the page's script imports
three.js at its addresses in the store (as the one of its files imports the other), and the page links the fonts' sheet at its address, each written there by the
staging's two counted rewrites (the module import and the style sheet's link are not fetched through the block).

### The page as a shell

The staged page's one module script and its scene leave the page, each a file object, named by
`<script type="module" src="/r/store/<hash>/viewer.js">` and by the viewer's element's
`src="/r/store/<hash>/scene.json"` (the viewer fetches its scene there where its element holds none). The pages keep
the head, the host profile, the files block, the text for a reader without script and the cover. The script is not
split. A release whose script and scene do not change sends only the shell again; its `inline_scripts` (section 6) are
now the two classic scripts alone, and the module runs from the site's own address, which `script-src 'self'` allows.
The artifact's page and the local server's are not touched. The staging refuses a page with other than one module
script, or whose viewer's element holds other than one JSON block or names a scene already, and holds that putting the
two back into the shell gives back the page. The site's words, the scene's revision and the replay cards' openings are
read from the staged page, before the scene leaves it.

**The script is served written short** (28 December 2026; `minified` in `tools/lib/build_page.mjs`, by the bundler
itself): 2.96 MB for 5.07, and as sent 786 kB for 1,040. Its words, its shaders and the names of what its objects hold are as they
were; the names of its variables, functions and classes are not, so an error on the page still says what is wrong and no
longer names the function it is in. The licence of three.js stands before it, for it holds add-on modules of three.js.
The public pages and the unlisted one name the same script. What is read or refused by the script's text (the views'
names, a module from outside the folder, a path of this machine) is read from the staged page's own, before; the staging
then holds that the short one imports three.js as often and from the same address. `shell.plain_script` in `release.json`
gives the bytes and SHA-256 of the script it was made from, and the bundler's version.

Which check runs on which: `npm test`, the local server and so the browser checks run on the plain script, and
`tools/check_site.mjs` on a staged site's own. Any browser check runs on the short one with `CELLS_PAGE_SCRIPT=served`
before it, as the whole set does: `CELLS_PAGE_SCRIPT=served node tools/check_all.mjs --release`, before a release is staged.

**The four files the first picture waits for are asked for by the head** (`firstFiles`): the script and three.js's two by
`modulepreload`, the scene by `preload`. Before, each was found by the one before it: three.js once the script had been
read, and the scene once both ran. Each is asked for in the way the page then asks for it, so that the browser gives the page
the copy it has; a `preload` that differs in that (its `crossorigin`) is fetched twice. The unlisted page asks for them after its
`no-referrer`.

### What release.json holds

Still `cells.visualizer.release@1`; besides what it held (section 10):

- `files`: the release's own files alone, each with its bytes, SHA-256, format and copies.
- `block`: the block's format, element and store, how many keys the public pages' block holds and the unlisted page's.
- `shell`: the script's and the scene's addresses, the script it was written short from (`plain_script`), the addresses the
  head asks for at once (`first_files`), and the bytes of each page.
- `totals.store`: the objects the release uses, their files and bytes, their copies' bytes, and what this staging wrote.
- `store`: the folder (`r/store/`), the address (`/r/store/`), the hash and the listing in words, and `objects`, one for
  each object the release uses: its `key` (the path the release held it at before the store, and the page asks for it
  at; `null` for the page's script and scene, which have a `role` instead), its `address`, its `kind`, its `bytes`, its
  `sha256` (a file's) or `listing_sha256` and `files` (a folder's, each file with its path, bytes, SHA-256, format and
  copies), its copies (`br`, `gz`: bytes and SHA-256), and `written` (whether this staging wrote it or found it standing).

`verifyRelease` holds every object the release lists: its address is its content's, each file is there with its bytes,
each listed copy with its, and nothing stands in a folder object or beside a file object that the list does not name.
`--release` and `--unlisted` run it before they move a pointer, and `node tools/stage_site.mjs --site SITE --id vNN
--verify` runs it alone. A release staged before the store has no `store` in its `release.json`, no block in its pages
and its files in its own folder: it stands as it is and is held to its own list as before.

`llms.txt` names each file at its address as it now is: a release's own in its folder, the store's in the store.

### That a package keeps its address

A package's address is that of its listing, so it keeps its address only if making it again gives the same bytes. Measured
before the store was built: the nine packages of the site's list made twice from one tree with no cache gave the same
1,313 paths and 251,776,911 bytes, every file's SHA-256 the same, and the same as the kept copies of the same packages
made earlier in other trees at other paths.

### What the server must do

**Nothing new.** `/r/store/` is under `/r/`, so the example server already sends every object with
`public, max-age=31536000, immutable` and `noindex`, its `.br` and `.gz` copies by `precompressed br gzip` (an object's
copies stand beside its files, as a release's do), and the hidden names an object is written under as a missing page.
The page's script and scene come from the site itself, which the content policy allows. `deploy/caddy/site.caddy` gains a
comment, and no directive. A server other than the example needs only to serve `/r/store/` as it serves the rest of `/r/`,
and never to change an object's bytes.

### What the page does with it

The page's side of this round reads the block (`src/core/files.js`) wherever it fetches a file beside it or a package's
file, and on a site's public page keeps a package's data files in the browser's Cache Storage by their SHA-256, so that
a package opened again in the same browser is not fetched again; never on an unlisted page or a local one. The reader's
whole check at open is unchanged.

### What the site's check holds

`tools/check_site.mjs` serves the store as the example server does: under `/r/`, a year and immutable, its copies sent
where asked for, its hidden names as a missing page. A release staged before the store (its `release.json` lists no
store objects and no shell, and its pages carry no files block) is refused in words: it has no keep and its files stand
in its own folder, so it is checked by the check of the commit it was staged at, whose rows (no keep on the public page
among them) are the right ones for it. The rows of section 11 that said a file came from the release's
own folder now hold the address the files block gives; the planted copy of a release holds the release's objects
beside it in its own store, and a fault in the page's script is planted in a changed copy of the script that the
planted page names. New rows, each with its planted fault:

| Row | Planted, and caught |
| --- | --- |
| Each key of the files block answers at its address in the store (a year, immutable) and as missing at the release's folder; the root page's block is the release page's, and the unlisted page's the same files and no package | A key at another hash |
| The shell: each page (the root, the release's, the unlisted) holds no module script and no scene of its own and names the store's, which answer with the bytes `release.json` lists; each page's raw bytes are its listed bytes, and the bytes as sent (brotli and gzip) are recorded | The old whole page (the script and the scene put back into the shell) served as the root page |
| In the browser, over every request of the run's visits made while the site is served as staged: each under `/r/<id>/` is a file of the release's own, each under `/r/store/` at an address `release.json` lists, none elsewhere; the script, the scene, three.js, the fonts, the cards and a package's files each asked there | The root page with its files block taken out: it asks for the cards at the release's folder |
| One visit to a package fetches no data file twice (each package, at both pages) | The page fetching one of its data files again |
| On the public page, a package's second visit in the same browser fetches no data file, its first having fetched them; the keep's own account (`account()`) says the first kept one copy for each digest fetched and found none, and the second found every data file in Cache Storage and let none go; every run's check sound both times; and the site's Cache Storage holds that package's keep (`cells-keep-2-<its hash>`) alone | The keep let go between the two visits: the second fetches the data files again, and its keep finds none |
| About on the public page, a package open and its data kept: its part holds the About words' `kept` sentence, the line "Kept now: <the keep's total> of replay data." and the button "Forget kept replay data", seen | Cache Storage cleared before About opens: the line says nothing is kept, and there is no button |
| That button pressed: the line reads "Forgotten: nothing is kept now, and nothing more is kept until the page is opened again.", the browser lists no cache of the keep, and the package open goes on playing | A Cache Storage that refuses every delete: the keep's cache stays |
| About on the unlisted page: no part on what this browser keeps, and Cache Storage holds nothing of the site's | Such a part put into its panel; a keep's cache opened |
| With `--twin <id>`: a release staged twice from one tree (one commit, one staged page) shares every object, each key and role at one address in both, the later staging having written none, and the twin held to its own list | The twin's list with one object at another address |

Each package's visit clears the site's Cache Storage first, so that it fetches what a first visit fetches; the second
visit of the keep's row does not. The unlisted page's own row is kept: its second visit fetches every data file again,
and Cache Storage holds nothing of the site's.

Measured on a scratch site (21 December 2026). The first release staged into an empty site wrote 509 objects (1,819
files, 434.95 MB, 837.45 MB with their compressed copies) and 17 files of its own. A release staged later from a tree
whose page's script alone had changed wrote one object, the script (4,530,087 bytes, with its two copies 6.7 MB on the
drive), and its 17 files: the scene, three.js, the fonts, every file beside the page and all nine packages kept their
addresses. A release staged again from the same tree wrote no object. Each page is a shell of 58,900 bytes (`index.html`;
14,899 as its brotli copy); the old whole page was 6,938,196 bytes. On the public page, the keep's first visit of a
package fetched its 12 data files and kept each (241,472 bytes); the second visit in the same browser fetched none, its
keep finding all 12.

The cover's two rows on a line too slow to draw said the document was still `loading`. A shell's HTML is read at once,
so the document is `interactive` while the script comes; the rows now say what `loading` said of the whole page, that
the page's script has not run: its element (`cells-viewer`, which the script defines as it runs) not yet defined, and
the document not complete.
