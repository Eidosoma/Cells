#!/usr/bin/env node
// The play packages the site carries, made from the checkout (docs/HOSTING_AND_API.md, section 11): each package the
// tracked list names (data/site/packages.json), packed by the packager into OUT/<id>/, from a source package of the
// tree, from a fixture the fixtures' maker writes, or from the one source package a maker of the checkout writes (an
// entry `"from": { "maker": "tools/<name>.py" }`). Nothing is computed and nothing filled in here: they are the
// packager's own play packages. The site's staging then carries exactly these (tools/stage_site.mjs --packages OUT).
//
//   node tools/make_site_packages.mjs --out OUT [--list FILE] [--makers DIR] [--cache DIR]
//
// OUT must not exist yet, or be empty. The fixtures and what a maker writes go into OUT.work, which is removed once they
// are packed. --makers DIR stands for the checkout's tools/ where a list names a maker (a test's or a check's own maker,
// in its scratch); the checkout's own tools/ unless given. --cache DIR keeps each package made, by every file it was made
// from (what its maker, the fixtures' maker and the packager read, and a source folder's files): a package none of whose
// files has changed is copied from there, not made again (tools/lib/site_packages.mjs, makeSitePackages). The staging
// holds a kept package to all it holds a made one to.

import path from "node:path";
import { makeSitePackages, readPackageList, PACKAGE_LIST } from "./lib/site_packages.mjs";

const args = process.argv.slice(2);
const value = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
try {
  if (!value("--out")) throw Object.assign(new Error("--out names the folder the packages are made into"), { refused: true });
  const list = readPackageList(value("--list") ? path.resolve(value("--list")) : PACKAGE_LIST);
  const began = Date.now();
  const made = await makeSitePackages({ list, out: path.resolve(value("--out")), ...(value("--makers") ? { makers: path.resolve(value("--makers")) } : {}), ...(value("--cache") ? { cache: path.resolve(value("--cache")) } : {}) });
  const kept = made.filter((item) => item.kept).length;
  console.log(`${made.length} package${made.length === 1 ? "" : "s"} made into ${path.basename(path.resolve(value("--out")))}: ${made.map((item) => `${item.id}${item.listed ? "" : " (carried and not listed)"}`).join(", ")}${value("--cache") ? `; ${kept} kept from an earlier make, ${made.length - kept} made` : ""} (${((Date.now() - began) / 1000).toFixed(1)} s)`);
} catch (error) {
  console.error(error.refused ? `refused: ${error.message}` : error.stack || String(error));
  process.exit(1);
}
