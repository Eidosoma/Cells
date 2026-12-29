// The one place the viewer imports three.js from. The build maps "three" to the
// pinned CDN files for published pages, or to the local copies for offline use.
//
// The picture was made with three.js r170, and is ours to change on purpose, not by way of the library. What later versions draw
// otherwise is kept as it was in core/settled, and takes three.js's place here:
//   light.js         how light and shadow fall on a lit surface: shader texts, put in place before anything reads them;
//   surroundings.js  how the surroundings that a glossy surface mirrors are softened (`PMREMGenerator`);
//   shapes.js        capsules and turned shapes;
//   reach.js         how near a press must come to a line or a point.
// (contact.js and glow.js are the passes that core/passes.js uses.)
//
// One thing has no file: light added to the picture is `blending: CustomBlending, blendDst: OneFactor` here, which is what `AdditiveBlending`
// was. three.js's own now adds a thing's whole cover to the canvas's, however faint the light is, and the page behind it goes dark.
import "./core/settled/light.js";
import "./core/settled/reach.js";
export * from "three";
export { CapsuleGeometry, LatheGeometry } from "./core/settled/shapes.js";
export { PMREMGenerator } from "./core/settled/surroundings.js";
