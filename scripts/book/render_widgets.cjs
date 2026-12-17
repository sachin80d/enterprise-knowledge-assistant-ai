// Render the book's JSX diagram widgets to standalone SVG files (light + dark via prefers-color-scheme).
// usage: node render.cjs widgets.json outdir
const fs = require('fs'), path = require('path'), Module = require('module');
const esbuild = require('/home/spyke/Documents/projects/sachin-portfolio/node_modules/esbuild');
const React = require('/home/spyke/Documents/projects/brickface/node_modules/react');
const { renderToStaticMarkup } = require('/home/spyke/Documents/projects/brickface/node_modules/react-dom/server');
const [, , inFile, outDir] = process.argv;
const widgets = JSON.parse(fs.readFileSync(inFile, 'utf8'));
fs.mkdirSync(outDir, { recursive: true });
const used = new Set();
const out = [];
for (const w of widgets) {
  try {
    const js = esbuild.transformSync(w.code, { loader: 'jsx', format: 'cjs', jsxFactory: 'React.createElement', jsxFragment: 'React.Fragment' }).code;
    const m = { exports: {} };
    const claude = { Visualize: ({ sources, children }) => { const rows = sources && sources.rows ? sources.rows.data : []; const datum = () => ({}); return children({ rows, datum, data: rows }); } };
    new Function('module', 'exports', 'React', 'require', 'claude', js)(m, m.exports, React, () => React, claude);
    const C = m.exports.default;
    let svg = renderToStaticMarkup(React.createElement(C, {}));
    for (const v of svg.matchAll(/var\((--[\w-]+)\)/g)) used.add(v[1]);
    if (!svg.includes('xmlns=')) svg = svg.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"');
    svg = svg.replace(/(<svg[^>]*>)/, '$1<style>@@VARS@@</style>');
    const name = `fig-${String(w.n).padStart(2, '0')}.svg`;
    fs.writeFileSync(path.join(outDir, name), svg);
    out.push({ n: w.n, name, ok: true });
  } catch (e) { out.push({ n: w.n, ok: false, err: String(e).slice(0, 300) }); }
}
fs.writeFileSync(path.join(outDir, '_vars.json'), JSON.stringify([...used].sort()));
console.log(JSON.stringify(out));
