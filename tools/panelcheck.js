// Syntax-check the DuckyCode panel's inline script as it is emitted (catches escaping mistakes in the template).
const src = require('fs').readFileSync(process.argv[2], 'utf8');
const m = /function panelHtml[\s\S]*?\n}\n/.exec(src)[0];
const ICONS = new Function(/const ICONS = ([\s\S]*?\n});/.exec(src)[0] + 'return ICONS;')();
const html = new Function('ICONS', m + 'return panelHtml;')(ICONS)({ cspSource: 'x' }, 'm.js');
const scripts = [...html.matchAll(/<script nonce="[^"]*">([\s\S]*?)<\/script>/g)].map(x => x[1]);
for (const s of scripts) { new Function(s); }
console.log('panel script ok');
