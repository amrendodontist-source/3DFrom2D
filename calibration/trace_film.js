// Drive the Canal Tracer headlessly on one film: several canals, crown-to-apex clicks, then a clean screenshot.
// usage: node calibration/trace_film.js spec.json   spec = {file, w, h, out, canals:[{name, pts:[[x,y],...]}], start?: 'c'|'o', page?: url}
const {chromium} = require('playwright');
const fs = require('fs');
const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({viewport: {width: 1300, height: 900}});
  const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto(spec.page || 'file://' + require('path').resolve(__dirname, '../tracer/index.html'));
  await p.waitForTimeout(600);
  await p.setInputFiles('#file', [spec.file]);
  await p.waitForTimeout(1500);
  await p.click('#fit'); if (spec.start) await p.selectOption('#start', spec.start);
  await p.waitForTimeout(300);
  await p.evaluate(() => { for (const e of document.querySelectorAll('#viewer *:not(#cv)')) e.style.pointerEvents = 'none'; });
  const r = await p.evaluate(() => { const c = document.getElementById('cv').getBoundingClientRect(); return {l: c.left, t: c.top, w: c.width, h: c.height}; });
  const s = Math.min(r.w / spec.w, r.h / spec.h) * .96, ox = (r.w - spec.w * s) / 2, oy = (r.h - spec.h * s) / 2;
  for (const c of spec.canals) {
    await p.selectOption('#newName', c.name);
    await p.click('#addCanal');
    for (const [x, y] of c.pts) {
      await p.mouse.click(r.l + ox + x * s, r.t + oy + y * s);
      await p.waitForTimeout(2500);
    }
  }
  const rows = await p.$$eval('#canals tr', trs => trs.map(t => [...t.querySelectorAll('td')].map(td => td.innerText.trim()).join(' | ')));
  console.log(JSON.stringify({errs, rows}));
  await p.evaluate(() => { for (const e of document.querySelectorAll('#viewer > *:not(#cv)')) e.style.visibility = 'hidden'; });
  await p.waitForTimeout(200);
  await p.screenshot({path: spec.out, clip: {x: r.l + ox, y: r.t + oy, width: spec.w * s, height: spec.h * s}});
  await b.close();
})();
