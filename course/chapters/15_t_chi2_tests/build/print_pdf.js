// print_pdf.js — рендерит формулы KaTeX в HTML от pandoc и печатает PDF через Chromium.
// Использование: node print_pdf.js <input.html> <output.pdf> [текст колонтитула]
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const [inp, out, footer] = process.argv.slice(2);
  const katexDir = path.join(__dirname, 'node_modules', 'katex', 'dist');
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(inp), { waitUntil: 'load' });
  await page.addStyleTag({ url: 'file://' + path.join(katexDir, 'katex.min.css') });
  await page.addScriptTag({ path: path.join(katexDir, 'katex.min.js') });
  const errors = await page.evaluate(() => {
    const errs = [];
    document.querySelectorAll('span.math').forEach((el) => {
      let tex = el.textContent.trim();
      const display = el.classList.contains('display');
      tex = tex.replace(/^\\\(|\\\)$/g, '').replace(/^\\\[|\\\]$/g, '');
      try {
        katex.render(tex, el, { displayMode: display, throwOnError: true, strict: 'ignore' });
      } catch (e) {
        errs.push(tex.slice(0, 80) + ' :: ' + e.message);
        katex.render(tex, el, { displayMode: display, throwOnError: false });
      }
    });
    return errs;
  });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForFunction(() => Array.from(document.images).every((i) => i.complete));
  await page.pdf({
    path: out,
    format: 'A4',
    printBackground: true,
    margin: { top: '18mm', bottom: '20mm', left: '18mm', right: '18mm' },
    displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate:
      '<div style="font-size:8pt;width:100%;text-align:center;color:#777;font-family:DejaVu Serif">' +
      (footer || '') + ' — <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  });
  await browser.close();
  console.log(JSON.stringify({ katex_errors: errors.length, errors }, null, 1));
  if (errors.length) process.exit(2);
})();
