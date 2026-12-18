import { api, appUrl, readMeta, savePaper, DEFAULT_APP } from './common.js';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
let meta = {}, tab = null;

function showIds() {
  const bits = [];
  if (meta.arxiv) bits.push('arXiv ' + meta.arxiv);
  if (meta.doi) bits.push('DOI ' + meta.doi);
  if (meta.year) bits.push(meta.year);
  if (meta.authors && meta.authors.length) bits.push(meta.authors.slice(0, 3).join(', ') + (meta.authors.length > 3 ? ' et al.' : ''));
  if (meta.venue) bits.push(meta.venue);
  $('ids').textContent = bits.join(' · ') || 'No identifiers found on this page: the title and address will be saved.';
  $('pdfsrc').textContent = meta.pdf_url ? (meta.isPdf ? 'this tab is the PDF' : 'PDF link found') : (meta.arxiv || meta.doi ? 'app will look for an open copy' : 'no PDF link found');
}

async function init() {
  $('app').value = await appUrl();
  [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  meta = await readMeta(tab);
  $('title').value = meta.title || '';
  showIds();
  try {
    const p = await api('/api/ext/ping');
    $('state').textContent = `${p.papers.toLocaleString()} papers`;
  } catch (e) {
    $('state').textContent = 'app not running';
    $('result').className = 'err'; $('result').textContent = e.message; $('save').disabled = true;
    return;
  }
  try {
    const c = await api('/api/ext/check', { title: meta.title, doi: meta.doi, arxiv: meta.arxiv, url: meta.url });
    if (c.arxiv && !meta.arxiv) meta.arxiv = c.arxiv;
    if (c.doi && !meta.doi) meta.doi = c.doi;
    showIds();
    $('inlib').innerHTML = c.in_library
      ? `<span class="badge in">already in the library${c.has_pdf ? ' · with PDF' : ' · no PDF yet'}</span> <span class="k">${esc(c.id)}</span>`
      : '<span class="badge new">not in the library yet</span>';
    if (c.in_library && c.has_pdf) $('wantPdf').checked = false;
  } catch (e) { /* the check is a convenience only */ }
}

async function needAccess(url) {
  // The browser may fetch the tab's own site (you clicked the extension there). Another site needs your permission once.
  try {
    const o = new URL(url).origin, t = new URL(tab.url).origin;
    if (o === t) return true;
    return await chrome.permissions.request({ origins: [o + '/*'] });
  } catch (e) { return false; }
}

$('save').onclick = async () => {
  $('save').disabled = true; $('busy').textContent = 'saving…'; $('result').textContent = ''; $('result').className = '';
  try {
    const m = { ...meta, title: $('title').value.trim() };
    if ($('wantPdf').checked && m.pdf_url && !(await needAccess(m.pdf_url))) delete m.pdf_b64;  // the app will try open copies
    const r = await savePaper(m, {
      wantPdf: $('wantPdf').checked,
      tags: $('tags').value.split(',').map(x => x.trim()).filter(Boolean),
      notes: $('notes').value.trim(),
    });
    $('result').className = r.ok ? 'ok' : 'err';
    $('result').textContent = r.message || (r.ok ? 'Saved.' : 'Not saved.');
    if (r.ok) $('inlib').innerHTML = `<span class="badge in">in the library</span> <span class="k">${esc(r.id)}</span>`;
  } catch (e) {
    $('result').className = 'err'; $('result').textContent = e.message || String(e);
  }
  $('busy').textContent = ''; $('save').disabled = false;
};

let qt;
$('q').oninput = () => {
  clearTimeout(qt);
  qt = setTimeout(async () => {
    const q = $('q').value.trim();
    if (q.length < 3) { $('hits').innerHTML = ''; return; }
    try {
      const ps = await api('/api/papers?q=' + encodeURIComponent(q));
      $('hits').innerHTML = ps.slice(0, 8).map(p => `<div><span class="t">${esc(p.title || p.id)}</span> <span class="m">${esc(p.year || '')} · ${esc(p.id)}${p.pdf ? ' · PDF' : ''}</span></div>`).join('') || '<div class="m">No matches.</div>';
    } catch (e) { $('hits').innerHTML = `<div class="m">${esc(e.message)}</div>`; }
  }, 250);
};

$('app').onchange = async () => { await chrome.storage.local.set({ app: $('app').value.trim() || DEFAULT_APP }); init(); };
$('open').onclick = async () => chrome.tabs.create({ url: await appUrl() });
init();
