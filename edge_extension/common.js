// Shared by the popup and the right-click menu: talk to the app, read a page's paper metadata, fetch a PDF with
// your own browser access, and save it to the library.
export const DEFAULT_APP = 'http://127.0.0.1:8790';

export async function appUrl() {
  const { app } = await chrome.storage.local.get('app');
  return (app || DEFAULT_APP).replace(/\/+$/, '');
}

export async function api(path, body) {
  const base = await appUrl();
  let r;
  try {
    r = await fetch(base + path, body === undefined ? {} :
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch (e) {
    throw new Error('The Local Research Bridge app is not running (' + base + '). Start it, then try again.');
  }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || j.message || ('HTTP ' + r.status));
  return j;
}

// Runs inside the page: the citation_* tags that publishers, arXiv, ACL Anthology, OpenReview and Google Scholar use.
export function pageMeta() {
  const m = n => [...document.querySelectorAll(`meta[name="${n}" i], meta[property="${n}" i]`)].map(e => (e.content || '').trim()).filter(Boolean);
  const first = (...names) => { for (const n of names) { const v = m(n)[0]; if (v) return v; } return ''; };
  return {
    title: first('citation_title', 'dc.title', 'og:title') || document.title,
    authors: m('citation_author').length ? m('citation_author') : m('dc.creator'),
    doi: first('citation_doi', 'dc.identifier', 'prism.doi').replace(/^(doi:|https?:\/\/(dx\.)?doi\.org\/)/i, ''),
    arxiv: first('citation_arxiv_id'),
    pdf_url: first('citation_pdf_url'),
    year: (first('citation_publication_date', 'citation_date', 'citation_online_date', 'dc.date') || '').slice(0, 4),
    venue: first('citation_journal_title', 'citation_conference_title', 'citation_inbook_title'),
    abstract: (() => {  // the paper's own abstract; a site's generic description is often an author list
      const tag = first('citation_abstract', 'dc.description');
      const el = document.querySelector('blockquote.abstract, .acl-abstract, #abstract, section.abstract, div.abstract, .abstract-content, [class*="abstract" i] p');
      const dom = el ? el.innerText.replace(/^\s*abstract[:.\s]*/i, '') : '';
      const og = first('og:description', 'description');
      return (tag || dom || (og.length > 300 ? og : '')).trim().slice(0, 5000);
    })(),
    isPdf: document.contentType === 'application/pdf',
  };
}

export const looksPdf = u => /\.pdf($|[?#])/i.test(u || '') || /\/(doi\/)?(e)?pdf\//i.test(u || '') || /openreview\.net\/pdf/i.test(u || '');

export async function readMeta(tab) {
  const meta = { title: tab.title || '', url: tab.url || '' };
  try {
    const [{ result }] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: pageMeta });
    for (const [k, v] of Object.entries(result || {})) if (v && (!Array.isArray(v) || v.length)) meta[k] = v;
  } catch (e) {  // Edge's PDF viewer (or a protected page) runs no scripts: treat an http(s) tab as a possible PDF;
    if (/^https?:/i.test(tab.url || '')) meta.maybePdf = true;  // fetchPdf checks the bytes before anything is saved
  }
  if (meta.isPdf || looksPdf(tab.url)) { meta.isPdf = true; meta.pdf_url = meta.pdf_url || tab.url; }
  else if (meta.maybePdf && !meta.pdf_url) meta.pdf_url = tab.url;
  if (meta.pdf_url) { try { meta.pdf_url = new URL(meta.pdf_url, tab.url).href; } catch (e) { /* keep as is */ } }
  return meta;
}

function b64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

// Fetch the PDF with your own access (your cookies for the site you are on). Throws if it is not a PDF.
export async function fetchPdf(url) {
  const r = await fetch(url, { credentials: 'include' });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes.length < 5 || String.fromCharCode(...bytes.subarray(0, 4)) !== '%PDF') throw new Error('the link gave a web page, not a PDF');
  if (bytes.length > 60 * 2 ** 20) throw new Error('the PDF is larger than 60 MB');
  return b64(bytes);
}

// opts: { wantPdf, tags, notes, project }. The browser tries first (your access); the app falls back to open-access copies.
export async function savePaper(meta, opts = {}) {
  const body = { ...meta, tags: opts.tags || [], notes: opts.notes || '', project: opts.project || '', want_pdf: opts.wantPdf !== false };
  delete body.isPdf; delete body.maybePdf;
  let browserNote = '';
  if (opts.wantPdf !== false && meta.pdf_url) {
    try { body.pdf_b64 = await fetchPdf(meta.pdf_url); } catch (e) { browserNote = String(e.message || e); }
  }
  const r = await api('/api/ext/save', body);
  if (browserNote && r.ok && /no PDF/.test(r.message || '')) r.message += ` (browser: ${browserNote})`;
  return r;
}
