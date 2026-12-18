// Right-click menu: save a link (a PDF, an arXiv or DOI link) or the whole page to the paper library.
import { readMeta, savePaper, looksPdf } from './common.js';

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: 'save-link', title: 'Save link to paper library', contexts: ['link'] });
  chrome.contextMenus.create({ id: 'save-page', title: 'Save this paper to the library', contexts: ['page', 'frame'] });
});

function notify(ok, text) {
  chrome.notifications.create({ type: 'basic', iconUrl: 'icon128.png', title: ok ? 'Saved to the paper library' : 'Not saved', message: String(text).slice(0, 300) });
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  try {
    let meta;
    if (info.menuItemId === 'save-link') {
      meta = { url: info.linkUrl, title: (info.selectionText || '').trim() };
      if (looksPdf(info.linkUrl)) meta.pdf_url = info.linkUrl;
    } else {
      meta = await readMeta(tab);
    }
    chrome.action.setBadgeText({ text: '…', tabId: tab.id });
    const r = await savePaper(meta, { wantPdf: true });
    chrome.action.setBadgeText({ text: r.ok ? '✓' : '!', tabId: tab.id });
    notify(r.ok, r.message);
  } catch (e) {
    chrome.action.setBadgeText({ text: '!', tabId: tab.id });
    notify(false, e.message || e);
  }
});
