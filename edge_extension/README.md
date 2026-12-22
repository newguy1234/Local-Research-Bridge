# Edge extension: save papers to the library

Saves the paper you are looking at (or a PDF link) into the shared paper library
(`OneDrive\PaperLibrary` by default, or wherever Settings → Paper library points), with its PDF.
Muse, the local agents and the MCP clients all see it at once.

## Install (once)
1. Open `edge://extensions` in Edge.
2. Turn on **Developer mode** (bottom left).
3. Click **Load unpacked** and pick this folder: `Desktop\Local Research Bridge\edge_extension`.
4. Optional: click the puzzle-piece icon in the toolbar and pin **Local Research Bridge: save papers**.

The app must be running (it listens on `http://127.0.0.1:8790`). Everything stays on this PC.

## Use
- **Toolbar button** on a paper page (arXiv, ACL Anthology, OpenReview, publisher pages, or a PDF tab):
  it reads the title, authors, DOI/arXiv id, year, venue and abstract from the page, says whether the paper is
  already in the library, and saves it with optional tags and a note. "Save the PDF too" stores the PDF as well.
  The box at the bottom searches the library.
- **Right-click a link** → *Save link to paper library* (a PDF, arXiv or DOI link).
- **Right-click a page** → *Save this paper to the library*.

## Where the PDF comes from
1. Your browser fetches it with your own access (the site you are on). For a PDF on another site, Edge asks once
   for permission to read that site.
2. If that fails, the app downloads it: the PDF link, then arXiv, then an open-access copy listed by OpenAlex.

It must really be a PDF (a login page is not saved as one), at most 60 MB, and an existing file is never
overwritten. Shadow libraries (Sci-Hub, LibGen, Anna's Archive, Z-Library, ...) are refused.

## Safety
The app accepts write requests only from its own window, from a browser extension, or from programs on this PC.
Requests sent by websites are refused, and so are requests addressed to any host other than 127.0.0.1/localhost.
