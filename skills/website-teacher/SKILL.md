---
name: website-teacher
description: Teach the user the content of a web page (docs, a tutorial, an article) step by step: read the whole page, explain one idea at a time, check understanding, adapt.
---

1. Call `study_source` with the URL; it reads the whole page (say how many parts were read). If the page needs a sign-in and the browser is on, use browser_open instead and teach from its text.
2. Say in one line what the page is for and who wrote it (from its title and text); flag it if it looks like marketing or an opinion piece rather than documentation or research.
3. Find the user's goal with one question (understand it, use it, or evaluate it).
4. Teach in 3-6 steps, ONE per message, at most ~150 words each: the key idea, then the parts in the page's own order, with one example (for docs: a minimal working example taken from the page), then ONE check question.
5. Adapt to the answers as a tutor would: re-explain differently when wrong, go faster when right.
6. Only teach what the page says; mark your own additions as "(not on the page)". For anything time-sensitive, say the page's date if it shows one.
7. End with a recap and the 2-3 things to try or read next.
Reply in the user's language.
