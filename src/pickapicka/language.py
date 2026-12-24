"""The languages the interface is shown in.

The page (index.html, app.js) is written in English, and so is what the server
says. web/lang/<tag>.json has each language's words for it, found by the English:

- "terms": names that can stay in English when the rest does not, by group
  (TERM_GROUPS). People learn an editor's words from videos and other editors,
  often in English, so which of them to translate is theirs to choose.
- "text": the rest of the page's sentences.
- "server": what the server says. "{0}" stands for whatever is filled in.

web/i18n.js does the translating, in the browser: what this module sends is only
the words. tools/languages.py lists what a language still lacks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LANG_DIR = Path(__file__).parent / "web" / "lang"

# By the tag a browser uses, each named in itself.
LANGUAGES = {"en": "English", "ko": "한국어", "ja": "日本語", "zh-Hans": "简体中文"}
# What can be kept in English: the editor's controls, the words of culling, the
# names of the app's own looks and film stocks.
TERM_GROUPS = ("adjust", "cull", "looks")


def catalogue(tag: str) -> dict[str, Any]:
    """A language's words, or none for English."""
    if tag == "en":
        return {"terms": {}, "text": {}, "server": {}}
    return json.loads((LANG_DIR / f"{tag}.json").read_text(encoding="utf-8"))


def from_browser(accept_language: str) -> str:
    """The first language of an Accept-Language header that there is, or English.

    Chinese written in the traditional way ("zh-TW", "zh-Hant") is not the
    simplified one, and gets the next language in the list instead."""
    wanted = []
    for i, part in enumerate(accept_language.split(",")):
        tag, _, q = part.strip().partition(";q=")
        if tag:
            wanted.append((-float(q or 1), i, tag.lower()))
    for _, _, tag in sorted(wanted):
        base, *rest = tag.split("-")
        if base == "zh":
            if not {"tw", "hk", "mo", "hant"} & set(rest):
                return "zh-Hans"
        elif base in LANGUAGES:
            return base
    return "en"


def for_page(setting: dict[str, Any], accept_language: str) -> dict[str, Any]:
    """What i18n.js starts from (PICKA_LANG)."""
    choice = setting["choice"]
    tag = from_browser(accept_language) if choice == "auto" else choice
    return {"tag": tag, "choice": choice, "keep": setting["keep"], "languages": LANGUAGES, **catalogue(tag)}


def script(page: dict[str, Any]) -> str:
    """The same as a script for the page's head. A page that is to be translated is
    not shown before it is, so its English never flashes by."""
    words = json.dumps(page, ensure_ascii=False)
    return (f"window.PICKA_LANG = {words};\n"
            f"document.documentElement.lang = {json.dumps(page['tag'])};\n"
            + ("" if page["tag"] == "en" else 'document.documentElement.classList.add("translating");\n'))
