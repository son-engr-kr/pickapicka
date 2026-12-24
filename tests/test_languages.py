"""The interface in other languages: which one a page gets, the setting, and whether
each language has words for everything the app says.

    uv run pytest tests/test_languages.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pickapicka import language, server, userstate

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import languages  # noqa: E402

OTHERS = [tag for tag in language.LANGUAGES if tag != "en"]


@pytest.fixture(scope="module")
def asked():
    return languages.asked_for()


# ---------- which language ----------

@pytest.mark.parametrize("header, tag", [
    ("ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7", "ko"),
    ("en-US,en;q=0.9,ko;q=0.8", "en"),
    ("ja", "ja"),
    ("zh-CN,zh;q=0.9", "zh-Hans"),
    ("zh-Hans-SG", "zh-Hans"),
    ("zh-TW,zh-Hant;q=0.9,ja;q=0.8", "ja"),     # traditional is not simplified
    ("fr-FR,de;q=0.9", "en"),
    ("fr;q=0.9,ko;q=0.4,ja;q=0.6", "ja"),        # the order is the weights', not the list's
    ("", "en"),
])
def test_a_new_install_follows_the_browser(header, tag):
    assert language.from_browser(header) == tag
    assert language.for_page({"choice": "auto", "keep": []}, header)["tag"] == tag


def test_what_was_chosen_is_not_what_the_browser_says():
    assert language.for_page({"choice": "en", "keep": []}, "ko")["tag"] == "en"
    assert language.for_page({"choice": "ko", "keep": ["adjust"]}, "en")["keep"] == ["adjust"]


def _sent(client: TestClient, **headers: str) -> dict:
    """PICKA_LANG, as the page gets it."""
    js = client.get("/lang.js", headers=headers).text
    return json.loads(js.split("\n")[0].removeprefix("window.PICKA_LANG = ").removesuffix(";"))


def test_the_setting_is_kept_and_reaches_the_page():
    client = TestClient(server.create_app())
    assert _sent(client, **{"accept-language": "en"})["tag"] == "en"
    r = client.post("/api/language", json={"choice": "ko", "keep": ["adjust", "looks"]})
    assert r.json() == {"choice": "ko", "keep": ["adjust", "looks"]} == userstate.get_language()
    page = _sent(client, **{"accept-language": "en"})
    assert (page["tag"], page["choice"], page["keep"]) == ("ko", "ko", ["adjust", "looks"])
    assert page["text"] and page["server"] and set(page["terms"]) == set(language.TERM_GROUPS)


@pytest.mark.parametrize("wrong", [{"choice": "tlh"}, {"choice": "ko", "keep": ["everything"]}])
def test_a_language_or_a_group_there_is_not_is_refused(wrong):
    client = TestClient(server.create_app())
    assert client.post("/api/language", json=wrong).status_code == 400
    assert userstate.get_language() == {"choice": "auto", "keep": []}


def test_only_a_page_to_be_translated_waits_to_be_shown():
    client = TestClient(server.create_app())
    assert "translating" not in client.get("/lang.js", headers={"accept-language": "en"}).text
    assert "translating" in client.get("/lang.js", headers={"accept-language": "ko"}).text


# ---------- the words ----------

@pytest.mark.parametrize("tag", OTHERS)
def test_everything_the_app_says_has_words(tag, asked):
    """When this fails, tools/languages.py says what is missing, and docs/development.md
    ("Languages") how to add it."""
    r = languages.report(tag, asked)
    missing = [k for part in r.missing.values() for k in part]
    assert not missing, f"{tag} has no words for {len(missing)}: {missing[:10]}"
    assert not r.unused, f"{tag} has words nothing asks for: {r.unused[:10]}"
    assert not r.wrong, "\n".join(r.wrong[:10])


def test_the_same_names_can_stay_in_english_in_every_language():
    groups = [{g: set(words) for g, words in language.catalogue(tag)["terms"].items()} for tag in OTHERS]
    assert all(g == groups[0] for g in groups)


# ---------- reading them out of the source ----------

def test_the_scripts_sentences_are_read_as_the_page_asks_for_them():
    js = r'''
      tell(tr("Not saved"), tr("One " + "and two"));
      say(tr`Move ${plural(n.length, "project")} to ${a ? tr`the ${b} one` : ""}?\nNothing
        else changes.`, pluralPhrase(k, "file is", "files are"));
    '''
    asked = languages.script_texts(js)
    assert set(asked) == {"Not saved", "One and two", "Move {0} to {1}?\nNothing else changes.",
                          "the {0} one", "{0} projects", "{0} files are"}
    assert asked["the {0} one"].holes == ["b"]


def test_the_pages_sentences_are_read_as_the_page_asks_for_them():
    html = '''<html><body>
      <button title="Close (Esc)"><svg></svg></button>
      <p><i class="icon"></i> Press <kbd>?</kbd> any
         time, or <a href="#">read <b>more</b></a>. <span class="n"></span></p>
      <label data-sense="which photos">To</label> <span data-as-is>Pickapicka</span></body></html>'''
    assert set(languages.page_texts(html)) == {
        "Close (Esc)", "Press <0>?</0> any time, or <1>read <2>more</2></1>.", "To [which photos]"}


@pytest.mark.parametrize("said, wrong", [
    ("{0} 옮김", "leaves out"),
    ("{0} {1} {2}", "which there is not"),
    ("{0}을 {1}에", "write both forms"),
    ("<b>{0}</b> {1}", "has the tags"),
    ("{0} {1} [[Nonsense]]", "nothing is called"),
    ('{0} "{1}"', "end an attribute"),
])
def test_a_translation_that_would_show_wrongly_is_found(said, wrong):
    how = languages.Asked(["n", "folder"])
    found = languages._wrong("ko", "Moved {0} to {1}", how, said, {"Exposure"})
    assert len(found) == 1 and wrong in found[0]


def test_english_grammar_is_left_out_of_a_translation():
    how = languages.Asked(["n", 'n === 1 ? "is" : "are"'])
    assert languages._wrong("ja", "{0} {1} left", how, "残り{0}", set()) == []
    assert "English grammar" in languages._wrong("ja", "{0} {1} left", how, "残り{0}{1}", set())[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
