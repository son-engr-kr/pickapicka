"""What each language still lacks, and what is wrong in it.

    uv run python tools/languages.py              every language, a count and the problems
    uv run python tools/languages.py --todo ko    what Korean has no words for, as JSON to fill in

The page (index.html, app.js) and the server are written in English, and the
English is the key a translation is found by: see "Languages" in
docs/development.md. This reads the keys out of the source the way i18n.js will
ask for them, so a sentence that was changed shows up here as one that is
missing and one that nothing asks for any more. tests/test_languages.py runs the
same checks.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from pickapicka import film, language, looks, modelstore
from pickapicka.scoring import objects

SRC = Path(language.__file__).parent
WEB = SRC / "web"

# The modules whose errors and progress reach the page. The command line's own
# (commands, link, skill, launch) are for a terminal, and stay in English.
SERVER_MODULES = ("server", "aifill", "cluster", "exporting", "fsutil", "genfill", "guides", "hdr", "imfile", "lut",
                  "modelstore", "openeyes", "projects", "scorer", "segment", "updater")

HOLE = re.compile(r"\{(\d+)\}")
TAG = re.compile(r"</?(?:\d+|[bip]|br|h3|ul|li|kbd|code)\b[^>]*>")
REF = re.compile(r"\[\[(.+?)\]\]")
WORDS = re.compile(r"[A-Za-z]{2}")


@dataclass
class Asked:
    """A sentence the app asks for: what goes in its holes, and where it is an
    attribute's text, which cannot have a quote or a tag in it."""
    holes: list[str] = field(default_factory=list)
    where: str = ""


# ---------- app.js ----------

def _closing(js: str, i: int, close: str) -> int:
    """Where the bracket opened just before `i` is closed, past strings and templates."""
    depth = 0
    while True:
        c = js[i]
        if c == close and depth == 0:
            return i
        if c in "\"'":
            i = _string(js, i)[1]
            continue
        if c == "`":
            i = _template(js, i)[2]
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        i += 1


def _string(js: str, i: int) -> tuple[str, int]:
    end = i + 1
    while js[end] != js[i]:
        assert js[end] != "\n", js[i:i + 80]
        end += 2 if js[end] == "\\" else 1
    return js[i + 1:end], end + 1


def _template(js: str, i: int) -> tuple[list[str], list[str], int]:
    """The parts and the holes of the template literal at `i`, and where it ends."""
    parts, holes, at = [""], [], i + 1
    while js[at] != "`":
        if js.startswith("${", at):
            end = _closing(js, at + 2, "}")
            holes.append(re.sub(r"\s+", " ", js[at + 2:end]))
            parts.append("")
            at = end + 1
        else:
            step = 2 if js[at] == "\\" else 1
            parts[-1] += js[at:at + step]
            at += step
    return parts, holes, at + 1


def _unescaped(text: str) -> str:
    return re.sub(r"\\(?:u([0-9a-f]{4})|(.))", lambda m: chr(int(m[1], 16)) if m[1] else
                  "\n" if m[2] == "n" else m[2], text, flags=re.I)


def _literals(js: str, i: int) -> tuple[str, int]:
    """A string literal at `i`, or several added together."""
    text = ""
    while True:
        said, i = _string(js, i)
        text += _unescaped(said)
        more = re.compile(r"\s*\+\s*(?=\")").match(js, i)
        if not more:
            return text, i
        i = more.end()


def script_texts(js: str) -> dict[str, Asked]:
    asked: dict[str, Asked] = {}
    for m in re.finditer(r"\btr(?=\(\"|`)|\bplural(?:Phrase)?\((?!n, )", js):
        if js[m.start():m.end()] != "tr":
            # The words of a count, the last arguments of plural and pluralPhrase.
            words = re.findall(r"\"([^\"]+)\"(?=\s*[,)])", js[m.end():_closing(js, m.end(), ")") + 1])
            many = words[-1] if m[0].startswith("pluralPhrase") else f"{words[-1]}s"
            asked.setdefault("{0} " + many, Asked(["a number"]))
        elif js[m.end()] == "(":
            asked.setdefault(_literals(js, m.end() + 1)[0].strip(), Asked())
        else:
            parts, holes, _ = _template(js, m.end())
            text = ""
            for n, part in enumerate(parts):
                text += (f"{{{n - 1}}}" if n else "") + _unescaped(re.sub(r"\s*\n\s*", " ", part))
            asked.setdefault(text.strip(), Asked(holes))
    # plural(n, "x") where the count is called n, which the pattern leaves out for the definitions' sake.
    for m in re.finditer(r"(?<!function )\bplural(Phrase)?\(n, (\"[^)]*\")\)", js):
        many = m[2].split('"')[-2]
        asked.setdefault("{0} " + (many if m[1] else f"{many}s"), Asked(["a number"]))
    return asked


# ---------- index.html ----------

ATTRIBUTES = ("title", "aria-label", "placeholder", "label", "alt")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Element:
    def __init__(self, tag: str, attrs: dict[str, str | None]):
        self.tag, self.attrs, self.children = tag, attrs, []

    def text(self) -> str:
        return "".join(c if isinstance(c, str) else c.text() for c in self.children)

    @property
    def skipped(self) -> bool:
        return self.tag in ("script", "style", "svg", "code", "kbd") or "data-as-is" in self.attrs


class _Page(HTMLParser):
    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.root = _Element("", {})
        self._open = [self.root]
        self.asked: dict[str, Asked] = {}
        self.feed(html)
        self.close()
        assert self._open == [self.root], [e.tag for e in self._open]

    def handle_starttag(self, tag, attrs):
        el = _Element(tag, dict(attrs))
        self._open[-1].children.append(el)
        for name in ATTRIBUTES:
            if WORDS.search(el.attrs.get(name) or ""):
                self.asked[el.attrs[name].strip()] = Asked(where="attribute")
        if tag not in VOID and not self.get_starttag_text().endswith("/>"):
            self._open.append(el)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        # Browsers close a <p>, <li>, <option> left open; this page closes everything.
        assert self._open[-1].tag == tag, (tag, self._open[-1].tag, self.getpos())
        self._open.pop()

    def handle_data(self, data):
        self._open[-1].children.append(data)


def _sentence(el: _Element) -> list:
    """trSentence of i18n.js."""
    def said(n) -> bool:
        return bool(n.strip()) if isinstance(n, str) else bool(WORDS.search(n.text())) and not n.skipped
    nodes = list(el.children)
    while nodes and not said(nodes[0]):
        nodes.pop(0)
    while nodes and not said(nodes[-1]):
        nodes.pop()
    return nodes


def _elements(el: _Element, asked: dict[str, Asked]) -> None:
    """trElement of i18n.js."""
    if el.skipped:
        return
    if el.tag == "pre":
        if WORDS.search(el.text()):
            asked[el.text().strip()] = Asked()
        return
    if not any(isinstance(c, str) and WORDS.search(c) for c in el.children):
        for c in el.children:
            if not isinstance(c, str):
                _elements(c, asked)
        return
    nodes, inside = _sentence(el), []

    def spell(children: list) -> str:
        out = ""
        for c in children:
            if isinstance(c, str):
                out += re.sub(r"\s+", " ", c)
                continue
            i = len(inside)
            inside.append(c)
            words = spell(c.children).strip()
            out += f"<{i}>{words}</{i}>" if words else f"<{i}/>"
        return out

    key = spell(nodes).strip() + (f" [{el.attrs['data-sense']}]" if "data-sense" in el.attrs else "")
    asked[key] = Asked([f"<{i}> is a {c.tag}: {c.text().strip()[:60]}" for i, c in enumerate(inside)])
    for c in el.children:
        if not isinstance(c, str) and c not in nodes:
            _elements(c, asked)


def page_texts(html: str) -> dict[str, Asked]:
    page = _Page(html)
    body = next(c for c in _every(page.root) if c.tag == "body")
    _elements(body, page.asked)
    return page.asked


def _every(el: _Element):
    yield el
    for c in el.children:
        if not isinstance(c, str):
            yield from _every(c)


# ---------- the server ----------

# What a message is stored under on its way to the page, and the calls that take one.
MESSAGE_KEYS = {"error", "message", "note", "stage", "current", "detail"}
MESSAGE_CALLS = {"HTTPException", "NotHere", "progress", "progress_cb", "_fail", "notes.append"}
# Raised for the code that catches them, with a name or a path and no sentence.
NOT_SAID = {"AssertionError", "ModelMissing", "OriginalMissing", "Stopped"}
# Functions that return a message for another to send.
SAYING = {"why_not", "_describe", "_summarize_other_files"}


def _said(node: ast.AST) -> list[tuple[str, list[str]]]:
    """The sentences an expression can be, each with what goes in its holes. A name
    or a call by itself is somebody else's sentence, and is a hole."""
    if isinstance(node, ast.Constant):
        return [(node.value, [])] if isinstance(node.value, str) else []
    if isinstance(node, ast.IfExp):
        return _said(node.body) + _said(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [s for v in node.values for s in _said(v)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [_joined([a, b]) for a in _said(node.left) for b in _said(node.right)]
    if isinstance(node, ast.JoinedStr):
        return [_joined([_said(v)[0] for v in node.values])]
    return [("{0}", [ast.unparse(node.value if isinstance(node, ast.FormattedValue) else node)])]


def _joined(pieces: list[tuple[str, list[str]]]) -> tuple[str, list[str]]:
    text, holes = "", []
    for piece, inside in pieces:
        text += HOLE.sub(lambda m: f"{{{int(m[1]) + len(holes)}}}", piece)
        holes += inside
    return text, holes


def _module_texts(tree: ast.AST) -> dict[str, Asked]:
    asked: dict[str, Asked] = {}

    def take(node: ast.AST) -> None:
        for text, holes in _said(node):
            if WORDS.search(HOLE.sub("", text)):
                asked.setdefault(text, Asked(holes))

    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if ast.unparse(node.exc.func) not in NOT_SAID:
                for a in [*node.exc.args, *(k.value for k in node.exc.keywords)]:
                    take(a)
        elif isinstance(node, ast.Call):
            if ast.unparse(node.func).removeprefix("self.") in MESSAGE_CALLS:
                for a in node.args:
                    take(a)
            for k in node.keywords:
                if k.arg in MESSAGE_KEYS:
                    take(k.value)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                key = getattr(t.slice, "value", None) if isinstance(t, ast.Subscript) else getattr(t, "attr", None)
                if key in MESSAGE_KEYS:
                    take(node.value)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if getattr(k, "value", None) in MESSAGE_KEYS:
                    take(v)
        elif isinstance(node, ast.FunctionDef) and node.name in SAYING:
            for r in ast.walk(node):
                if isinstance(r, ast.Return) and r.value is not None:
                    take(r.value)
    return asked


def server_texts() -> dict[str, Asked]:
    asked: dict[str, Asked] = {}
    for name in SERVER_MODULES:
        for text, how in _module_texts(ast.parse((SRC / f"{name}.py").read_text(encoding="utf-8"))).items():
            asked.setdefault(text, how)
    for pack in modelstore.PACKS.values():
        asked[pack.title] = asked[pack.detail] = Asked()
        if re.search(r"[(:]", pack.licence):      # more than a licence's name
            asked[pack.licence] = Asked()
    asked.update({c: Asked() for c in [*objects.CLASS_PRESETS, *objects.COCO_CLASSES]})
    asked.update({"Person {0}": Asked(["a number"]), "Subject {0}": Asked(["a number"])})
    # The rest is put together in ways the above does not read: a name left empty, what can
    # be running when the app is quit, how a grouping starts, a wait inside scoring.
    for text in ("(unnamed)", "an export", "scoring", "grouping", "opening a project", "deleting originals", "starting",
                 "Downloading the detection model (~20 MB, once)…"):
        asked[text] = Asked()
    asked.update({look["hint"]: Asked() for look in looks.LOOKS})
    for e in film.emulsions().values():
        shape = next(s for s in EMULSION_SOURCES if re.fullmatch(HOLE.sub(".+", re.sub(r"([().])", r"\\\1", s)), e["source"]))
        asked[shape] = Asked(["the film", "another film", "a number"])
    return asked


# How a film stock says where it comes from.
_GRAIN_FROM = (" Grain: the per-layer curve of {1} as a stand-in, scaled by the Print Grain Index ({2} at 8.8X).")
EMULSION_SOURCES = (
    "From the published curves of {0}, inverted as a scan." + _GRAIN_FROM,
    "From the published curves of {0}, printed on Kodak Professional Endura Premier paper (E-4070)." + _GRAIN_FROM)


def look_texts() -> dict[str, Asked]:
    """What the app's looks and film stocks are called: the "looks" group of terms."""
    names = [look[key] for look in looks.LOOKS for key in ("name", "group")]
    return {name: Asked() for name in [*names, *film.STOCKS, *(e["name"] for e in film.emulsions().values())]}


# ---------- a language ----------

def asked_for() -> dict[str, dict[str, Asked]]:
    """Everything the app asks for in another language, by the part of a catalogue it is in."""
    page = page_texts((WEB / "index.html").read_text(encoding="utf-8"))
    script = script_texts((WEB / "app.js").read_text(encoding="utf-8"))
    return {"text": {**script, **page}, "server": server_texts(), "looks": look_texts()}


# A word that only agrees with a number in English: "is", "are". A translation leaves it out.
AGREES = re.compile(r"[\w.]+ === 1 \? \"\w+\" : \"\w+\"")
# A Korean particle in one form after a word that is not known here, which may need the other.
ONE_FORM = re.compile(r"(?:\}|\]\])(?:</\w+>)*(?:을|를|은|는|이|가|과|와|으로|로)(?![가-힣(])")


def _wrong(tag: str, source: str, how: Asked, said: str, names: set[str]) -> list[str]:
    """What is wrong with one translation."""
    wrong = []
    if not said.strip():
        wrong.append("empty")
    grammar = {i for i, h in enumerate(how.holes) if AGREES.fullmatch(h)}
    has, wants = {int(i) for i in HOLE.findall(said)}, {int(i) for i in HOLE.findall(source)}
    if has - wants:
        wrong.append(f"fills in {sorted(has - wants)}, which there is not")
    if wants - has - grammar:
        wrong.append(f"leaves out {sorted(wants - has - grammar)}")
    if has & grammar:
        wrong.append(f"shows {sorted(has & grammar)}, which is English grammar")
    if sorted(TAG.findall(source)) != sorted(TAG.findall(said)):
        wrong.append(f"has the tags {sorted(TAG.findall(said))} for {sorted(TAG.findall(source))}")
    if '"' in said and '"' not in source:
        wrong.append('has a ", which would end an attribute')
    if "\u2014" in said:
        wrong.append("has an em dash")
    if missing := [n for n in REF.findall(said) if n not in names]:
        wrong.append(f"names {missing}, which nothing is called")
    if tag == "ko" and (found := ONE_FORM.search(said)):
        wrong.append(f"has {found[0]!r}: write both forms, as in 을(를)")
    return wrong


@dataclass
class Report:
    missing: dict[str, dict[str, Asked]]     # by part: "text", "server", "looks"
    unused: list[str]
    wrong: list[str]


def report(tag: str, asked: dict[str, dict[str, Asked]]) -> Report:
    words = language.catalogue(tag)
    groups = words["terms"]
    assert set(groups) == set(language.TERM_GROUPS), (tag, sorted(groups))
    terms = {k: v for g, group in groups.items() if g != "looks" for k, v in group.items()}
    text, server, look = words["text"], words["server"], groups["looks"]
    missing = {"text": {k: a for k, a in asked["text"].items() if k not in terms and k not in text},
               "server": {k: a for k, a in asked["server"].items() if k not in server and k not in terms},
               "looks": {k: a for k, a in asked["looks"].items() if k not in look}}
    everything = {**asked["text"], **asked["server"]}
    unused = [k for k in {**terms, **text} if k not in asked["text"]]
    unused += [k for k in server if k not in asked["server"]] + [k for k in look if k not in asked["looks"]]
    both = sorted((terms.keys() & text.keys()) | (terms.keys() & server.keys()))
    wrong = [f"{k!r} is both a term and a sentence" for k in both]
    names = {*terms, *text, *look}
    for part in (terms, text, server, look):
        for k, said in part.items():
            how = everything.get(k) or asked["looks"].get(k)
            wrong += [f"{k!r} {w}" for w in (_wrong(tag, k, how, said, names) if how else [])]
    return Report(missing, unused, wrong)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--todo", metavar="TAG", help="print what this language has no words for, as JSON")
    args = parser.parse_args()
    asked = asked_for()
    if args.todo:
        missing = report(args.todo, asked).missing
        print(json.dumps({part: {k: a.holes for k, a in found.items()} for part, found in missing.items()},
                         ensure_ascii=False, indent=1))
        return
    for tag, name in language.LANGUAGES.items():
        if tag == "en":
            continue
        r = report(tag, asked)
        print(f"{tag} ({name}): {sum(map(len, r.missing.values()))} missing, {len(r.unused)} not used, "
              f"{len(r.wrong)} wrong")
        for line in [*(f"  missing  {k!r}" for found in r.missing.values() for k in found),
                     *(f"  not used {k!r}" for k in r.unused), *(f"  wrong    {w}" for w in r.wrong)]:
            print(line)


if __name__ == "__main__":
    main()
