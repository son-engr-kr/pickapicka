"use strict";

// The interface in another language than English, which is what the page and app.js
// are written in. The English sentence is the key: with no translation of it, or in
// English, what is shown is the sentence itself. What is asked for comes from
// /lang.js (language.py) as PICKA_LANG, before this. How to add a sentence or a
// language is in docs/development.md, under "Languages".
//
//   tr("Undo")                          a sentence as it is
//   tr`Face ${n} follows All faces.`    with things filled in: "Face {0} follows All faces."
//   trs(err.detail)                     something the server said, in English
//
// A translation names other parts of the interface as [[Exposure]], which becomes
// whatever they are called on the screen: English, when its group is kept in English.

const LANG = window.PICKA_LANG;

// Terms by their English name, as they are to be shown. The app's looks are apart:
// the server names those, and one called "Clear" is not the button.
const trTerms = (groups) => new Map(groups.flatMap((group) =>
  Object.entries(LANG.terms[group] || {}).map(([en, word]) => [en, LANG.keep.includes(group) ? en : word])));
const TERMS = trTerms(Object.keys(LANG.terms).filter((g) => g !== "looks"));
const LOOKS = trTerms(["looks"]);

// What dates and numbers are written for: the browser's own way for the language,
// "en-GB" and not just "en", when it has one.
const UI_LOCALE = navigator.languages.find((l) => l.split("-")[0] === LANG.tag.split("-")[0]) || LANG.tag;

const trNames = (text) => text?.replace(/\[\[(.+?)\]\]/g, (_, name) =>
  TERMS.get(name) ?? LOOKS.get(name) ?? LANG.text[name] ?? name);

const trFill = (text, values) => text.replace(/\{(\d+)\}/g, (_, i) => values[i]);

// A sentence may start or end with the space that joins it to the next one. The
// catalogue is not bothered with it, and Chinese and Japanese are written without.
function trSpaced(source, text) {
  const [, before, after] = source.match(/^(\s*)[^]*?(\s*)$/);
  const bare = /^(ja|zh)/.test(LANG.tag);
  return (bare && before === " " ? "" : before) + text + (bare && after === " " ? "" : after);
}

// The translation of `source` ("{0} photos", say) with `values` filled in, or undefined.
function trOf(source, values = []) {
  const key = source.trim(), found = TERMS.get(key) ?? trNames(LANG.text[key]);
  return found === undefined ? undefined : trEndings(trSpaced(source, trFill(found, values)));
}

function tr(parts, ...values) {
  if (typeof parts === "string") return trOf(parts) ?? parts;
  // A line broken in the source is a space, as it is in HTML; a "\n" stays.
  const source = parts.raw.map((p) => p.replace(/\s*\n\s*/g, " ")
    .replace(/\\(?:u([0-9a-f]{4})|(.))/gi, (_, code, c) => (code ? String.fromCharCode(parseInt(code, 16)) : c === "n" ? "\n" : c)));
  const key = source.reduce((all, p, i) => `${all}{${i - 1}}${p}`);
  return trOf(key, values) ?? source.reduce((all, p, i) => all + values[i - 1] + p);
}

// ---------- what the server says ----------
// Its messages are English, for the command line and for assistants too, and come
// already filled in. They are found by their shape: "not a folder: {0}".
let trShapes = null;

function trs(text) {
  if (typeof text !== "string" || !Object.keys(LANG.server).length) return text;
  const exact = LOOKS.get(text) ?? trNames(LANG.server[text]) ?? TERMS.get(text);
  if (exact !== undefined) return exact;
  trShapes ??= Object.keys(LANG.server).filter((k) => k.includes("{0}"))
    .sort((a, b) => b.length - a.length)
    .map((k) => [k, new RegExp(`^${k.split(/\{\d+\}/).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("([^]+?)")}$`)]);
  for (const [key, shape] of trShapes) {
    const m = text.match(shape);
    if (m) return trEndings(trFill(trNames(LANG.server[key]), m.slice(1).map(trs)));
  }
  // Several things together, "an export and scoring": each of them, when all are known.
  const all = text.split(" and "), words = all.map((w) => trNames(LANG.server[w]));
  return all.length > 1 && !words.includes(undefined) ? new Intl.ListFormat(UI_LOCALE).format(words) : text;
}

// ---------- Korean endings ----------
// A particle has two forms, for a word that ends in a consonant and one that ends in
// a vowel. A translation writes both, 을(를), after a name or a number it cannot know.
const TR_PARTICLES = { "을(를)": ["을", "를"], "이(가)": ["이", "가"], "은(는)": ["은", "는"],
                       "과(와)": ["과", "와"], "(으)로": ["으로", "로"], "(이)": ["이", ""] };

// How a word ends when read aloud in Korean: "" a vowel, "l" the ㄹ that takes 로, "c" any other consonant.
function trEnding(word) {
  const c = word.slice(-1), code = c.charCodeAt(0) - 0xac00;
  if (code >= 0 && code < 11172) return code % 28 === 0 ? "" : code % 28 === 8 ? "l" : "c";
  if (/\d/.test(c)) return ["c", "l", "", "c", "", "", "c", "l", "l", ""][c];
  if (/[A-Z]$/.test(c) && !/[a-z]/.test(word)) return { L: "l", R: "l", M: "c", N: "c" }[c] ?? "";
  if (/\.\w+$/.test(word)) return "";                          // a file's name, ended by its extension's last letter
  if (/l$|le$/i.test(word)) return "l";
  return /[mn]$|ng$|[aeiou]ck$|oo[kd]$|[aeiou]p$/i.test(word) ? "c" : "";
}

function trEndings(text) {
  if (LANG.tag !== "ko") return text;
  return text.replace(/([\p{L}\p{N}.]+)((?:<[^>]*>|["'”’)\]»°%])*)(을\(를\)|이\(가\)|은\(는\)|과\(와\)|\(으\)로|\(이\))/gu,
    (_, word, between, particle) => {
      const end = trEnding(word), [consonant, vowel] = TR_PARTICLES[particle];
      return word + between + (end === "" || (end === "l" && particle === "(으)로") ? vowel : consonant);
    });
}

// ---------- the page ----------
// index.html is English too, and is put in the language once, before app.js reads it.
// An element with words of its own is one sentence, with the elements inside it
// numbered: "Press <0>?</0> any time to open this." They are the page's own
// elements, moved to where the translation has them, so their ids and icons stay.
// A word used in two senses says which with data-sense: "To [which photos]".
const trWords = (s) => /[A-Za-z]{2}/.test(s);
const TR_SKIP = "script, style, svg, code, kbd, [data-as-is]";
const TR_ATTRIBUTES = ["title", "aria-label", "placeholder", "label", "alt"];

function trPage() {
  for (const el of document.querySelectorAll(TR_ATTRIBUTES.map((a) => `[${a}]`).join())) {
    for (const a of TR_ATTRIBUTES) if (el.hasAttribute(a)) el.setAttribute(a, tr(el.getAttribute(a)));
  }
  trElement(document.body);
}

// The nodes of an element that are its sentence, from its first words to its last.
function trSentence(el) {
  const nodes = [...el.childNodes].filter((n) => n.nodeType !== Node.COMMENT_NODE);
  const said = (n) => (n.nodeType === Node.TEXT_NODE ? n.data.trim() : trWords(n.textContent) && !n.matches(TR_SKIP));
  while (nodes.length && !said(nodes[0])) nodes.shift();
  while (nodes.length && !said(nodes[nodes.length - 1])) nodes.pop();
  return nodes;
}

function trElement(el) {
  if (el.matches(TR_SKIP)) return;
  if (el.tagName === "PRE") { el.textContent = tr(el.textContent); return; }
  if (![...el.childNodes].some((n) => n.nodeType === Node.TEXT_NODE && trWords(n.data))) {
    for (const child of el.children) trElement(child);
    return;
  }
  const nodes = trSentence(el), inside = [];
  const spell = (list) => list.map((n) => {
    if (n.nodeType === Node.TEXT_NODE) return n.data.replace(/\s+/g, " ");
    const i = inside.push(n) - 1;
    const words = spell([...n.childNodes].filter((c) => c.nodeType !== Node.COMMENT_NODE)).trim();
    return words ? `<${i}>${words}</${i}>` : `<${i}/>`;
  }).join("");
  const key = el.dataset.sense ? `${spell(nodes).trim()} [${el.dataset.sense}]` : spell(nodes);
  const found = trOf(key);
  for (const child of el.children) if (!nodes.includes(child)) trElement(child);
  if (found === undefined) return;
  const after = nodes[nodes.length - 1].nextSibling;
  for (const n of nodes) n.remove();
  const put = (text) => {
    const out = document.createDocumentFragment();
    let at = 0;
    for (const m of text.matchAll(/<(\d+)\/>|<(\d+)>([^]*?)<\/\2>/g)) {
      out.append(text.slice(at, m.index));
      const node = inside[m[1] ?? m[2]];
      if (m[2] !== undefined) node.replaceChildren(put(m[3]));
      out.append(node);
      at = m.index + m[0].length;
    }
    out.append(text.slice(at));
    return out;
  };
  el.insertBefore(put(found), after);
}

if (LANG.tag !== "en") trPage();
document.documentElement.classList.remove("translating");
