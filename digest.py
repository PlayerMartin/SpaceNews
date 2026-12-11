#!/usr/bin/env python3
"""Fetch space-news RSS/Atom feeds and build a static, HN-style digest page.

    pip install feedparser            # (+ anthropic, only for --llm summaries)
    python digest.py                  # writes site/index.html
    python digest.py --no-hn          # skip the Hacker News lookup (offline)

Trending score (no LLM, no accounts):
    buzz  = (outlets covering the story - 1) + HN points / hn_divisor
    score = (buzz + base) / (age_hours + age_offset) ** gravity
Tune the numbers in WEIGHTS below.

State lives in data/items.json (items are kept for --keep-days, so the page
has history even though feeds only expose their latest entries).
"""
import argparse
import concurrent.futures as cf
import hashlib
import html
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import feedparser

ROOT = Path(__file__).parent
UA = "spacedigest/0.2 (personal news reader)"
LLM_MODEL = "claude-haiku-5-5"

WEIGHTS = {
    "cluster_threshold": 0.35,  # cosine similarity needed to call two stories "the same event"
    "cluster_window_h": 72,     # ...and they must be published within this many hours
    "hn_divisor": 50,           # 50 HN points count as much as one extra outlet
    "base": 0.25,               # tiny prior so zero-buzz stories still sort by recency
    "age_offset_h": 2,          # HN-style: (age + 2) ** gravity
    "gravity": 1.5,             # higher = older stories sink faster
    "hn_recheck_h": 3,          # re-query HN for a story at most this often
    "hn_stop_after_h": 48,      # stop re-querying HN once a story is this old
}


# ---------------------------------------------------------------- fetching --

def fetch_feed(feed, timeout=20):
    """Return (feed, parsed_entries | Exception). Local paths are allowed (for tests)."""
    url = feed["url"]
    try:
        if url.startswith(("http://", "https://")):
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
        else:
            data = Path(url).read_bytes()
        parsed = feedparser.parse(data)
        if parsed.bozo and not parsed.entries:
            raise ValueError(f"unparseable feed: {parsed.bozo_exception}")
        return feed, parsed.entries
    except Exception as e:  # one bad feed must not kill the run
        return feed, e


# ---------------------------------------------------------------- cleaning --

_TAGS = re.compile(r"<[^>]+>")
_SCRIPTS = re.compile(r"(?is)<(script|style).*?</\1>")
_WP_BOILER = re.compile(r"\s*The post .{0,300}? appeared first on .{0,120}$", re.S)
_ELLIPSIS = re.compile(r"\s*(\[\s*(…|\.\.\.)\s*\]|…|\.\.\.)\s*$")


def clean_text(raw):
    text = _SCRIPTS.sub(" ", raw or "")
    text = _TAGS.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _WP_BOILER.sub("", text)
    return _ELLIPSIS.sub("", text).strip()


def trim(text, limit=280):
    if len(text) <= limit:
        return text
    cut = text[:limit]
    m = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if m > limit * 0.5:
        return cut[: m + 1]
    return cut[: cut.rfind(" ")].rstrip(",;:") + "…"


def canonical(url):
    p = urlparse(url.strip())
    q = [(k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith(("utm_", "fbclid", "ref"))]
    return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/"), "", urlencode(q), ""))


def strip_tracking(url):
    """For links we show: drop utm_/fbclid/ref params, keep everything else intact."""
    p = urlparse(url.strip())
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
         if not k.lower().startswith(("utm_", "fbclid", "ref"))]
    return urlunparse(p._replace(query=urlencode(q)))


def url_key(url):
    """Scheme-less canonical form, so http/https variants compare equal."""
    return canonical(url).split("://", 1)[-1].removeprefix("www.")


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def to_item(feed, e):
    link = e.get("link")
    title = clean_text(e.get("title", ""))
    if not link or not title:
        return None
    ts = e.get("published_parsed") or e.get("updated_parsed")
    published = (
        datetime(*ts[:6], tzinfo=timezone.utc) if ts else datetime.now(timezone.utc)
    )
    body = e.get("summary") or ""
    if not body and e.get("content"):
        body = e["content"][0].get("value", "")
    summary = trim(clean_text(body))
    if len(summary) < 40 or norm_title(summary).startswith(norm_title(title)) and len(summary) < len(title) + 20:
        summary = ""  # feed gave us nothing beyond the headline
    return {
        "id": hashlib.sha1(canonical(link).encode()).hexdigest()[:16],
        "title": title,
        "url": strip_tracking(link),
        "source": feed["name"],
        "published": published.isoformat(),
        "summary": summary,
        "_body": clean_text(body)[:2500],  # kept only as LLM input
    }


# ------------------------------------------------------------------- state --

def load_state(path):
    try:
        return {i["id"]: i for i in json.loads(path.read_text())}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=1, ensure_ascii=False))


def merge(state, new_items):
    for it in new_items:
        old = state.get(it["id"])
        state[it["id"]] = {**old, **it} if old else it  # keeps cached ai_summary / hn
    return state


# -------------------------------------------------------------- hacker news --

def hn_lookup(item, timeout=10):
    """Find this URL on Hacker News via the Algolia API. Returns (id, dict | None)."""
    q = urlencode({
        "query": canonical(item["url"]),
        "restrictSearchableAttributes": "url",
        "tags": "story",
        "hitsPerPage": 5,
    })
    try:
        req = urllib.request.Request(f"https://hn.algolia.com/api/v1/search?{q}", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            hits = json.load(r)["hits"]
    except Exception as e:
        print(f"  hn lookup failed ({type(e).__name__}) for {item['url']}", file=sys.stderr)
        return item["id"], None
    best = {"points": 0, "comments": 0, "hn_id": None}
    want = url_key(item["url"])
    for h in hits:
        if h.get("url") and url_key(h["url"]) == want and (h.get("points") or 0) >= best["points"]:
            best = {"points": h.get("points") or 0, "comments": h.get("num_comments") or 0, "hn_id": h["objectID"]}
    return item["id"], best


def needs_hn(item, now, W):
    age_h = (now - datetime.fromisoformat(item["published"])).total_seconds() / 3600
    hn = item.get("hn")
    if not hn:
        return True
    if age_h > W["hn_stop_after_h"]:
        return False
    return (now - datetime.fromisoformat(hn["checked"])) > timedelta(hours=W["hn_recheck_h"])


def add_hn(items, now, W):
    todo = [i for i in items if needs_hn(i, now, W)]
    by_id = {i["id"]: i for i in items}
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for iid, hn in pool.map(hn_lookup, todo):
            if hn is not None:
                by_id[iid]["hn"] = {**hn, "checked": now.isoformat()}
    print(f"  hacker news: checked {len(todo)} stories, "
          f"{sum(1 for i in items if (i.get('hn') or {}).get('points'))} found on HN")


# --------------------------------------------------- cross-outlet clustering --

_STOP = set(
    "the and for with from that this these those after before over into new says say said could will may amid than "
    "about how why what who its their there here also more most only just out not but are was were has have had "
    "can one two get gets got via per".split()
)


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in _STOP]


def vectorize(items):
    """TF-IDF vectors (title counts double). Stdlib only."""
    docs = []
    for it in items:
        c = Counter(tokens(it["title"]))
        for t in list(c):
            c[t] *= 2
        c.update(tokens(it["summary"][:240]))
        docs.append(c)
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    vecs = []
    for d in docs:
        v = {t: (1 + math.log(cnt)) * (math.log((n + 1) / (df[t] + 1)) + 1) for t, cnt in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return vecs


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def cluster(items, W):
    """Group items about the same event. Returns a list of lists of items."""
    vecs = vectorize(items)
    ts = [datetime.fromisoformat(i["published"]).timestamp() for i in items]
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if abs(ts[i] - ts[j]) <= W["cluster_window_h"] * 3600 and cosine(vecs[i], vecs[j]) >= W["cluster_threshold"]:
                parent[find(i)] = find(j)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(find(i), []).append(it)
    return list(groups.values())


def build_rows(items, now, W):
    """One row per story: representative article + evidence + trending score."""
    rows = []
    for g in cluster(items, W):
        g.sort(key=lambda i: i["published"])
        rep = max(g, key=lambda i: len(i.get("ai_summary") or i["summary"]))  # richest summary; ties -> earliest
        sources = {i["source"] for i in g}
        hn = max((i.get("hn") or {} for i in g), key=lambda h: h.get("points", 0), default={})
        first = datetime.fromisoformat(g[0]["published"])
        age_h = max(0.0, (now - first).total_seconds() / 3600)
        buzz = (len(sources) - 1) + hn.get("points", 0) / W["hn_divisor"]
        score = (buzz + W["base"]) / (age_h + W["age_offset_h"]) ** W["gravity"]
        also, seen = [], {rep["source"]}
        for i in g:
            if i["source"] not in seen:
                seen.add(i["source"])
                also.append({"source": i["source"], "url": i["url"], "title": i["title"]})
        rows.append({
            **rep, "first": first.isoformat(), "coverage": len(sources), "also": also,
            "hn": hn, "score": score, "n_articles": len(g),
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


# --------------------------------------------------------------------- LLM --

def add_llm_summaries(items, limit):
    try:
        import anthropic
    except ImportError:
        sys.exit("--llm needs: pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("--llm needs ANTHROPIC_API_KEY set")
    client = anthropic.Anthropic()
    todo = [i for i in items if not i.get("ai_summary") and (i.get("_body") or i["summary"])][:limit]
    for it in todo:
        try:
            msg = client.messages.create(
                model=LLM_MODEL,
                max_tokens=150,
                messages=[{
                    "role": "user",
                    "content": (
                        "Summarize this space-news item in 1-2 plain sentences (under 45 words). "
                        "State what happened and why it matters. No hype. Use only the text given.\n\n"
                        f"Title: {it['title']}\nText: {it.get('_body') or it['summary']}"
                    ),
                }],
            )
            it["ai_summary"] = msg.content[0].text.strip()
        except Exception as e:
            print(f"  llm failed for {it['url']}: {e}", file=sys.stderr)
    print(f"  summarized {len(todo)} items with {LLM_MODEL}")


# ------------------------------------------------------------------ render --

CSS = """
:root{--bg:#f6f6ef;--fg:#222;--mut:#828282;--acc:#1a4fa0;--hot:#c4501a;--bar:#0b1d3a}
@media(prefers-color-scheme:dark){:root{--bg:#10131a;--fg:#e4e6eb;--mut:#8b93a1;--acc:#7fb0ff;--hot:#ff9a62;--bar:#050b18}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,Segoe UI,Roboto,sans-serif}
header{background:var(--bar);color:#fff;padding:.6rem 1rem;display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
header b{letter-spacing:.02em}header input{flex:1;min-width:10rem;max-width:22rem;padding:.3rem .6rem;border-radius:4px;border:0}
#sort button{background:none;border:0;color:#9fb0cc;cursor:pointer;font-size:.9rem;padding:.1rem .4rem}
#sort button.on{color:#fff;border-bottom:2px solid var(--hot)}
#count{color:#9fb0cc;font-size:.85rem}
main{max-width:56rem;margin:0 auto;padding:.5rem 1rem 3rem}
#chips{display:flex;flex-wrap:wrap;gap:.4rem;margin:.8rem 0}
#chips button{border:1px solid var(--mut);background:none;color:var(--fg);border-radius:999px;padding:.15rem .7rem;cursor:pointer;font-size:.8rem}
#chips button.on{background:var(--acc);border-color:var(--acc);color:var(--bg)}
ol{list-style:none;margin:0;padding:0}
li{display:flex;gap:.7rem;padding:.65rem 0;border-bottom:1px solid color-mix(in srgb,var(--mut) 25%,transparent)}
li[hidden]{display:none}
.n{color:var(--mut);min-width:1.8rem;text-align:right;font-variant-numeric:tabular-nums}
.t{color:var(--fg);font-size:1.02rem;text-decoration:none;font-weight:500}.t:visited{color:var(--mut)}.t:hover{color:var(--acc)}
.d,.m,.a{color:var(--mut);font-size:.8rem}.m a,.a a{color:inherit}.hot{color:var(--hot);font-weight:600}
.s{margin:.25rem 0 0;color:color-mix(in srgb,var(--fg) 80%,var(--bg))}
footer{color:var(--mut);font-size:.8rem;text-align:center;padding:1rem}
"""

JS = """
const ol=document.querySelector('ol'),lis=[...ol.children],q=document.getElementById('q'),cnt=document.getElementById('count');
const tabs=document.querySelectorAll('#sort button'),chips=document.querySelectorAll('#chips button');
let src='',mode='trending';
function ago(ts){const s=(Date.now()-ts)/1e3;if(s<3600)return Math.max(1,Math.round(s/60))+'m ago';
 if(s<86400)return Math.round(s/3600)+'h ago';return Math.round(s/86400)+'d ago'}
lis.forEach(li=>li.querySelector('time').textContent=ago(+li.dataset.ts));
function apply(){
 lis.sort((a,b)=>mode==='trending'?b.dataset.score-a.dataset.score:b.dataset.ts-a.dataset.ts).forEach(l=>ol.appendChild(l));
 const t=q.value.toLowerCase().trim();let n=0;
 lis.forEach(li=>{const ok=(!src||li.dataset.src.split('|').includes(src))&&(!t||li.dataset.text.includes(t));li.hidden=!ok;
  if(ok)li.querySelector('.n').textContent=(++n)+'.'});cnt.textContent=n+' stories'}
tabs.forEach(b=>b.onclick=()=>{mode=b.dataset.m;tabs.forEach(x=>x.classList.toggle('on',x===b));apply()});
chips.forEach(b=>b.onclick=()=>{src=b.dataset.src===src?'':b.dataset.src;
 chips.forEach(x=>x.classList.toggle('on',x.dataset.src===src&&src!==''));apply()});
q.oninput=apply;apply();
"""


def render(rows, generated):
    esc = html.escape
    sources = sorted({r["source"] for r in rows} | {a["source"] for r in rows for a in r["also"]})
    chips = "".join(f'<button data-src="{esc(s)}">{esc(s)}</button>' for s in sources)
    out = []
    for r in rows:
        ts = int(datetime.fromisoformat(r["first"]).timestamp() * 1000)
        summ = r.get("ai_summary") or r["summary"]
        domain = urlparse(r["url"]).netloc.removeprefix("www.")
        all_src = [r["source"]] + [a["source"] for a in r["also"]]
        text = esc(f"{r['title']} {summ} {' '.join(all_src)}".lower())
        badges = ""
        if r["coverage"] > 1:
            badges += f' · <span class="hot">{r["coverage"]} outlets</span>'
        hn = r["hn"]
        if hn.get("hn_id"):
            badges += (f' · <a class="hot" href="https://news.ycombinator.com/item?id={esc(str(hn["hn_id"]))}" rel="noopener">'
                       f'HN {hn["points"]} pts, {hn["comments"]} comments</a>')
        also = ""
        if r["also"]:
            links = ", ".join(f'<a href="{esc(a["url"])}" rel="noopener" title="{esc(a["title"])}">{esc(a["source"])}</a>'
                              for a in r["also"])
            also = f'<div class="a">also: {links}</div>'
        out.append(
            f'<li data-src="{esc("|".join(all_src))}" data-ts="{ts}" data-score="{r["score"]:.6f}" data-text="{text}">'
            f'<span class="n"></span><div>'
            f'<a class="t" href="{esc(r["url"])}" rel="noopener">{esc(r["title"])}</a> '
            f'<span class="d">({esc(domain)})</span>'
            f'<div class="m">{esc(r["source"])} · <time></time>{badges}</div>'
            + (f'<p class="s">{esc(summ)}</p>' if summ else "")
            + also + "</div></li>"
        )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Space Digest</title><link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" content="#0b1d3a"><link rel="icon" href="icon-192.png"><style>{CSS}</style>
<header><b>Space Digest</b>
<span id="sort"><button data-m="trending" class="on">Trending</button><button data-m="new">Newest</button></span>
<input id="q" type="search" placeholder="filter…"><span id="count"></span></header>
<main><div id="chips">{chips}</div><ol>{"".join(out)}</ol></main>
<footer>Generated {generated:%Y-%m-%d %H:%M} UTC · {len(rows)} stories from {len(sources)} sources ·
trending = outlets covering it + Hacker News points, decayed by age</footer>
<script>{JS}</script></html>
"""


# -------------------------------------------------------------------- main --

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feeds", default=ROOT / "feeds.json", type=Path)
    ap.add_argument("--state", default=ROOT / "data" / "items.json", type=Path)
    ap.add_argument("--out", default=ROOT / "site" / "index.html", type=Path)
    ap.add_argument("--keep-days", type=int, default=7, help="drop stories older than this")
    ap.add_argument("--per-feed", type=int, default=25, help="max new entries read per feed")
    ap.add_argument("--max-items", type=int, default=150)
    ap.add_argument("--no-hn", action="store_true", help="skip the Hacker News lookup")
    ap.add_argument("--llm", action="store_true", help="write AI summaries (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--llm-limit", type=int, default=40, help="max items summarized per run")
    args = ap.parse_args(argv)

    feeds = json.loads(args.feeds.read_text())
    fresh, failures = [], []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for feed, result in pool.map(fetch_feed, feeds):
            if isinstance(result, Exception):
                failures.append(feed["name"])
                print(f"  FAILED {feed['name']}: {result}", file=sys.stderr)
                continue
            got = [i for e in result[: args.per_feed] if (i := to_item(feed, e))]
            print(f"  {feed['name']}: {len(got)} entries")
            fresh += got

    state = merge(load_state(args.state), fresh)
    now = datetime.now(timezone.utc)
    items = [
        i for i in state.values()
        if (now - datetime.fromisoformat(i["published"])).days < args.keep_days
    ]
    items.sort(key=lambda i: i["published"], reverse=True)
    items = items[: args.max_items]

    if not args.no_hn:
        add_hn(items, now, WEIGHTS)
    if args.llm:
        add_llm_summaries(items, args.llm_limit)

    save_state(args.state, items)
    rows = build_rows(items, now, WEIGHTS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(rows, now))
    static = ROOT / "static"  # manifest + icons so the page installs like an app
    if static.is_dir():
        for f in static.iterdir():
            (args.out.parent / f.name).write_bytes(f.read_bytes())
    print(f"wrote {args.out} ({len(rows)} stories from {len(items)} articles; {len(failures)} feed(s) failed)")


if __name__ == "__main__":
    main()
