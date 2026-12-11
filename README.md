# Space Digest

Pulls space-news RSS feeds and writes one static HN-style page (`site/index.html`):
headline -> original article, source, age, summary, and a **Trending / Newest** toggle.

    pip install feedparser
    python digest.py             # fetch, cluster, score, render
    python digest.py --no-hn     # skip the Hacker News lookup
    python -m unittest discover -s tests

## How "trending" works (no LLM, no accounts)

1. **Coverage**: articles about the same event are grouped (TF-IDF cosine similarity on
   title + summary, within a 72h window). One row per story; other outlets appear as "also: ...".
2. **Hacker News**: each article URL is looked up via the Algolia HN API; the best match's
   points/comments are shown and used. Results are cached in `data/items.json`.
3. **Score** = `(outlets - 1 + HN points / 50 + 0.25) / (age_hours + 2) ** 1.5`

All knobs are in the `WEIGHTS` dict at the top of `digest.py`.
If unrelated stories merge, raise `cluster_threshold`; if one event splits, lower it.

Refresh hourly: `0 * * * * cd /path/spacedigest && python digest.py`
Ages and ranking are computed at build time (ages are refreshed in the browser), so rebuild regularly.

## Deploying (GitHub Actions + Pages)

`.github/workflows/build.yml` tests, builds and deploys the site every hour (and on every push to
`main`, and on demand via **Actions -> Build and deploy digest -> Run workflow**).

One-time setup in the repo's **Settings**:
1. **Pages -> Build and deployment -> Source: GitHub Actions**
2. **Actions -> General -> Workflow permissions**: allow workflows to run (read/write is fine; the
   workflow also requests the permissions it needs).

The site appears at `https://<your-user>.github.io/<repo>/`. On your phone, open it in Chrome and
choose **Install app** / **Add to Home screen**.

Story history and cached Hacker News lookups are kept as a single commit on the `state` branch
(force-pushed each run). Pushing it also counts as repository activity, so GitHub does not
auto-disable the schedule after 60 idle days. Pages on a private repo requires a paid plan.
