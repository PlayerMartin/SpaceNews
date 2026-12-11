"""Run: python -m unittest discover -s tests  (from the project root)"""
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import digest  # noqa: E402

NOW = datetime.now(timezone.utc)
W = digest.WEIGHTS

WEBB_NASA = ("Webb telescope spots earliest known galaxy, 250 million years after the Big Bang",
             "Astronomers using the James Webb Space Telescope report a galaxy whose spectrum shows unexpectedly heavy elements.")
WEBB_SPACE = ("James Webb Space Telescope finds record-breaking early galaxy with odd chemistry",
              "A galaxy seen 250 million years after the Big Bang shows heavy elements, challenging models of early star formation.")
STARSHIP = ("Starship flight 14 launch window opens",
            "SpaceX has opened the launch window for the fourteenth Starship test flight from Starbase in Texas.")
ROCKETLAB = ("Rocket Lab launches commercial radar satellite from New Zealand",
             "An Electron rocket lifted off carrying a synthetic aperture radar satellite for a commercial customer.")


def item(source, pair, hours_ago, hn_points=0):
    title, summary = pair
    it = {
        "id": f"{source}-{title[:8]}", "title": title, "summary": summary, "source": source,
        "url": f"https://{source.lower()}.example/{abs(hash(title)) % 9999}",
        "published": (NOW - timedelta(hours=hours_ago)).isoformat(),
    }
    if hn_points:
        it["hn"] = {"points": hn_points, "comments": 10, "hn_id": "1", "checked": NOW.isoformat()}
    return it


class ClusterTests(unittest.TestCase):
    def test_same_event_merges_and_different_events_do_not(self):
        items = [item("NASA", WEBB_NASA, 5), item("SpaceCom", WEBB_SPACE, 4),
                 item("SpaceNews", STARSHIP, 3), item("RocketLab", ROCKETLAB, 2)]
        sizes = sorted(len(g) for g in digest.cluster(items, W))
        self.assertEqual(sizes, [1, 1, 2])

    def test_window_blocks_old_lookalikes(self):
        items = [item("NASA", WEBB_NASA, 5), item("SpaceCom", WEBB_SPACE, 5 + 24 * 10)]
        self.assertEqual(len(digest.cluster(items, W)), 2)


class ScoreTests(unittest.TestCase):
    def rows(self, items):
        return digest.build_rows(items, NOW, W)

    def test_coverage_beats_single_source_of_same_age(self):
        r = self.rows([item("NASA", WEBB_NASA, 6), item("SpaceCom", WEBB_SPACE, 6), item("SpaceNews", STARSHIP, 6)])
        self.assertEqual(r[0]["coverage"], 2)
        self.assertGreater(r[0]["score"], r[1]["score"])

    def test_hn_points_lift_a_single_source_story(self):
        r = self.rows([item("NASA", ROCKETLAB, 6, hn_points=300), item("SpaceNews", STARSHIP, 6)])
        self.assertEqual(r[0]["title"], ROCKETLAB[0])

    def test_old_stories_decay_below_fresh_ones(self):
        r = self.rows([item("NASA", WEBB_NASA, 60, hn_points=100), item("SpaceNews", STARSHIP, 1)])
        self.assertEqual(r[0]["title"], STARSHIP[0])

    def test_also_links_list_other_outlets_once(self):
        r = self.rows([item("NASA", WEBB_NASA, 6), item("SpaceCom", WEBB_SPACE, 5)])
        self.assertEqual(len(r), 1)
        self.assertEqual(len(r[0]["also"]), 1)
        self.assertNotEqual(r[0]["also"][0]["source"], r[0]["source"])


class HnTests(unittest.TestCase):
    def test_url_key_ignores_scheme_www_tracking(self):
        self.assertEqual(digest.url_key("http://www.a.com/x/?utm_source=z"), digest.url_key("https://a.com/x"))

    def test_needs_hn_rules(self):
        fresh = item("A", STARSHIP, 1)
        self.assertTrue(digest.needs_hn(fresh, NOW, W))                       # never checked
        fresh["hn"] = {"points": 0, "checked": (NOW - timedelta(hours=4)).isoformat()}
        self.assertTrue(digest.needs_hn(fresh, NOW, W))                       # stale check
        fresh["hn"]["checked"] = (NOW - timedelta(hours=1)).isoformat()
        self.assertFalse(digest.needs_hn(fresh, NOW, W))                      # recent check
        old = item("A", STARSHIP, 100)
        old["hn"] = {"points": 5, "checked": (NOW - timedelta(hours=30)).isoformat()}
        self.assertFalse(digest.needs_hn(old, NOW, W))                        # too old to recheck


class EndToEnd(unittest.TestCase):
    def feed(self, path, entries):
        xml = "".join(
            f"<item><title>{t}</title><link>https://{path.stem}.example/{i}?utm_source=rss</link>"
            f"<pubDate>{format_datetime(NOW - timedelta(hours=h))}</pubDate><description>{s}</description></item>"
            for i, ((t, s), h) in enumerate(entries)
        )
        path.write_text(f'<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>{xml}</channel></rss>')

    def test_full_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.feed(d / "nasa.xml", [(WEBB_NASA, 5), (ROCKETLAB, 30)])
            self.feed(d / "spacecom.xml", [(WEBB_SPACE, 4), (STARSHIP, 2)])
            (d / "feeds.json").write_text(json.dumps([
                {"name": "NASA", "url": str(d / "nasa.xml")},
                {"name": "SpaceCom", "url": str(d / "spacecom.xml")},
            ]))
            def fake_hn(it):  # only the Starship story is on HN, like the real API's "no match" result otherwise
                if "starship" in it["title"].lower():
                    return it["id"], {"points": 120, "comments": 33, "hn_id": "42"}
                return it["id"], {"points": 0, "comments": 0, "hn_id": None}
            digest.hn_lookup = fake_hn
            out = d / "site" / "index.html"
            digest.main(["--feeds", str(d / "feeds.json"), "--state", str(d / "state.json"), "--out", str(out)])
            page = out.read_text()
            self.assertEqual(page.count("<li "), 3)                 # 4 articles -> 3 stories
            self.assertIn("2 outlets", page)
            self.assertIn("HN 120 pts, 33 comments", page)
            self.assertIn("also:", page)
            self.assertNotIn("utm_source", page)
            self.assertTrue((out.parent / "manifest.webmanifest").exists())
            self.assertIn('rel="manifest"', page)
            self.assertEqual(page.count("news.ycombinator.com"), 1)  # badge only where the story is on HN
            # trending order: Starship (HN 120) should be first; Webb (2 outlets) second
            first_li = page.split("<li ", 2)[1]
            self.assertIn("Starship", first_li)
            # second run reuses cached HN data -> state keeps 'hn'
            state = json.loads((d / "state.json").read_text())
            self.assertTrue(all("hn" in s for s in state))


if __name__ == "__main__":
    unittest.main()
