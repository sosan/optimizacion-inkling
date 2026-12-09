"""Tests for serve/context_compress.py - in particular the slice-10 T1/T2/T3 fold hierarchy.

Run: python3 -m unittest serve.test_context_compress -v   (from the repo root)
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace

from serve import context_compress as cc


class FakeSvc:
    """Minimal engine double: prepare/run like Service, always summarizing to a fixed text."""

    def __init__(self, summary="SUMMARY-OF-RANGE " + "s" * 3000):
        self.summary = summary
        self.prompts = []

    def prepare(self, prompt, tools, kw, max_new, cancel=None, guard=None):
        self.prompts.append(prompt)
        return list(range(8)), False, None

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        yield "event", SimpleNamespace(kind="content", text=self.summary)
        yield "done", {"completion_tokens": 4, "finish": "stop"}


def msgs(n: int, prefix: str = "m") -> list[dict]:
    """n plain user/assistant messages, each big enough that a 2-message span passes the no-room gate."""
    out = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        out.append({"role": role, "content": f"{prefix}{i} " + "x" * 1200})
    return out


class HierarchyTest(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        for k in list(os.environ):
            if k.startswith("INKLING_CC") or k == "INKLING_CONTEXT_COMPRESS":
                del os.environ[k]
        os.environ["INKLING_CC_PRESERVE_FIRST_USER"] = "0"   # keep test messages foldable
        self.dir = tempfile.mkdtemp(prefix="cc-test-")
        self.svc = FakeSvc()
        self.sess = cc.Session("t1", self.dir)
        self.history = msgs(12)
        self.sess.note_request(self.history)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        shutil.rmtree(self.dir, ignore_errors=True)

    def compress(self, start, end, tier=None, sess=None, history=None):
        args = {"start": start, "end": end}
        if tier is not None:
            args["tier"] = tier
        return cc._compress(self.svc, sess or self.sess, history or self.history, args, threading.Event())

    def test_t1_fold_and_rebuild(self):
        r = self.compress(0, 4)
        self.assertIn("folded messages [0,4)", r)
        wire = self.sess.rebuild(self.history)
        self.assertEqual(len(wire), 9)                       # 12 - 4 + 1 summary
        self.assertIn("[compressed messages 0..3]", wire[0]["content"])
        self.assertEqual(wire[1]["content"], self.history[4]["content"])
        self.assertEqual(self.sess.folds[0].get("tier", 1), 1)
        self.assertNotIn("children", self.sess.folds[0])

    def test_t2_auto_detect_over_two_t1_folds(self):
        self.compress(0, 4)
        self.compress(4, 8)
        r = self.compress(0, 8)                              # no tier: auto-detect -> T2
        self.assertIn("T2", r)
        self.assertEqual(len(self.sess.folds), 3)
        t2 = [f for f in self.sess.folds if f.get("tier") == 2]
        self.assertEqual(len(t2), 1)
        self.assertEqual(len(t2[0]["children"]), 2)
        wire = self.sess.rebuild(self.history)
        self.assertEqual(len(wire), 5)                       # 12 - 8 + 1 T2 summary
        self.assertIn("(T2)", wire[0]["content"])
        # the summary call saw the two child summaries, not the raw messages
        body = self.svc.prompts[-1][1]["content"]
        self.assertIn("SUMMARY-OF-RANGE", body)
        self.assertNotIn("m0 ", body)

    def test_t3_over_two_t2_folds(self):
        s2 = cc.Session("t3", self.dir)
        h2 = msgs(16, "n")
        s2.note_request(h2)
        for s, e in ((0, 4), (4, 8), (8, 12), (12, 14)):
            self.compress(s, e, sess=s2, history=h2)
        self.compress(0, 8, sess=s2, history=h2)             # T2
        self.compress(8, 14, sess=s2, history=h2)            # T2
        r = self.compress(0, 14, sess=s2, history=h2)        # auto -> T3
        self.assertIn("T3", r)
        t3 = [f for f in s2.folds if f.get("tier") == 3]
        self.assertEqual(len(t3), 1)
        self.assertEqual(len(t3[0]["children"]), 2)
        wire = s2.rebuild(h2)
        self.assertEqual(len(wire), 16 - 14 + 1)             # one T3 summary + 2 live tail messages
        self.assertIn("(T3)", wire[0]["content"])

    def test_max_tier_refused(self):
        s2 = cc.Session("tmax", self.dir)
        h2 = msgs(16, "n")
        s2.note_request(h2)
        for s, e in ((0, 4), (4, 8), (8, 12), (12, 14)):
            self.compress(s, e, sess=s2, history=h2)
        self.compress(0, 8, sess=s2, history=h2)
        self.compress(8, 14, sess=s2, history=h2)
        self.compress(0, 14, sess=s2, history=h2)           # T3
        r = self.compress(0, 14, sess=s2, history=h2)
        self.assertIn("maximum tier", r)

    def test_t2_requires_exact_cover(self):
        self.compress(0, 4)
        r = self.compress(0, 6, tier=2)                      # [4,6) is live raw messages
        self.assertIn("exactly cover", r)
        r = self.compress(0, 4, tier=3)                      # no tier-2 folds inside
        self.assertIn("not a tier-2 fold", r)

    def test_t2_single_fold_not_worth_it(self):
        self.compress(0, 4)
        r = self.compress(0, 4, tier=2)
        self.assertIn("at least", r)

    def test_t1_overlap_refused(self):
        self.compress(0, 4)
        r = self.compress(2, 6)
        self.assertIn("overlaps the existing fold", r)

    def test_decompress_peels_ladder(self):
        self.compress(0, 4)
        self.compress(4, 8)
        self.compress(0, 8)                                  # T2
        wire = self.sess.rebuild(self.history)
        self.assertEqual(len(wire), 5)
        r = self.sess.call("decompress", {"start": 0, "end": 8})
        self.assertIn("T2", r)
        wire = self.sess.rebuild(self.history)
        self.assertEqual(len(wire), 6)                       # two T1 summaries back: 12 - 8 + 2
        self.assertIn("[compressed messages 0..3]", wire[0]["content"])
        self.assertIn("[compressed messages 4..7]", wire[1]["content"])
        r = self.sess.call("decompress", {"start": 0, "end": 4})
        self.assertIn("restored messages [0,4)", r)
        wire = self.sess.rebuild(self.history)
        self.assertEqual(wire[0]["content"], self.history[0]["content"])

    def test_decompress_child_orphans_parent(self):
        self.compress(0, 4)
        self.compress(4, 8)
        self.compress(0, 8)                                  # T2 over both
        self.sess.call("decompress", {"start": 0, "end": 4})  # remove one child
        self.assertEqual([f.get("tier", 1) for f in self.sess.folds], [1])  # T2 pruned
        wire = self.sess.rebuild(self.history)
        self.assertEqual(len(wire), 9)

    def test_search_context_finds_tier2_summary(self):
        self.compress(0, 4)
        self.compress(4, 8)
        self.svc.summary = "UNIQUE-T2-MARKER " + "b" * 3000
        self.compress(0, 8)                                  # T2 summary contains the marker
        out = json.loads(self.sess.call("search_context", {"query": "unique-t2-marker"}))
        labels = [h["index"] for h in out["hits"]]
        self.assertIn("fold[0,8) T2", labels)

    def test_status_reports_tiers_and_hier_ranges(self):
        self.compress(0, 4)
        self.compress(4, 8)
        st = self.sess.status()
        self.assertEqual([f["tier"] for f in st["folds"]], [1, 1])
        self.assertEqual(st["hierarchical_ranges"], [{"start": 0, "end": 8, "tier": 2, "folds": 2}])
        self.compress(0, 8)                                  # T2
        st = self.sess.status()
        self.assertEqual(sorted(f["tier"] for f in st["folds"]), [1, 1, 2])
        t2 = [f for f in st["folds"] if f["tier"] == 2][0]
        self.assertEqual(t2["children"], 2)
        self.assertEqual(st["hierarchical_ranges"], [])      # T1s hidden under the T2
        self.assertEqual(st["compressible"], 12 - 2 - 8)     # only the top of the ladder counts

    def test_persistence_roundtrip_and_legacy(self):
        self.compress(0, 4)
        self.compress(4, 8)
        self.compress(0, 8)                                  # T2
        s2 = cc.Session.load("t1", self.dir)
        self.assertIsNotNone(s2)
        self.assertEqual(len(s2.folds), 3)
        t2 = [f for f in s2.folds if f.get("tier") == 2][0]
        self.assertEqual(len(t2["children"]), 2)
        wire = s2.rebuild(self.history)
        self.assertEqual(len(wire), 5)
        # legacy file: fold without tier loads as tier 1
        legacy = {"sid": "legacy", "history": self.history,
                  "folds": [{"start": 0, "end": 4, "summary": "old", "hash": "x"}]}
        with open(os.path.join(self.dir, "legacy.json"), "w") as f:
            json.dump(legacy, f)
        s3 = cc.Session.load("legacy", self.dir)
        self.assertEqual(s3.folds[0].get("tier", 1), 1)

    def test_rewind_drops_child_and_parent(self):
        self.compress(0, 4)
        self.compress(4, 8)
        self.compress(0, 8)                                  # T2
        h2 = list(self.history)
        h2[2] = {"role": "user", "content": "REWRITTEN " + "y" * 1200}
        self.sess.note_request(h2)                           # rewind of the [0,4) child
        tiers = sorted(f.get("tier", 1) for f in self.sess.folds)
        self.assertEqual(tiers, [1])                         # child [0,4) and parent T2 both dropped
        self.assertTrue(self.sess.stale)

    def test_no_room_to_shrink(self):
        small = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                 {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        s = cc.Session("small", self.dir)
        s.note_request(small)
        r = cc._compress(self.svc, s, small, {"start": 0, "end": 2}, threading.Event())
        self.assertIn("no room to shrink", r)


if __name__ == "__main__":
    unittest.main()
