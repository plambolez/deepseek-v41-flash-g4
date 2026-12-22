"""Portable checks. No cloud, public downloads, local history or model required."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import cases
import client
import compare


def replies(*deltas, finish="stop"):
    times = dict(cache_n=8, prompt_n=12, prompt_ms=120, predicted_ms=25, predicted_n=3,
                 predicted_per_second=120, prompt_per_second=100)
    usage = dict(prompt_tokens=20, prompt_tokens_details=dict(cached_tokens=8), completion_tokens=3,
                 completion_tokens_details=dict(reasoning_tokens=1))
    chunks = [dict(choices=[dict(delta=d)]) for d in deltas]
    chunks += [dict(choices=[dict(delta={}, finish_reason=finish)], timings=times),
               dict(choices=[], usage=usage)]
    return [b": ping\n", *(b"data: " + client.encoded(c) + b"\n" for c in chunks), b"data: [DONE]\n"]


def article(i):
    ps = []
    for j in range(10):
        text = f"Blue {i}, green {j}, amber."
        qa = [dict(id=f"{i}-{j}-{n}", question=f"Which color is number {n}?", answers=[{"text": s}])
              for n, s in enumerate(("Blue", "green", "amber"))]
        ps.append(dict(context=text, qas=qa))
    return dict(title=f"Article_{i}", paragraphs=ps)


class Sampler(unittest.TestCase):
    def test_opening_rotates_whole_trees(self):
        rows = []
        for i in range(100):
            for j in range(5):
                rows.append(dict(message_id=f"{i}-{j}", message_tree_id=f"{i}-0",
                                 parent_id=f"{i}-{j-1}" if j else None, role="assistant" if j % 2 else "prompter",
                                 lang="en", text=f"{i} message {j}", deleted=False, review_result=True,
                                 labels={}, synthetic=False))

        def pick(seed, holdout=False):
            return cases.chat(rows, random.Random(seed), holdout)

        key, steps = pick(2)
        self.assertEqual(pick(2), (key, steps))
        self.assertEqual([r["name"] for r in steps], ["chat.1", "chat.2", "chat.3"])
        self.assertEqual([len(r["messages"]) for r in steps], [1, 3, 5])
        self.assertEqual(steps[1]["messages"], steps[2]["messages"][:3])
        self.assertEqual([m["role"] for m in steps[2]["messages"]],
                         ["user", "assistant", "user", "assistant", "user"])
        pools = [{pick(i, split)[0]["tree"] for i in range(20)} for split in (False, True)]
        self.assertTrue(all(len(p) > 5 for p in pools))
        self.assertFalse(pools[0] & pools[1])

    def test_switch_same_requests_and_frozen_history(self):
        rng = random.Random(1)
        data = [article(i) for i in range(120)]
        docs = cases.articles(data, rng, False)
        held = cases.articles(data, rng, True)
        self.assertFalse({x["title"] for x in docs} & {x["title"] for x in held})
        source, web = cases.research(docs, rng)
        _, resume = cases.continuity(docs[4:], rng, 1600, lambda msgs: len(str(msgs)), len)
        self.assertGreaterEqual(sum(m["role"] == "tool" for m in resume[0]["messages"]), 5)
        self.assertNotIn(source["article"] + '"', json.dumps(resume))
        self.assertTrue(any(x in resume[0]["messages"][2]["content"] for x in resume[-1]["check"]["answers"]))
        plan = dict(families=dict(web=web, resume=resume), tools=cases.TOOLS, systems={"web": "web", "resume": "resume"}, effort="none")
        switched, control = client.schedule(plan), client.schedule(plan, True)
        self.assertEqual(switched, [resume[0], *web, resume[1]])
        self.assertEqual(control, [*resume, *web])
        ids = lambda order: sorted(client.digest(client.request(plan, r, "model")) for r in order)
        self.assertEqual(ids(switched), ids(control))
        self.assertNotIn("check", client.request(plan, resume[-1], "model"))
        self.assertEqual(web[2]["messages"][-1]["tool_call_id"], web[2]["messages"][-2]["tool_calls"][0]["id"])

    def test_edit_preserves_lines_and_never_executes(self):
        source = "+++ b/sample.py\n@@ -1,3 +1,3 @@\n " + "a" * 100 + "\n-    old\n+    new\n tail\n"
        data = [dict(instance_id="sample__tree-1", model_patch=source)]
        _, rows = cases.edits(data, random.Random(1), cases.held_out("sample/tree"))
        original = rows[-1]["messages"][-1]["content"]
        check = rows[-1]["check"]
        self.assertEqual(check["args"]["content"], original.replace("old", "new"))
        args = dict(check["args"])
        action = {"name": "replace_block", "arguments": json.dumps(args)}
        reply = dict(answer="", calls=[action], finish="tool_calls")
        self.assertEqual(client.issues(check, reply), [])
        action["arguments"] = json.dumps(dict(args, content="new"))
        self.assertTrue(client.issues(check, reply))

    def test_bad_cached_data_never_used(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "codex.md").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cases.source(root, "codex.md")

    def test_escaped_article_titles(self):
        a = article(0)
        a["title"] = "One_%26_Two_(city)"
        _, rows = cases.research([a], random.Random(1))
        self.assertIn("One & Two (city)", rows[0]["messages"][0]["content"])
        url = rows[-1]["check"]["cite"]
        self.assertTrue(url.endswith("One_%26_Two_%28city%29"))
        self.assertIn(url, rows[1]["messages"][-1]["content"])
        self.assertEqual(rows[1]["check"]["args"]["url"], url)


class Stream(unittest.TestCase):
    def test_delivery_clock_includes_bursts_and_tool_positions(self):
        lines = replies({}, {}, finish="tool_calls")
        for i, lp in enumerate([{"content": [{}], "reasoning_content": [{}]},
                                {"tool_calls": [{"index": 0, "content": [{}]}]}], 1):
            event = json.loads(lines[i][5:])
            event["choices"][0]["logprobs"] = lp
            lines[i] = b"data: " + client.encoded(event)
        with patch.object(client.time, "monotonic", side_effect=[11, 11.05, 12, 13, 14]):
            m, _ = client.collect(lines, 10)
        self.assertEqual((m["delivered_positions"], m["p95_token_delivery_ms"]), (3, 50))
        self.assertIsNone(m["p95_chunk_ms"])
        m.update(name="edit.write", issues=[])
        self.assertIn("50.0", client.show(m, token_gaps=True))
        self.assertEqual(client.show(m).split()[-1], "-")

    def test_clocks_and_counts(self):
        lines = replies(dict(content="  "), dict(reasoning_content="hidden"), dict(content="A"), dict(content="B"))
        with patch.object(client.time, "monotonic", side_effect=[11, 12, 13, 13.25, 14, 15, 16]):
            m, raw = client.collect(lines, 10)
        self.assertEqual([m[k] for k in ("first_visible_ms", "first_reasoning_ms", "total_ms")], [3000, 2000, 6000])
        self.assertEqual((m["p95_chunk_ms"], m["max_chunk_ms"], m["computed"]), (250, 250, 12))
        self.assertEqual(raw["answer"], "  AB")
        self.assertNotIn("hidden", str(raw) + str(m))
        self.assertNotIn("AB", str(m))

    def test_tool_only_and_errors(self):
        lines = replies(dict(tool_calls=[dict(index=0, function=dict(name="web_search", arguments='{"query":'))]),
                        dict(tool_calls=[dict(index=0, function=dict(arguments='"x"}'))]), finish="tool_calls")
        m, reply = client.collect(lines, 0)
        self.assertIsNone(m["first_visible_ms"])
        self.assertGreater(m["tool_ready_ms"], 0)
        self.assertEqual(client.issues(dict(tool="web_search"), reply), [])
        reply["calls"][0]["arguments"] = "{"
        self.assertTrue(client.issues(dict(tool="web_search"), reply))
        for bad in [lines[:-1], lines[:-2]+lines[-1:], [b'data: {"error":true}', *lines],
                    [x.replace(b'"prompt_n":12', b'"prompt_n":13') for x in lines]]:
            with self.assertRaises(ValueError):
                client.collect(bad, 0)

    def test_no_credit_for_url_or_partial_answer(self):
        c = dict(answers=["blue"], cite="https://example.org/blue")
        for text, end in [("the blue", "stop"), ("blueberry " + c["cite"], "stop"), ("blue " + c["cite"], "length")]:
            self.assertTrue(client.issues(c, dict(answer=text, calls=[], finish=end)))
        self.assertFalse(client.issues(c, dict(answer="Blue. " + c["cite"], calls=[], finish="stop")))


class Paired(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.plan = dict(seed=3, split="development", suite="routine", tools=[], effort="none",
                         systems={k:k for k in ["web", "chat", "resume", "edit"]},
                         families={name: [dict(cases.step(name+".1", [], 10), estimated_input=20)]
                                   for name in ("web", "edit", "chat")})
        self.plan["families"]["resume"] = [dict(cases.step("resume."+phase, [], 10), estimated_input=20)
                                             for phase in ("read", "return")]

    def trial(self, tag, together=False, fail=False):
        root = Path(self.temp.name) / tag
        calls = []

        def send(port, body, session, timeout):
            if fail and calls:
                raise TimeoutError("deadline")
            calls.append(session)
            m, reply = client.collect(replies({"content": "private text"}), 0)
            m.update(total_ms=100, first_visible_ms=20)
            return m, reply
        with patch.object(client, "status", return_value={"model": "ds41", "context": {}}), \
                patch.object(client, "stream", send), redirect_stdout(io.StringIO()):
            result = client.run(self.plan, root, 8080, "test", 15, together)
        self.assertEqual(len(set(calls)), 4)
        self.assertEqual(result, json.loads((root / "result.json").read_bytes()))
        self.assertNotIn("private text", str(result))
        return result

    def test_output_budget_and_mismatch(self):
        a = self.trial("x")
        with self.assertRaises(FileExistsError):
            self.trial("x")
        with self.assertRaises(TimeoutError):
            self.trial("timeout", fail=True)
        b = json.loads((Path(self.temp.name) / "timeout/result.json").read_bytes())
        self.assertEqual((b["status"], len(b["calls"])), ("incomplete", 1))
        for wrong in [b, dict(a, plan_sha256="changed"), dict(a, calls=a["calls"][1:]), dict(a, order="together")]:
            with self.assertRaises(ValueError):
                compare.paired(a, wrong, False)
        b = deepcopy(a)
        b["calls"][0]["request_sha256"] = "unpaired"
        with self.assertRaises(ValueError):
            compare.paired(a, b, False)

    def test_switch_and_omissions(self):
        a, b = self.trial("a"), self.trial("b")
        c = self.trial("c", True)
        pairs = compare.paired(c, a, True)
        self.assertEqual([x["name"] for x, _ in pairs], ["resume.return"])
        for x in b["calls"]:
            x["total_ms"] = 20 if x["name"] == "edit.1" else 104
        with redirect_stdout(io.StringIO()):
            saved, omitted, advice = compare.compare(a, b)
        self.assertGreater(saved, 0)
        self.assertLess(omitted["edit"], 0)
        self.assertIn("direction", advice)
        b["calls"][0]["first_visible_ms"] *= 2
        with redirect_stdout(io.StringIO()):
            self.assertIn("opening", compare.compare(a, b)[2])

    def test_compare_displays_delivery_gaps_for_tool_calls(self):
        a = self.trial("x")
        b = deepcopy(a)
        a["calls"][0].update(delivered_positions=3, p95_token_delivery_ms=70)
        b["calls"][0].update(delivered_positions=3, p95_token_delivery_ms=58)
        with redirect_stdout(io.StringIO()) as table:
            compare.compare(a, b)
        self.assertIn("tok p95", table.getvalue())
        self.assertIn("-12.0", table.getvalue())

    def test_equal_length_changes_and_missing_opening_text(self):
        a, b = self.trial("a"), self.trial("b")
        for row in b["calls"]:
            row["total_ms"] = 80
        b["calls"][0]["answer_sha256"] = "changed"
        with redirect_stdout(io.StringIO()):
            self.assertIn("quality", compare.compare(a, b)[2])
            b["status"] = "flagged"
            b["calls"][0]["first_visible_ms"] = None
            self.assertIn("failed checks", compare.compare(a, b)[2])
        reply = dict(answer="", calls=[dict(name="web_search", arguments='{"query":"a"}')], finish="tool_calls")
        self.assertEqual(client.issues({}, reply), ["expected a text answer"])


if __name__ == "__main__":
    unittest.main()
