"""A speed case whose fixed conversation alone overflows its prompt budget under a model's template is not
measurable for that model: prepare records it, prefill is scored over the prefill cases left, the status says the
result is partial, and it does not compare with a result over another case set."""
import json
import unittest

from crit_eval import prefill_cases
from crit_eval.quality import prepare
from crit_eval.reports import status


class Text:
    """A model text of a token a character."""
    class tokenizer:
        encode = staticmethod(lambda text, **_: [ord(c) for c in text])
        decode = staticmethod(lambda ids: "".join(map(chr, ids)))

    def thinking_off(self, tools=None):
        return {}

    def render(self, messages, tools=None, **_):
        return "".join(f"<{m['role']}>{m.get('content') or ''}" for m in messages) + "<assistant>"

    def encode_chat(self, messages, tools=None, **_):
        return self.tokenizer.encode(self.render(messages, tools))


def agent_long():
    suite = json.loads((prepare.SUITE_DIR / "speed.json").read_text(encoding="utf-8"))
    return next(case for case in suite["cases"] if case["id"] == "agent-long")


class UnmeasurableTests(unittest.TestCase):
    def test_prefill_cases_leave_out_what_the_data_could_not_build(self):
        protocol = {"speed": {"prefill_cases": ["long-summary", "agent-long"]}}
        self.assertEqual(prefill_cases(protocol), ["long-summary", "agent-long"])
        self.assertEqual(prefill_cases(protocol, {"agent-long": "overflows"}), ["long-summary"])

    def test_an_overflowing_frame_is_its_own_error(self):
        self.assertTrue(issubclass(prepare.FrameOverflow, ValueError))

    def test_a_conversation_past_its_length_leaves_out_the_file_reads_its_request_does_not_name(self):
        case, text = agent_long(), Text()
        rendered = len(text.tokenizer.encode(text.render(prepare.speed_messages(case, "")[0])))
        case["prompt_tokens"] = rendered - 100                              # the template writes the conversation past it
        ids, messages, _, fitted = prepare.fitted_prompt(text, case)
        self.assertEqual(len(ids), case["prompt_tokens"])
        self.assertEqual(fitted, {"left_out": ["prepare.py"]})              # the last read, and no more than fits
        said = "".join(m.get("content") or "" for m in messages)
        self.assertNotIn((prepare.SUITE_DIR / "agent/prepare.py.txt").read_text(encoding="utf-8")[:200], said)
        calls = [c["function"]["arguments"]["path"] for m in messages for c in m.get("tool_calls") or ()]
        self.assertNotIn("eval/crit_eval/prepare.py", calls)                # the call goes with its result
        self.assertIn("eval/crit_eval/headroom.py", calls)
        prepare.api_messages(messages)                                      # every result keeps its call
        case["prompt_tokens"] = 1000                                        # what the request names always stays
        with self.assertRaisesRegex(prepare.FrameOverflow, "without its reads of prepare.py, headroom.py, cli.py, metrics.py too"):
            prepare.fitted_prompt(text, case)

    def test_a_document_too_short_for_its_case_goes_on_with_the_long_document(self):
        case, text = agent_long(), Text()
        frame = len(text.tokenizer.encode(text.render(prepare.speed_messages(case, "")[0])))
        document = len((prepare.SUITE_DIR / case["document"]).read_text(encoding="utf-8"))
        case["prompt_tokens"] = frame + document
        as_is = prepare.fitted_prompt(text, case)
        self.assertEqual((len(as_is[0]), as_is[3]), (case["prompt_tokens"], {}))   # it fits: the suite's own case
        case["prompt_tokens"] += 500
        ids, messages, _, fitted = prepare.fitted_prompt(text, case)
        self.assertEqual((len(ids), fitted), (case["prompt_tokens"], {"continued": "long_document.txt"}))
        self.assertEqual(prepare.speed_entry(text, {**case, "kind": "agent"}, 8)["fitted"], fitted)
        self.assertNotIn("fitted", prepare.speed_entry(text, {"id": "chat", "kind": "prose", "messages": [
            {"role": "user", "content": "Hi"}]}, 8))

    def test_a_document_too_short_for_the_budget_is_unmeasurable(self):
        from unittest import mock
        case = {"id": "agent-long", "prompt_tokens": 100, "document": "agent/reference.py.txt",
                "messages": [{"role": "user", "content": "{document}"}]}
        with mock.patch.object(prepare, "document_frame", return_value=([1] * 40, [2] * 10)), \
                mock.patch.object(prepare, "piece_ids", return_value=[3] * 30):
            with self.assertRaises(prepare.FrameOverflow) as found:
                prepare.speed_prompt(object(), case)
        self.assertIn("30 tokens", str(found.exception))
        self.assertIn("50", str(found.exception))

    def test_results_over_other_case_sets_do_not_compare(self):
        full = {"model_sha256": "m", "suite_sha256": "s", "protocol": "crit-eval-v0.8.0"}
        partial = {**full, "speed_unmeasurable": {"agent-long": "the template renders 15,884 tokens of 14,336"}}
        found = status.changes(partial, full)
        self.assertFalse(found["comparable"])
        self.assertIn("agent-long", found["reason"])
        self.assertFalse(status.changes(full, partial)["comparable"])

    def test_the_protocol_states_the_rule(self):
        from pathlib import Path
        protocol = json.loads((Path(status.__file__).parents[1] / "protocol.json").read_text(encoding="utf-8"))
        self.assertIn("partial", protocol["speed"]["unmeasurable_cases"])


if __name__ == "__main__":
    unittest.main()
