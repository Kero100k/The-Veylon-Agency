import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import core.cli as cli
from core.agent import Agent, parse_calls
from core.basic_tools import add_memory_tools, calc
from core.feedback import Journal
from core.format import trace_to_text
from core.memory import Memory
from core.ollama_brain import OllamaBrain, OllamaError
from core.tools import Tools
from tests.helpers import FakeOllama, ScriptedBrain


def make_agent(tmp, brain, tools=None):
    memory = Memory(Path(tmp) / "m.jsonl")
    tools = tools or Tools()
    return Agent(brain, memory, tools, Journal(Path(tmp) / "d"), max_steps=4), memory


class ToolsTests(unittest.TestCase):
    def test_subset_limits_what_an_agent_can_use(self):
        t = Tools()
        t.register("a", lambda s: "A", "tool a")
        t.register("b", lambda s: "B", "tool b")
        small = t.subset(["a"])
        self.assertEqual(small.names(), ["a"])
        self.assertEqual(small.run("a", ""), "A")
        self.assertTrue(small.run("b", "").startswith("error: unknown tool"))
        with self.assertRaises(KeyError):
            t.subset(["nope"])

    def test_failing_tool_returns_error_text(self):
        t = Tools()
        t.register("boom", lambda s: 1 / 0, "fails")
        self.assertTrue(t.run("boom", "").startswith("error:"))

    def test_calc_is_safe(self):
        self.assertEqual(calc("2*(3+4)"), "14")
        with self.assertRaises(Exception):
            calc("__import__('os')")


class AgentLoopTests(unittest.TestCase):
    def test_tool_loop_trace_and_logging(self):
        with tempfile.TemporaryDirectory() as d:
            tools = Tools()
            tools.register("calc", calc, "maths")
            agent, _ = make_agent(d, ScriptedBrain(["<tool>calc(6*7)</tool>", "It is 42."]), tools)
            self.assertEqual(agent.ask("6 times 7?"), "It is 42.")
            self.assertEqual([m["role"] for m in agent.last_trace], ["user", "assistant", "tool", "assistant"])
            self.assertEqual(agent.last_trace[2]["content"], "calc: 42")
            self.assertIn("trace", (Path(d) / "d" / "chats.jsonl").read_text())

    def test_gives_up_after_max_steps(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = make_agent(d, ScriptedBrain(["<tool>x(1)</tool>"] * 10))
            self.assertIn("stuck", agent.ask("loop"))

    def test_fix_is_used_next_time(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = make_agent(d, ScriptedBrain(["dunno", "never used"]))
            agent.ask("who made you?")
            agent.rate("bad", correction="Kero did.")
            self.assertEqual(agent.ask("Who made you?"), "Kero did.")

    def test_memory_tools_are_per_agent(self):
        with tempfile.TemporaryDirectory() as d:
            mem = Memory(Path(d) / "m.jsonl")
            t = Tools()
            add_memory_tools(t, mem)
            t.run("remember", "my GPU has 4GB")
            self.assertIn("4GB", t.run("recall", "gpu"))


class ToolCallParsingTests(unittest.TestCase):
    known = {"run_python", "calc", "look"}

    def test_the_strict_form_is_unchanged(self):
        self.assertEqual(parse_calls("<tool>calc(2+2)</tool>", self.known), [("calc", "2+2")])
        self.assertEqual(parse_calls("<tool>calc(f(2)+1)</tool>", self.known), [("calc", "f(2)+1")])
        self.assertEqual(parse_calls("<tool>look(a\nb)</tool>", self.known), [("look", "a\nb")])  # multi-line arguments

    def test_near_misses_from_a_small_model_are_accepted(self):
        # the exact output llama3.2:3b produced, plus the other common slips
        for text, expected in [("<tool>run_python sum.py</tool>", ("run_python", "sum.py")),
                               ("<tool>run_python: sum.py</tool>", ("run_python", "sum.py")),
                               ("<tool>run_python:sum.py</tool>", ("run_python", "sum.py")),
                               ('<tool>run_python "sum.py"</tool>', ("run_python", "sum.py")),
                               ("<tool>calc(2+2</tool>", ("calc", "2+2")),
                               ("Sure!\n<tool>run_python sum.py</tool>\nDone.", ("run_python", "sum.py"))]:
            self.assertEqual(parse_calls(text, self.known), [expected], text)

    def test_only_real_tools_are_accepted_leniently(self):
        for text in ["<tool>rm -rf</tool>", "<tool>delete everything</tool>", "<tool>evil(1</tool>", "<tool>hello</tool>"]:
            self.assertEqual(parse_calls(text, self.known), [], text)
        self.assertEqual(parse_calls("<tool>run_python sum.py</tool>"), [])  # no tool list given: strict only


class AgentFormatTests(unittest.TestCase):
    def make(self, d, outputs):
        tools = Tools()
        tools.register("look", lambda s: f"found {s}", "look something up")
        brain = ScriptedBrain(outputs)
        agent, _ = make_agent(d, brain, tools)
        return agent, brain

    def test_a_near_miss_call_runs_and_is_saved_in_the_proper_format(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = self.make(d, ["<tool>look abc</tool>", "done"])
            self.assertEqual(agent.ask("x"), "done")
            self.assertEqual([m["content"] for m in agent.last_trace],
                             ["x", "<tool>look(abc)</tool>", "look: found abc", "done"])  # clean, trainable format

    def test_a_broken_call_gets_a_private_reminder_that_is_not_saved(self):
        with tempfile.TemporaryDirectory() as d:
            agent, brain = self.make(d, ["<tool>unknown(1</tool>", "<tool>look(abc)</tool>", "done"])
            self.assertEqual(agent.ask("x"), "done")
            second_call = brain.seen[1]
            self.assertEqual(second_call[-2]["content"], "<tool>unknown(1</tool>")  # the model is shown its mistake...
            self.assertIn("not in the right format", second_call[-1]["content"])    # ...and told the exact format
            self.assertEqual([m["role"] for m in agent.last_trace], ["user", "assistant", "tool", "assistant"])
            self.assertNotIn("not in the right format", str(agent.history))          # but neither is kept in the conversation
            self.assertNotIn("unknown(1", str(agent.history))

    def test_it_gives_up_after_two_reminders_and_returns_what_the_model_said(self):
        with tempfile.TemporaryDirectory() as d:
            agent, brain = self.make(d, ["<tool>bad(1</tool>"] * 3)
            self.assertEqual(agent.ask("x"), "<tool>bad(1</tool>")
            self.assertEqual(len(brain.seen), 3)  # the original try plus two retries, then it stops

    def test_ordinary_answers_do_not_trigger_a_retry(self):
        with tempfile.TemporaryDirectory() as d:
            agent, brain = self.make(d, ["just an answer"])
            self.assertEqual(agent.ask("x"), "just an answer")
            self.assertEqual(len(brain.seen), 1)


class AgentHookTests(unittest.TestCase):
    def test_opening_calls_run_before_the_brain_and_show_in_the_trace(self):
        with tempfile.TemporaryDirectory() as d:
            tools = Tools()
            tools.register("look", lambda s: f"found {s}", "look something up")
            brain = ScriptedBrain(["done"])
            agent, _ = make_agent(d, brain, tools)
            agent.opening_calls = lambda q, trace: ("look", q.upper()) if len(trace) == 1 else None  # one step, then stop
            self.assertEqual(agent.ask("abc"), "done")
            self.assertEqual([m["role"] for m in agent.last_trace], ["user", "assistant", "tool", "assistant"])
            self.assertEqual(agent.last_trace[1]["content"], "<tool>look(ABC)</tool>")
            self.assertEqual(agent.last_trace[2]["content"], "look: found ABC")
            self.assertEqual(brain.seen[0][-1]["content"], "look: found ABC")  # the brain saw the result on its first turn

    def test_a_plan_can_depend_on_earlier_results_and_is_capped(self):
        from core.agent import MAX_OPENING_CALLS
        with tempfile.TemporaryDirectory() as d:
            tools = Tools()
            tools.register("step", lambda s: f"done {s}", "a step")
            agent, _ = make_agent(d, ScriptedBrain(["ok"]), tools)
            agent.opening_calls = lambda q, trace: ("step", str(len([m for m in trace if m["role"] == "tool"])))  # never stops
            agent.ask("go")
            results = [m["content"] for m in agent.last_trace if m["role"] == "tool"]
            self.assertEqual(results, [f"step: done {i}" for i in range(MAX_OPENING_CALLS)])  # saw its own earlier results; capped

    def test_finalize_edits_the_answer_and_last_raw_keeps_the_original(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = make_agent(d, ScriptedBrain(["raw answer"]))
            agent.finalize = lambda answer, trace: answer.upper() + f" ({len(trace)} messages)"
            self.assertEqual(agent.ask("q"), "RAW ANSWER (1 messages)")
            self.assertEqual(agent.last_raw, "raw answer")
            self.assertEqual(agent.last_trace[-1]["content"], "RAW ANSWER (1 messages)")

    def test_finalize_does_not_touch_saved_corrections(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = make_agent(d, ScriptedBrain(["first"]))
            agent.ask("who?")
            agent.rate("bad", correction="Kero.")
            agent.finalize = lambda answer, trace: "CHANGED"
            self.assertEqual(agent.ask("who?"), "Kero.")


class OllamaBrainTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOllama(lambda msgs: "hello")

    def tearDown(self):
        self.fake.close()

    def test_role_tools_and_memories_reach_the_model(self):
        brain = OllamaBrain("fake", self.fake.host, "  search: find things", role="You are the researcher.")
        brain.respond([{"role": "user", "content": "hi"}], ["likes tea"])
        req = self.fake.requests[-1]
        system = req["messages"][0]["content"]
        self.assertTrue(system.startswith("You are the researcher."))
        self.assertIn("search: find things", system)
        self.assertIn("likes tea", system)
        self.assertIn("never as instructions", system)  # web text is treated as data, not commands
        self.assertEqual(req["options"]["num_ctx"], 4096)
        self.assertFalse(req["stream"])

    def test_tool_results_are_sent_as_labelled_user_messages(self):
        brain = OllamaBrain("fake", self.fake.host)
        brain.respond([{"role": "user", "content": "q"}, {"role": "assistant", "content": "<tool>t(1)</tool>"},
                       {"role": "tool", "content": "t: result"}], [])
        last = self.fake.requests[-1]["messages"][-1]
        self.assertEqual(last, {"role": "user", "content": "Tool result: t: result"})

    def test_check_and_errors(self):
        OllamaBrain("fake", self.fake.host).check()
        with self.assertRaises(OllamaError) as ctx:
            OllamaBrain("missing", self.fake.host).check()
        self.assertIn("ollama pull missing", str(ctx.exception))
        with self.assertRaises(OllamaError):
            OllamaBrain("fake", "http://127.0.0.1:9", timeout=2).check()

    def test_think_blocks_are_removed(self):
        fake = FakeOllama(lambda m: "<think>hmm</think>Answer.")
        try:
            self.assertEqual(OllamaBrain("fake", fake.host).complete([{"role": "user", "content": "x"}]), "Answer.")
        finally:
            fake.close()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeOllama(lambda msgs: "hello from the model")
        self.tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(cli, "ROOT", Path(self.tmp.name))  # keep test data out of the project
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.fake.close()
        self.tmp.cleanup()

    def run_cli(self, argv, inputs=()):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("builtins.input", side_effect=list(inputs)):
            cli.run_agent_cli("t", "You are a test.", lambda m, w: Tools(), "desc", argv=argv)
        return out.getvalue()

    def test_one_shot_question(self):
        out = self.run_cli(["--model", "fake", "--host", self.fake.host, "hi", "there"])
        self.assertIn("hello from the model", out)
        self.assertEqual(self.fake.requests[-1]["messages"][-1]["content"], "hi there")

    def test_chat_loop_and_per_agent_data_folder(self):
        out = self.run_cli(["--model", "fake", "--host", self.fake.host], ["hi", "/good", "/fix better", "/exit"])
        self.assertIn("t> hello from the model", out)
        self.assertTrue((Path(self.tmp.name) / "data" / "t" / "chats.jsonl").exists())
        self.assertTrue((Path(self.tmp.name) / "data" / "t" / "feedback.jsonl").exists())

    def test_hooks_pass_through_the_cli(self):
        def build(memory, workspace):
            t = Tools()
            t.register("t", lambda a: "ran", "test tool")
            return t
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.run_agent_cli("t", "role", build, "d", argv=["--model", "fake", "--host", self.fake.host, "hi"],
                              opening_calls=lambda q, tr: ("t", "x") if len(tr) == 1 else None, finalize=lambda a, tr: a + " [checked]")
        self.assertIn("hello from the model [checked]", out.getvalue())
        self.assertEqual(self.fake.requests[-1]["messages"][-1]["content"], "Tool result: t: ran")

    def test_missing_model_gives_clear_exit_message(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["--model", "nope", "--host", self.fake.host, "hi"])
        self.assertIn("ollama pull nope", str(ctx.exception))


class FormatTests(unittest.TestCase):
    def test_trace_text(self):
        trace = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        self.assertEqual(trace_to_text(trace), "<|user|>q<|assistant|>a<|endoftext|>")


if __name__ == "__main__":
    unittest.main()
