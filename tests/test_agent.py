import tempfile
import unittest
from pathlib import Path

from agent.brain import RuleBrain
from agent.core import Agent
from agent.feedback import Journal
from agent.memory import Memory
from agent.tools import build_default_tools, calc


def make_agent(tmp):
    tmp = Path(tmp)
    (tmp / "workspace").mkdir()
    (tmp / "workspace" / "a.txt").write_text("file contents")
    memory = Memory(tmp / "memory.jsonl")
    journal = Journal(tmp / "data")
    return Agent(RuleBrain(), memory, build_default_tools(memory, tmp / "workspace"), journal)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.agent = make_agent(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_math(self):
        self.assertEqual(self.agent.ask("what is 2*(3+4)"), "14")
        self.assertEqual(self.agent.ask("7 / 2"), "3.5")

    def test_calc_rejects_code(self):
        self.assertTrue(self.agent.tools.run("calc", "__import__('os')").startswith("error"))
        self.assertTrue(calc("2^3") == "8")

    def test_remember_and_recall(self):
        self.agent.ask("remember my favorite game is GTA")
        self.assertIn("GTA", self.agent.ask("what do you know about favorite game"))

    def test_memory_persists(self):
        self.agent.ask("remember the sky is blue")
        again = make_agent_from_existing(self._tmp.name)
        self.assertIn("sky is blue", again.ask("recall sky"))

    def test_read_file_inside_workspace_only(self):
        self.assertEqual(self.agent.ask("read a.txt"), "file contents")
        self.assertIn("error", self.agent.ask("read ../secret.txt"))

    def test_fix_is_learned(self):
        self.assertIn("don't know", self.agent.ask("who made you?"))
        self.agent.rate("bad", correction="You made me, Kero.")
        self.assertEqual(self.agent.ask("Who made you?"), "You made me, Kero.")


def make_agent_from_existing(tmp):
    tmp = Path(tmp)
    memory = Memory(tmp / "memory.jsonl")
    journal = Journal(tmp / "data")
    return Agent(RuleBrain(), memory, build_default_tools(memory, tmp / "workspace"), journal)


if __name__ == "__main__":
    unittest.main()
