"""The agent loop: ask the brain, run any tool calls, repeat until it answers."""
import re

TOOL_RE = re.compile(r"<tool>(\w+)\((.*?)\)</tool>", re.DOTALL)


class Agent:
    def __init__(self, brain, memory, tools, journal, max_steps=4):
        self.brain, self.memory, self.tools, self.journal = brain, memory, tools, journal
        self.max_steps = max_steps
        self.history = []
        self.last_turn = None  # (prompt, response) for /good /bad /fix

    def ask(self, user_text: str) -> str:
        # 1. Something you already corrected wins over the brain.
        corrected = self.journal.find_correction(user_text)
        if corrected:
            return self._finish(user_text, corrected)

        # 2. Normal path: brain <-> tools loop.
        self.history.append({"role": "user", "content": user_text})
        relevant = self.memory.search(user_text)
        for _ in range(self.max_steps):
            output = self.brain.respond(self.history, relevant)
            calls = TOOL_RE.findall(output)
            if not calls:
                return self._finish(user_text, output)
            self.history.append({"role": "assistant", "content": output})
            for name, arg in calls:
                result = self.tools.run(name, arg)
                self.history.append({"role": "tool", "content": f"{name}: {result}"})
        return self._finish(user_text, "I got stuck in a tool loop. That's a bug to fix.")

    def _finish(self, prompt, response):
        self.history.append({"role": "assistant", "content": response})
        self.journal.log_turn(prompt, response)
        self.last_turn = (prompt, response)
        return response

    def rate(self, rating: str, correction: str = None) -> str:
        if not self.last_turn:
            return "Nothing to rate yet."
        prompt, response = self.last_turn
        self.journal.log_feedback(prompt, response, rating, correction)
        return "Saved. I'll use your correction next time." if correction else "Saved."
