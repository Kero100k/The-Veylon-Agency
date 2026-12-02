"""The brain: turns conversation + memories into the agent's next output.

A brain is anything with `respond(history, memories) -> str`. The output is
either plain text (a final answer) or one or more tool calls written as:

    <tool>name(argument)</tool>

RuleBrain is the Phase 0 placeholder. In Phase 1 you will train your own
transformer and write ModelBrain with the SAME interface, so nothing else in
the agent has to change. That tool-call format is also what you'll fine-tune
the model to produce.
"""
import re

MATH_RE = re.compile(r"^[\d\s.+\-*/%()^x]+$")
HELP = ("Hi! I'm early in development. Right now I can: do math, tell the time, "
        "remember/recall facts, and read files from the workspace folder. "
        "Type /tools to see everything, or /fix <answer> to teach me.")


class RuleBrain:
    def respond(self, history, memories):
        last = history[-1]
        if last["role"] == "tool":
            return self._after_tool(last["content"])

        text = last["content"].strip()
        low = text.lower()

        if re.fullmatch(r"(hi|hello|hey)[!. ]*", low):
            return HELP
        if re.search(r"\b(time|date|day)\b", low) and low.startswith(("what", "tell")):
            return "<tool>time()</tool>"

        m = re.match(r"remember (?:that )?(.+)", text, re.I)
        if m:
            return f"<tool>remember({m.group(1).strip()})</tool>"

        m = re.match(r"(?:recall|what do you know about|do you remember)\s+(.+?)\??$", text, re.I)
        if m:
            return f"<tool>recall({m.group(1).strip()})</tool>"

        m = re.match(r"(?:calc|calculate|what is|what's|whats)?\s*(.+?)\??$", text, re.I)
        if m and MATH_RE.match(m.group(1)) and re.search(r"\d", m.group(1)):
            return f"<tool>calc({m.group(1).replace('x', '*')})</tool>"

        m = re.match(r"read (?:the )?(?:file )?(\S+)", text, re.I)
        if m:
            return f"<tool>read_file({m.group(1)})</tool>"

        if memories:
            return "I don't know how to answer that yet, but this might be related: " + memories[0]
        return "I don't know how to do that yet. Teach me with /fix <better answer>."

    @staticmethod
    def _after_tool(content: str) -> str:
        name, _, result = content.partition(": ")
        if name == "remember":
            return "Got it, I'll remember that." if result == "stored" else "I already knew that."
        if name == "recall":
            return result if result != "nothing found" else "I don't have anything about that yet."
        return result
