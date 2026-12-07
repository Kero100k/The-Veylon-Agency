"""The agent loop: ask the brain, run any tool calls, repeat until it answers."""
import re

MAX_OPENING_CALLS = 4  # safety limit on the code-run steps before the model answers
MAX_FORMAT_RETRIES = 2  # how often the model may be asked to fix a broken tool call
TOOL_RE = re.compile(r"<tool>(\w+)\((.*?)\)</tool>", re.DOTALL)
# Small models often get the format slightly wrong. These near-misses are accepted, but only for tools that exist:
LENIENT_RES = [
    re.compile(r"<tool>\s*(\w+)(?:[ \t]*:[ \t]*|[ \t]+)([^\n<]*?)\s*</tool>"),  # <tool>name arg</tool>, <tool>name: arg</tool>
    re.compile(r"<tool>\s*(\w+)\(([^\n<]*?)\s*</tool>"),                           # <tool>name(arg</tool>  (closing bracket forgotten)
]
FORMAT_REMINDER = ("That tool call was not in the right format, so nothing ran. Write exactly "
                   "<tool>name(argument)</tool>, with the argument inside brackets, using one of the available tools.")


def parse_calls(output: str, known=None) -> list:
    """[(tool, argument)] found in a model's output. `known` = tool names allowed for the lenient forms."""
    calls = TOOL_RE.findall(output)
    if calls or not known:
        return calls
    for rx in LENIENT_RES:
        found = [(n, a.strip().strip("\"'`")) for n, a in rx.findall(output) if n in known]
        if found:
            return found
    return []


class Agent:
    def __init__(self, brain, memory, tools, journal, max_steps=4, opening_calls=None, finalize=None):
        self.brain, self.memory, self.tools, self.journal = brain, memory, tools, journal
        self.max_steps = max_steps
        # Rules that run in code, so they don't depend on the model behaving:
        self.opening_calls = opening_calls  # fn(user_text, trace) -> (tool, arg) or None; run in code, one step at a time, BEFORE the model answers
        self.finalize = finalize            # fn(answer, trace) -> answer, checks or fixes the model's final answer
        self.last_raw = ""                  # the model's answer exactly as written, before finalize
        self.history = []
        self.last_turn = None  # (prompt, response) for /good /bad /fix
        self.last_trace = []
        self._turn_start = 0

    def ask(self, user_text: str) -> str:
        self._turn_start = len(self.history)
        self.history.append({"role": "user", "content": user_text})

        # 1. Something you already corrected wins over the brain.
        corrected = self.journal.find_correction(user_text)
        if corrected:
            return self._finish(user_text, corrected)

        # 2. Normal path: brain <-> tools loop.
        for _ in range(MAX_OPENING_CALLS if self.opening_calls else 0):
            step = self.opening_calls(user_text, self.history[self._turn_start:])
            if not step:
                break
            self._run_call(*step)
        relevant = self.memory.search(user_text)
        retry = []  # a broken tool call and our reminder: shown to the model, but never saved in the conversation
        for _ in range(self.max_steps):
            output = self.brain.respond(self.history + retry, relevant)
            calls = parse_calls(output, set(self.tools.names()))
            if not calls:
                if "<tool>" in output and len(retry) < 2 * MAX_FORMAT_RETRIES:
                    retry += [{"role": "assistant", "content": output}, {"role": "user", "content": FORMAT_REMINDER}]
                    continue
                self.last_raw = output
                if self.finalize:
                    output = self.finalize(output, self.history[self._turn_start:])
                return self._finish(user_text, output)
            retry = []
            self.history.append({"role": "assistant", "content": f"<tool>{calls[0][0]}({calls[0][1]})</tool>" if len(calls) == 1 else output})
            for name, arg in calls:
                result = self.tools.run(name, arg)
                self.history.append({"role": "tool", "content": f"{name}: {result}"})
        return self._finish(user_text, "I got stuck in a tool loop. That's a bug to fix.")

    def _run_call(self, name, arg):
        """Run a tool in code and record it exactly as if the model had asked for it."""
        self.history.append({"role": "assistant", "content": f"<tool>{name}({arg})</tool>"})
        self.history.append({"role": "tool", "content": f"{name}: {self.tools.run(name, arg)}"})

    def _finish(self, prompt, response):
        self.history.append({"role": "assistant", "content": response})
        self.last_trace = self.history[self._turn_start:]  # user, tool calls, results, final answer
        self.journal.log_turn(prompt, response, self.last_trace)
        self.last_turn = (prompt, response)
        return response

    def rate(self, rating: str, correction: str = None) -> str:
        if not self.last_turn:
            return "Nothing to rate yet."
        prompt, response = self.last_turn
        self.journal.log_feedback(prompt, response, rating, correction)
        return "Saved. I'll use your correction next time." if correction else "Saved."
