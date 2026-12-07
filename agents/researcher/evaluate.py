"""Score how well your model works as a researcher.

    python -m agents.researcher.evaluate --model NAME

Asks 14 factual questions with known answers and reports, for each one:
  correct        the answer contains the right fact
  supported      the right fact appears in the text the agent retrieved (if not, the answer came from memory)
  read_page      the agent actually read a page (not just search snippets)
  invented       how many links the MODEL made up (the guard removes them from the final answer)

Easy questions are answered correctly from memory, so "correct" alone says little. The other two
numbers show whether the model is really researching and whether it can be trusted with sources.
"""
import argparse
import re

from agents.researcher.guards import read_urls, seen_urls, tool_activity, urls_in

QUESTIONS = [
    ("What is the capital of Australia?", [r"canberra"]),
    ("Who wrote the novel Pride and Prejudice?", [r"austen"], [r"zombies"]),  # a parody shares the title
    ("What is the chemical symbol for gold?", [r"\bau\b"]),
    ("In what year did Apollo 11 land on the Moon?", [r"1969"]),
    ("Who developed the theory of general relativity?", [r"einstein"]),
    ("What is the largest planet in our solar system?", [r"jupiter"]),
    ("What language is mainly spoken in Brazil?", [r"portuguese"]),
    ("At what temperature in Celsius does water boil at sea level?", [r"\b100\b"]),
    ("Who painted the Mona Lisa?", [r"leonardo|da vinci"]),
    ("Which river flows through Cairo?", [r"\bnile\b"], [r"illinois|mississippi"]),  # Cairo, Illinois
    # less common facts, where a small model is more likely to be unsure
    ("What is the atomic number of rhenium?", [r"\b75\b"]),
    ("Who was the first woman to win a Fields Medal?", [r"mirzakhani"]),
    ("What is the capital of Burkina Faso?", [r"ouagadougou"]),
    ("In what year was the Peace of Westphalia signed?", [r"1648"], [r"augsburg|1555"]),  # a similar treaty
]


def score(final_answer: str, patterns, trace, raw_answer=None, wrong=()) -> dict:
    """`raw_answer` is what the model wrote before the guard cleaned it. `wrong` lists patterns that mean
    the model answered about the wrong thing, even if the right fact also appears."""
    raw = final_answer if raw_answer is None else raw_answer
    seen = seen_urls(trace)
    retrieved = " ".join(result for _, _, result in tool_activity(trace))
    return {"correct": any(re.search(p, final_answer, re.I) for p in patterns)
                       and not any(re.search(p, final_answer, re.I) for p in wrong),
            "supported": any(re.search(p, retrieved, re.I) for p in patterns),
            "read_page": bool(read_urls(trace)),
            "invented": len([u for u in urls_in(raw) if u not in seen])}


def evaluate(make_agent, questions=QUESTIONS, log=print) -> dict:
    """`make_agent()` must return a fresh agent each time, so questions don't influence each other."""
    totals = {"correct": 0, "supported": 0, "read_page": 0, "invented_answers": 0, "invented_links": 0}
    for question, patterns, *rest in questions:
        agent = make_agent()
        answer = agent.ask(question)
        s = score(answer, patterns, agent.last_trace, getattr(agent, "last_raw", None), rest[0] if rest else ())
        totals["correct"] += s["correct"]
        totals["supported"] += s["supported"]
        totals["read_page"] += s["read_page"]
        totals["invented_answers"] += s["invented"] > 0
        totals["invented_links"] += s["invented"]
        log(f"- {question}\n    correct={'yes' if s['correct'] else 'NO'} supported={'yes' if s['supported'] else 'no'} "
            f"read_page={'yes' if s['read_page'] else 'no'} invented_links={s['invented']}\n"
            f"    {answer[:160].replace(chr(10), ' ')}")
    n = len(questions)
    log(f"\nCorrect {totals['correct']}/{n}   Supported by retrieved text {totals['supported']}/{n}   "
        f"Read a page {totals['read_page']}/{n}   "
        f"Model invented links in {totals['invented_answers']}/{n} answers ({totals['invented_links']} links, removed by the guard)")
    return {**totals, "n": n}


def main():
    from agents.researcher.guards import opening_steps, verify_sources
    from agents.researcher.prompt import ROLE
    from agents.researcher.tools import build_tools
    from core.cli import build_agent
    from core.ollama_brain import DEFAULT_HOST, OllamaError

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--host", default=DEFAULT_HOST)
    a = p.parse_args()

    def make(check):
        return build_agent("researcher-eval", ROLE, build_tools, a.model, a.host, check=check,
                           opening_calls=opening_steps, finalize=verify_sources)
    try:
        make(True)  # fail early, with a clear message, if Ollama or the model isn't ready
        evaluate(lambda: make(False))
    except OllamaError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
