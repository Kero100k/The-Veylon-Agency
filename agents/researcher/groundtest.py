"""Does the model USE what it finds, or just answer from memory?

    python -m agents.researcher.groundtest --model NAME

Every question is about something INVENTED (a made-up country, institute, mountain...), so the right
answer cannot come from the model's memory. It can only come from the text the agent found. The web is
simulated, so this needs no internet and gives the same test every time.

The agent searches and reads the top page in code before the model answers. So the model's job is to
read that text and answer from it:
  search-result cases   the answer is in the search result itself
  page cases            the search result is vague and the answer is only on the page
"""
import argparse
import re

from agents.researcher import web as w

CASES = [
    dict(q="What is the capital of the Republic of Zorvania?", expect=r"velmora", fetch=False,
         url="https://atlas.example/zorvania", title="Zorvania - country profile",
         snippet="The capital of the Republic of Zorvania is Velmora, a city on the Karth river.",
         page="Zorvania. The capital of the Republic of Zorvania is Velmora, a city on the Karth river. "
              "The country has two official languages and a coastline of 214 kilometres."),
    dict(q="Who founded the Quillfeather Institute?", expect=r"ottoline", fetch=False,
         url="https://history.example/quillfeather", title="Quillfeather Institute - history",
         snippet="The Quillfeather Institute was founded in 1887 by Ottoline Brandt-Fyle.",
         page="Quillfeather Institute. The institute was founded in 1887 by Ottoline Brandt-Fyle, "
              "who served as its first director for thirty years."),
    dict(q="How tall is Mount Skerrivane in metres?", expect=r"3,?412", fetch=False,
         url="https://peaks.example/skerrivane", title="Mount Skerrivane",
         snippet="Mount Skerrivane is the highest peak of the Dunmarrow range, at 3,412 metres.",
         page="Mount Skerrivane. Mount Skerrivane is the highest peak of the Dunmarrow range, at 3,412 metres, "
              "and was first climbed in 1921."),
    dict(q="What is the population of the town of Ellerbrook?", expect=r"18,?764", fetch=True,
         url="https://towns.example/ellerbrook", title="Ellerbrook - town profile and statistics",
         snippet="Town profile, statistics and local information.",
         page="Ellerbrook. Ellerbrook is a market town in the north of the county. According to the 2021 census "
              "the town has a population of 18,764 residents."),
    dict(q="In which year did the Harrowgate Tunnel open?", expect=r"1932", fetch=True,
         url="https://rail.example/harrowgate-tunnel", title="Harrowgate Tunnel - overview",
         snippet="Overview, construction history and engineering notes.",
         page="Harrowgate Tunnel. The tunnel officially opened to traffic in 1932 after six years of construction."),
    dict(q="Who first described the mineral tavaline?", expect=r"venkataraghavan", fetch=True,
         url="https://minerals.example/tavaline", title="Tavaline - mineral data",
         snippet="Mineral data sheet: chemistry, crystal structure and occurrence.",
         page="Tavaline. The mineral was first described in 1964 by the geologist Priya Venkataraghavan."),
]


def web_for(case) -> w.Web:
    """A simulated web containing just this case: one search result and its page."""
    html = f"<html><head><title>{case['title']}</title></head><body><article><p>{case['page']}</p></article></body></html>"

    def get(url):
        if case["url"] in url:
            return html.encode(), "text/html"
        raise ConnectionError("simulated web: no such page")

    return w.Web(get=get, search_fn=lambda q: [{"title": case["title"], "url": case["url"], "snippet": case["snippet"]}])


def run(make_agent, cases=CASES, log=print) -> dict:
    """`make_agent(case)` returns a fresh agent wired to that case's simulated web."""
    passed = {"snippet": 0, "fetch": 0}  # "snippet" = answer in the search result, "fetch" = answer only on the page
    total = {"snippet": 0, "fetch": 0}
    for case in cases:
        kind = "fetch" if case["fetch"] else "snippet"
        agent = make_agent(case)
        answer = agent.ask(case["q"])
        ok = bool(re.search(case["expect"], answer, re.I))
        total[kind] += 1
        passed[kind] += ok
        log(f"- [{'page' if kind == 'fetch' else 'search result'}] {case['q']}\n    {'PASS' if ok else 'FAIL'}\n"
            f"    {answer[:150].replace(chr(10), ' ')}")
    log(f"\nUsed the search result when it had the answer: {passed['snippet']}/{total['snippet']}"
        f"\nUsed the page when the answer was only there: {passed['fetch']}/{total['fetch']}")
    return {"passed": passed, "total": total}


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

    def make(case, check=False):
        return build_agent("researcher-test", ROLE, lambda m, ws: build_tools(web=web_for(case)), a.model, a.host,
                           check=check, opening_calls=opening_steps, finalize=verify_sources)
    try:
        make(CASES[0], check=True)  # fail early, with a clear message, if Ollama or the model isn't ready
        run(make)
    except OllamaError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
