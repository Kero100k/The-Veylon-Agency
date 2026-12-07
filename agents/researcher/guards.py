"""Rules the researcher follows in code, because a small model can't be trusted to follow them itself.

1. A search always runs first and the best-matching result is read, so every answer starts from real text.
2. Afterwards, any link the model made up is removed, and the Sources line is rebuilt from pages
   the agent actually saw or read.
"""
import re

from core.agent import TOOL_RE

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},]+")
MARKER = "[unverified link removed]"


def clean_url(url: str) -> str:
    return url.strip().strip("\"'<>").rstrip(".,;:!?")


def urls_in(text: str) -> list:
    return [clean_url(u) for u in URL_RE.findall(text)]


def tool_activity(trace) -> list:
    """[(tool, argument, result)] for every tool call in a conversation, in order."""
    calls = [(n, a) for m in trace if m["role"] == "assistant" for n, a in TOOL_RE.findall(m["content"])]
    results = [m["content"].partition(": ")[2] for m in trace if m["role"] == "tool"]
    return [(n, a, r) for (n, a), r in zip(calls, results)]


def seen_urls(trace) -> set:
    """Every URL that really showed up in a tool result, or that the agent successfully fetched."""
    seen = set()
    for name, arg, result in tool_activity(trace):
        seen.update(urls_in(result))
        if name == "fetch" and not result.startswith("error"):
            seen.add(clean_url(arg))
    return seen


def read_urls(trace) -> list:
    """Pages the agent actually read (a fetch that worked, or a Wikipedia summary)."""
    out = []
    for name, arg, result in tool_activity(trace):
        if name == "fetch" and not result.startswith("error") and not result.startswith("The page had no"):
            out.append(clean_url(arg))
        elif name == "wiki" and not result.startswith(("error", "No Wikipedia")):
            out += urls_in(result.splitlines()[0])
    return list(dict.fromkeys(out))


def search_urls(trace) -> list:
    out = []
    for name, arg, result in tool_activity(trace):
        if name == "search" and not result.startswith("error"):
            out += urls_in(result)
    return list(dict.fromkeys(out))


_LEAD = re.compile(r"^\s*(?:what|who|whom|which|when|where)\b(?:\s+(?:is|are|was|were|did|does|do|has|have|had))?"
                   r"(?:\s+(?:the|a|an))?\s+", re.I)


def search_query(question: str) -> str:
    """'What is the capital of Australia?' -> 'capital of Australia' (search engines, and Wikipedia
    search in particular, do better without the question words)."""
    q = question.strip().rstrip("?!. ").strip()
    cleaned = _LEAD.sub("", q, count=1).strip()
    return cleaned if len(cleaned.split()) >= 2 else q


_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "is", "are", "was", "were", "be", "who",
         "whom", "what", "which", "when", "where", "how", "did", "does", "do", "has", "have", "had", "through",
         "from", "by", "for", "with", "as", "it", "its", "this", "that"}
RESULT_RE = re.compile(r"^\d+\. (.*?) - (https?://\S+)\n[ \t]*(.*)$", re.M)


def _words(text: str) -> set:
    return {w for w in re.findall(r"[\w']+", text.lower()) if w not in _STOP and (len(w) > 1 or w.isdigit())}


def parse_results(search_output: str) -> list:
    """[(title, url, snippet)] from the search tool's numbered output."""
    return [(t, clean_url(u), s) for t, u, s in RESULT_RE.findall(search_output)]


def pick_result(question: str, results) -> str:
    """The URL of the result that best matches the question, or None.

    The top hit is often a page with a similar name (Cairo, Illinois; the Peace of Augsburg; a parody
    novel), and a small model trusts whatever page it is given. So prefer results whose TITLE uses the
    question's words and has few extra words, then use the snippet as a tie-breaker. Ties go to the top hit."""
    q = _words(question)
    best_url, best_score = None, None
    for title, url, snippet in results:
        t = _words(re.split(r"\s[-|\u2013\u2014]\s", title)[0])  # 'Canberra - Wikipedia' -> 'Canberra'
        score = 3 * len(t & q) - 2 * len(t - q) + len(_words(snippet) & q)
        if best_score is None or score > best_score:
            best_url, best_score = url, score
    return best_url


MAX_PAGE_TRIES = 3  # with the search, this fits inside the core's limit of 4 code-run steps


def _page_failed(result: str) -> bool:
    return result.startswith("error") or result.startswith("The page had no")


def opening_steps(user_text: str, trace):
    """Before the model answers: search, then read the best-matching result, trying the next best if a
    page can't be read. All in code, because a small model tends to say 'I will fetch that page' and
    then not do it, and to narrate a failed download instead of moving on."""
    activity = tool_activity(trace)
    if not activity:
        return ("search", search_query(user_text))
    name, _, results = activity[0]
    if name != "search" or results.startswith("error"):
        return None
    pages = activity[1:]
    if any(n != "fetch" for n, _, _ in pages):
        return None  # something else already happened: leave it to the model
    if pages and not _page_failed(pages[-1][2]):
        return None  # a page was read fine
    if len(pages) >= MAX_PAGE_TRIES:
        return None
    tried = {clean_url(a) for _, a, _ in pages}
    url = pick_result(user_text, [r for r in parse_results(results) if r[1] not in tried])
    return ("fetch", url) if url else None


def verify_sources(answer: str, trace) -> str:
    seen = seen_urls(trace)
    body = re.split(r"(?i)\*{0,2}\bsources?\b\*{0,2}\s*:", answer, maxsplit=1)[0]  # drop the model's own list

    def check(m):
        url = m.group(0)
        core = clean_url(url)
        return url if core in seen else MARKER + url[len(core):]

    body = URL_RE.sub(check, body).rstrip()
    read, found = read_urls(trace), search_urls(trace)
    if read:
        line = "Sources (pages read): " + ", ".join(read[:3])
    elif found:
        line = "Sources (search results only, no page was read): " + ", ".join(found[:3])
    else:
        line = "Sources: none found"
    return (body + "\n\n" if body else "") + line
