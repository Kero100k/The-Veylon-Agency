import json
import re
import tempfile
import unittest
import urllib.request
from pathlib import Path

from agents.researcher import web as w
from agents.researcher import groundtest as gt
from agents.researcher import guards as g
from agents.researcher.evaluate import QUESTIONS, evaluate, score
from agents.researcher.guards import opening_steps, verify_sources
from agents.researcher.prompt import ROLE
from agents.researcher.tools import build_tools
from core.agent import Agent
from core.feedback import Journal
from core.memory import Memory
from core.ollama_brain import OllamaBrain
from tests.helpers import FakeOllama, fake_get_factory

PAGE = b"""<html><head><title>Canberra - Facts</title><style>.x{color:red}</style></head>
<body><nav>Home | About | Contact | Login | Sign up</nav>
<script>var secret = 'do not show';</script>
<article><h1>Canberra</h1>
<p>Canberra is the capital city of Australia, located in the Australian Capital Territory.</p>
<p>Short bit</p></article><footer>Copyright 2026 all rights reserved by nobody at all</footer></body></html>"""


def resolver(table):
    def resolve(host, port):
        if host not in table:
            raise OSError("no such host")
        return [(2, 1, 6, "", (table[host], 0))]
    return resolve


class SafetyTests(unittest.TestCase):
    def test_private_and_local_addresses_are_blocked(self):
        r = resolver({"good.example": "93.184.216.34", "lan": "192.168.1.1", "local": "127.0.0.1",
                      "meta": "169.254.169.254", "ten": "10.0.0.5", "v6": "::1"})
        self.assertTrue(w.is_public_host("good.example", r))
        for host in ["lan", "local", "meta", "ten", "v6", "unknown.example"]:
            self.assertFalse(w.is_public_host(host, r), host)

    def test_only_http_urls(self):
        r = resolver({"good.example": "93.184.216.34"})
        self.assertEqual(w.check_url("https://good.example/x", r), "https://good.example/x")
        for bad in ["file:///etc/passwd", "ftp://good.example/x", "javascript:alert(1)", "http:///nohost"]:
            with self.assertRaises(w.UnsafeURL):
                w.check_url(bad, r)
        with self.assertRaises(w.UnsafeURL):
            w.check_url("http://local/admin", resolver({"local": "127.0.0.1"}))

    def test_redirect_to_a_private_address_is_refused(self):
        r = resolver({"good.example": "93.184.216.34", "evil-redirect.example": "10.0.0.1"})
        handler = w._SafeRedirect(r)
        req = urllib.request.Request("https://good.example/")
        with self.assertRaises(w.UnsafeURL):
            handler.redirect_request(req, None, 302, "Found", {}, "http://evil-redirect.example/")
        ok = handler.redirect_request(req, None, 302, "Found", {}, "https://good.example/other")
        self.assertEqual(ok.full_url, "https://good.example/other")


class RealDownloadPathTests(unittest.TestCase):
    def test_default_get_refuses_a_server_on_this_computer(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"secret local page")

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(w.UnsafeURL):
                w.default_get(f"http://127.0.0.1:{server.server_port}/")
            self.assertTrue(w.Web().fetch.__self__.get is w.default_get)  # the guard is on by default
            self.assertIn("error: blocked", build_tools().run("fetch", f"http://localhost:{server.server_port}/"))
        finally:
            server.shutdown()
            server.server_close()


class PageReadingTests(unittest.TestCase):
    def test_html_to_text_keeps_content_drops_noise(self):
        text = w.html_to_text(PAGE.decode())
        self.assertIn("Canberra - Facts", text)
        self.assertIn("capital city of Australia", text)
        for noise in ["do not show", "color:red", "Sign up", "Copyright 2026", "Short bit"]:
            self.assertNotIn(noise, text)

    def test_fetch_truncates_and_rejects_binary(self):
        get = fake_get_factory({"long": (b"<p>" + b"word " * 2000 + b".</p>", "text/html"),
                                "pic": (b"\x89PNG", "image/png"),
                                "empty": (b"<html><script>x</script></html>", "text/html"),
                                "plain": (b"just text", "text/plain; charset=utf-8")})
        web = w.Web(get=get, max_chars=100)
        out = web.fetch("https://x/long")
        self.assertIn("cut off after 100", out)
        self.assertLess(len(out), 200)
        with self.assertRaises(ValueError):
            web.fetch("https://x/pic")
        self.assertEqual(web.fetch("https://x/empty"), "The page had no readable text.")
        self.assertEqual(web.fetch('"https://x/plain"'), "just text")  # quotes around the URL are tolerated


class SearchTests(unittest.TestCase):
    WIKI = json.dumps({"query": {"search": [
        {"title": "Canberra", "snippet": 'The <span class="searchmatch">capital</span> of Australia &amp; more'}]}}).encode()

    def test_web_search_results_are_numbered(self):
        web = w.Web(get=fake_get_factory({}), search_fn=lambda q: [
            {"title": "T1", "url": "https://a.example/1", "snippet": "s1"}, {"title": "T2", "url": "https://b.example", "snippet": "s2"}])
        out = web.search('"capital of Australia"')
        self.assertTrue(out.startswith("1. T1 - https://a.example/1"))
        self.assertIn("2. T2", out)

    def test_falls_back_to_wikipedia_when_ddgs_missing_or_failing(self):
        get = fake_get_factory({"wikipedia.org": (self.WIKI, "application/json")})

        def missing(q):
            raise ImportError("no ddgs")

        def broken(q):
            raise RuntimeError("rate limited")

        out = w.Web(get=get, search_fn=missing).search("capital australia")
        self.assertIn("pip install ddgs", out)
        self.assertIn("Canberra - https://en.wikipedia.org/wiki/Canberra", out)
        self.assertIn("capital of Australia & more", out)  # tags and entities cleaned
        self.assertIn("RuntimeError", w.Web(get=get, search_fn=broken).search("x"))

    def test_empty_query_and_no_results(self):
        web = w.Web(get=fake_get_factory({"wikipedia.org": (json.dumps({"query": {"search": []}}).encode(), "")}),
                    search_fn=lambda q: [])
        self.assertEqual(web.search("zzzz"), "No results found.")
        with self.assertRaises(ValueError):
            web.search("   ")

    def test_wiki_tool(self):
        search = json.dumps({"query": {"search": [{"title": "Nile", "snippet": ""}]}}).encode()
        intro = json.dumps({"query": {"pages": {"1": {"extract": "The Nile is a river in Africa."}}}}).encode()

        def get(url):
            return (intro if "prop=extracts" in url else search), "application/json"
        out = w.Web(get=get).wiki("nile river")
        self.assertIn("Nile (https://en.wikipedia.org/wiki/Nile)", out)
        self.assertIn("river in Africa", out)


def make_researcher(tmp, fake, get, search_fn):
    web = w.Web(get=get, search_fn=search_fn)
    tools = build_tools(web=web)
    brain = OllamaBrain("fake", fake.host, tools.describe(), role=ROLE)
    return Agent(brain, Memory(Path(tmp) / "m.jsonl"), tools, Journal(Path(tmp) / "j"), max_steps=6,
                 opening_calls=opening_steps, finalize=verify_sources)


GOOD_RESULT = [{"title": "Canberra", "url": "https://example.org/canberra", "snippet": "capital of Australia"}]


class ResearcherEndToEndTests(unittest.TestCase):
    def test_model_that_skips_tools_and_invents_a_source_is_corrected_in_code(self):
        """This is what llama3.2:3b really did: it answered from memory and made up its sources."""
        fake = FakeOllama(lambda msgs: "The capital is Canberra. Sources: https://made-up-geography.example/canberra")
        get = fake_get_factory({"example.org/canberra": (PAGE, "text/html")})
        try:
            with tempfile.TemporaryDirectory() as d:
                agent = make_researcher(d, fake, get, lambda q: GOOD_RESULT)
                answer = agent.ask("What is the capital of Australia?")
                self.assertIn("Canberra", answer)
                self.assertNotIn("made-up-geography", answer)  # invented link is gone
                self.assertIn("Sources (pages read): https://example.org/canberra", answer)
                self.assertIn("made-up-geography", agent.last_raw)  # but we still know the model wrote it
                roles = [m["role"] for m in agent.last_trace]
                self.assertEqual(roles, ["user", "assistant", "tool", "assistant", "tool", "assistant"])
                self.assertEqual(agent.last_trace[1]["content"], "<tool>search(capital of Australia)</tool>")  # both steps ran in code,
                self.assertEqual(agent.last_trace[3]["content"], "<tool>fetch(https://example.org/canberra)</tool>")  # before the model spoke
                first_request = fake.requests[0]["messages"]
                self.assertTrue(first_request[-1]["content"].startswith("Tool result: fetch:"))  # model saw the page text
                self.assertIn("capital city of Australia", first_request[-1]["content"])
        finally:
            fake.close()

    def test_when_the_page_cannot_be_read_sources_say_search_results_only(self):
        fake = FakeOllama(lambda msgs: "Canberra, based on the search result.")
        get = fake_get_factory({})  # every page download fails
        try:
            with tempfile.TemporaryDirectory() as d:
                agent = make_researcher(d, fake, get, lambda q: GOOD_RESULT)
                answer = agent.ask("What is the capital of Australia?")
                self.assertEqual(answer, "Canberra, based on the search result.\n\n"
                                         "Sources (search results only, no page was read): https://example.org/canberra")
                self.assertTrue(agent.last_trace[4]["content"].startswith("fetch: error"))  # the failure is visible, not hidden
        finally:
            fake.close()

    def test_the_model_can_still_fetch_more_pages_itself(self):
        def reply(messages):
            results = [m for m in messages if m["content"].startswith("Tool result")]
            if len(results) == 2:  # search and top page were done in code; the model asks for one more page
                return "<tool>fetch(https://other.example/more)</tool>"
            return "Canberra.\n\nSources: https://made-up.example"

        fake = FakeOllama(reply)
        get = fake_get_factory({"example.org/canberra": (PAGE, "text/html"), "other.example/more": (PAGE, "text/html")})
        try:
            with tempfile.TemporaryDirectory() as d:
                agent = make_researcher(d, fake, get, lambda q: GOOD_RESULT)
                answer = agent.ask("What is the capital of Australia?")
                self.assertEqual(answer, "Canberra.\n\nSources (pages read): https://example.org/canberra, https://other.example/more")
                system = fake.requests[0]["messages"][0]["content"]
                self.assertIn("research assistant", system)
                for tool in ("search", "fetch", "wiki"):
                    self.assertIn(tool + ":", system)
                system = fake.requests[0]["messages"][0]["content"]
                self.assertIn("research assistant", system)
                for tool in ("search", "fetch", "wiki"):
                    self.assertIn(tool + ":", system)
        finally:
            fake.close()

    def test_researcher_has_only_read_only_tools(self):
        self.assertEqual(sorted(build_tools(web=w.Web()).names()), ["fetch", "search", "wiki"])


class GuardTests(unittest.TestCase):
    def trace(self, *steps):
        """steps: (tool, arg, result) -> a conversation trace."""
        t = [{"role": "user", "content": "q"}]
        for name, arg, result in steps:
            t += [{"role": "assistant", "content": f"<tool>{name}({arg})</tool>"},
                  {"role": "tool", "content": f"{name}: {result}"}]
        return t

    def test_activity_and_url_helpers(self):
        t = self.trace(("search", "x", "1. A - https://a.example/1\n   s"), ("fetch", "https://a.example/1", "page text"))
        self.assertEqual([(n, a) for n, a, _ in g.tool_activity(t)], [("search", "x"), ("fetch", "https://a.example/1")])
        self.assertEqual(g.seen_urls(t), {"https://a.example/1"})
        self.assertEqual(g.read_urls(t), ["https://a.example/1"])
        self.assertEqual(g.urls_in("see https://a.example/x), and https://b.example/y."), ["https://a.example/x", "https://b.example/y"])

    def test_failed_fetch_is_not_a_page_read(self):
        t = self.trace(("search", "x", "1. A - https://a.example/1"), ("fetch", "https://a.example/1", "error: blocked"))
        self.assertEqual(g.read_urls(t), [])
        t = self.trace(("fetch", "https://a.example/1", "The page had no readable text."))
        self.assertEqual(g.read_urls(t), [])

    def test_wiki_counts_as_reading(self):
        t = self.trace(("wiki", "nile", "Nile (https://en.wikipedia.org/wiki/Nile)\nThe Nile is a river."))
        self.assertEqual(g.read_urls(t), ["https://en.wikipedia.org/wiki/Nile"])

    def test_verify_sources_variants(self):
        searched = self.trace(("search", "x", "1. A - https://a.example/1\n   s"))
        out = g.verify_sources("It is X (see https://fake.example/z). Sources: https://fake.example/z", searched)
        self.assertEqual(out, "It is X (see [unverified link removed]).\n\n"
                              "Sources (search results only, no page was read): https://a.example/1")
        read = searched + self.trace(("fetch", "https://a.example/1", "text"))[1:]
        out = g.verify_sources("Answer with a real link https://a.example/1. **Sources:** 1. https://fake.example", read)
        self.assertEqual(out, "Answer with a real link https://a.example/1.\n\nSources (pages read): https://a.example/1")
        none = self.trace(("search", "x", "No results found."))
        self.assertEqual(g.verify_sources("I could not find it.", none), "I could not find it.\n\nSources: none found")

    def test_opening_steps_search_then_read_the_top_result_then_stop(self):
        user = [{"role": "user", "content": "q"}]
        self.assertEqual(g.opening_steps("  who is X?  ", user), ("search", "who is X"))  # too short to strip safely
        self.assertEqual(g.opening_steps("What is the capital of Australia?", user), ("search", "capital of Australia"))
        results = "1. Canberra - https://a.example/canberra\n   capital\n2. Other - https://b.example/other\n   x"
        after_search = self.trace(("search", "capital of Australia", results))
        self.assertEqual(g.opening_steps("q", after_search), ("fetch", "https://a.example/canberra"))  # the TOP result
        after_fetch = self.trace(("search", "x", results), ("fetch", "https://a.example/canberra", "page text"))
        self.assertIsNone(g.opening_steps("q", after_fetch))
        for dead_end in ("No results found.", "error: boom"):
            self.assertIsNone(g.opening_steps("q", self.trace(("search", "x", dead_end))))

    def test_opening_steps_try_the_next_best_result_when_a_page_fails(self):
        results = "1. A - https://a.example/1\n   s\n2. B - https://b.example/2\n   s\n3. C - https://c.example/3\n   s\n4. D - https://d.example/4\n   s"
        first_failed = self.trace(("search", "x", results), ("fetch", "https://a.example/1", "error: HTTP Error 403"))
        self.assertEqual(g.opening_steps("q", first_failed), ("fetch", "https://b.example/2"))   # never the same page twice
        empty_page = self.trace(("search", "x", results), ("fetch", "https://a.example/1", "The page had no readable text."))
        self.assertEqual(g.opening_steps("q", empty_page), ("fetch", "https://b.example/2"))
        two_failed = self.trace(("search", "x", results), ("fetch", "https://a.example/1", "error: x"),
                                ("fetch", "https://b.example/2", "error: y"))
        self.assertEqual(g.opening_steps("q", two_failed), ("fetch", "https://c.example/3"))
        three_failed = two_failed + self.trace(("fetch", "https://c.example/3", "error: z"))[1:]
        self.assertIsNone(g.opening_steps("q", three_failed))                                    # gives up after 3 tries
        only_one_result = self.trace(("search", "x", "1. A - https://a.example/1\n   s"), ("fetch", "https://a.example/1", "error: x"))
        self.assertIsNone(g.opening_steps("q", only_one_result))                                 # nothing left to try
        model_took_over = self.trace(("search", "x", results), ("wiki", "x", "No Wikipedia article found."))
        self.assertIsNone(g.opening_steps("q", model_took_over))

    def test_parse_results_reads_the_numbered_search_output(self):
        out = ("1. Canberra - Wikipedia - https://en.wikipedia.org/wiki/Canberra\n   capital city of Australia\n"
               "2. Other - https://b.example/x\n   second snippet")
        self.assertEqual(g.parse_results(out), [
            ("Canberra - Wikipedia", "https://en.wikipedia.org/wiki/Canberra", "capital city of Australia"),
            ("Other", "https://b.example/x", "second snippet")])
        self.assertEqual(g.parse_results("No results found."), [])

    def test_pick_result_avoids_the_pages_that_misled_the_model(self):
        """The three real mistakes llama3.2:3b made when it was handed whatever ranked first."""
        cases = [
            ("Who wrote the novel Pride and Prejudice?", "https://en.wikipedia.org/wiki/Pride_and_Prejudice", [
                ("Pride and Prejudice and Zombies - Wikipedia", "https://en.wikipedia.org/wiki/Pride_and_Prejudice_and_Zombies",
                 "Pride and Prejudice and Zombies is a 2009 parody novel by Seth Grahame-Smith"),
                ("Pride and Prejudice - Wikipedia", "https://en.wikipedia.org/wiki/Pride_and_Prejudice",
                 "Pride and Prejudice is a novel by Jane Austen, published in 1813")]),
            ("Which river flows through Cairo?", "https://en.wikipedia.org/wiki/Cairo", [
                ("Cairo, Illinois - Wikipedia", "https://en.wikipedia.org/wiki/Cairo,_Illinois",
                 "Cairo is a city in Illinois at the confluence of the Mississippi and Ohio rivers"),
                ("Cairo - Wikipedia", "https://en.wikipedia.org/wiki/Cairo", "Cairo is the capital of Egypt, on the Nile river"),
                ("Nile", "https://en.wikipedia.org/wiki/Nile", "The Nile is a river in Africa that flows through Egypt")]),
            ("In what year was the Peace of Westphalia signed?", "https://en.wikipedia.org/wiki/Peace_of_Westphalia", [
                ("Peace of Augsburg | History", "https://en.wikipedia.org/wiki/Peace_of_Augsburg",
                 "The Peace of Augsburg was a treaty signed in 1555"),
                ("Peace of Westphalia", "https://en.wikipedia.org/wiki/Peace_of_Westphalia",
                 "The Peace of Westphalia treaties were signed in 1648")]),
        ]
        for question, expected, results in cases:
            self.assertEqual(g.pick_result(question, results), expected, question)

    def test_pick_result_defaults_to_the_top_hit(self):
        results = [("Alpha", "https://a.example", "x"), ("Beta", "https://b.example", "y")]
        self.assertEqual(g.pick_result("q", results), "https://a.example")          # nothing to go on: keep the ranking
        self.assertEqual(g.pick_result("tell me about alpha beta", results), "https://a.example")  # a tie: keep the ranking
        self.assertIsNone(g.pick_result("anything", []))

    def test_search_query_cleaning(self):
        cases = {"Who wrote the novel Pride and Prejudice?": "wrote the novel Pride and Prejudice",
                 "Which river flows through Cairo?": "river flows through Cairo",
                 "How tall is Mount Skerrivane in metres?": "How tall is Mount Skerrivane in metres",
                 "In what year did Apollo 11 land on the Moon?": "In what year did Apollo 11 land on the Moon",
                 "Python asyncio tutorial": "Python asyncio tutorial", "what is rhenium": "what is rhenium"}  # one word left after stripping, so keep the original
        for question, expected in cases.items():
            self.assertEqual(g.search_query(question), expected, question)


class ReadsTheBestResultTests(unittest.TestCase):
    def test_the_page_read_in_code_is_the_best_match_not_the_first_hit(self):
        results = [{"title": "Peace of Augsburg", "url": "https://x.example/augsburg", "snippet": "treaty signed in 1555"},
                   {"title": "Peace of Westphalia", "url": "https://x.example/westphalia", "snippet": "treaties signed in 1648"}]
        fake = FakeOllama(lambda msgs: "It was signed in 1648.")
        get = fake_get_factory({"x.example/westphalia": (b"<p>The Peace of Westphalia was signed in 1648 ending the war.</p>", "text/html"),
                                "x.example/augsburg": (b"<p>The Peace of Augsburg was signed in 1555 in Germany today.</p>", "text/html")})
        try:
            with tempfile.TemporaryDirectory() as d:
                agent = make_researcher(d, fake, get, lambda q: results)
                answer = agent.ask("In what year was the Peace of Westphalia signed?")
                self.assertEqual(get.calls, ["https://x.example/westphalia"])  # the right page, not the first one
                self.assertTrue(answer.endswith("Sources (pages read): https://x.example/westphalia"))
        finally:
            fake.close()


class FallbackToTheNextResultTests(unittest.TestCase):
    def test_a_page_that_will_not_load_does_not_end_the_research(self):
        results = [{"title": "Boiling point of water", "url": "https://blocked.example/boiling", "snippet": "water boils"},
                   {"title": "Water", "url": "https://ok.example/water", "snippet": "about water"}]  # the first is the better match
        fake = FakeOllama(lambda msgs: "Water boils at 100 degrees Celsius.")
        get = fake_get_factory({"ok.example/water": (b"<p>Water boils at 100 degrees Celsius at sea level pressure.</p>", "text/html")})
        try:
            with tempfile.TemporaryDirectory() as d:
                agent = make_researcher(d, fake, get, lambda q: results)
                answer = agent.ask("What is the boiling point of water at sea level?")
                self.assertEqual(answer, "Water boils at 100 degrees Celsius.\n\nSources (pages read): https://ok.example/water")
                calls = [m["content"] for m in agent.last_trace if m["role"] == "assistant"][:3]
                self.assertEqual(calls[1:], ["<tool>fetch(https://blocked.example/boiling)</tool>", "<tool>fetch(https://ok.example/water)</tool>"])
                self.assertTrue(fake.requests[0]["messages"][-1]["content"].startswith("Tool result: fetch: Water boils"))  # the model saw the good page
        finally:
            fake.close()


class EvaluateTests(unittest.TestCase):
    def test_wrong_topic_patterns_make_an_answer_incorrect(self):
        ans = "Pride and Prejudice and Zombies was written by Seth Grahame-Smith, adapting Jane Austen's novel."
        self.assertTrue(score(ans, [r"austen"], [])["correct"])  # the old scoring accepted this
        self.assertFalse(score(ans, [r"austen"], [], wrong=[r"zombies"])["correct"])
        self.assertTrue(score("Jane Austen wrote it.", [r"austen"], [], wrong=[r"zombies"])["correct"])
        flagged = {q for q, _patterns, *rest in QUESTIONS if rest}
        self.assertEqual(len(flagged), 3)  # the three questions where a similar-named page misled the model

    def test_score(self):
        t = [{"role": "assistant", "content": "<tool>fetch(https://x.org/a)</tool>"}, {"role": "tool", "content": "fetch: text"}]
        s = score("It is Canberra.", [r"canberra"], t, raw_answer="Canberra https://x.org/a and https://fake.example/b")
        self.assertEqual(s, {"correct": True, "supported": False, "read_page": True, "invented": 1})
        t2 = [{"role": "assistant", "content": "<tool>search(x)</tool>"},
              {"role": "tool", "content": "search: 1. Canberra - https://x.org/c\n   the capital"}]
        self.assertTrue(score("It is Canberra.", [r"canberra"], t2)["supported"])  # the fact was in the results
        s = score("I think Sydney", [r"canberra"], [])
        self.assertEqual(s, {"correct": False, "supported": False, "read_page": False, "invented": 0})
        self.assertTrue(score("symbol Au", [r"\bau\b"], [])["correct"])
        self.assertFalse(score("because", [r"\bau\b"], [])["correct"])

    def test_evaluate_runs_every_question_with_a_fresh_agent(self):
        made = []

        class Stub:
            last_trace = [{"role": "assistant", "content": "<tool>fetch(https://x.org)</tool>"}, {"role": "tool", "content": "fetch: ok"}]
            last_raw = "answer https://made-up.example"

            def ask(self, q):
                made.append(q)
                return ("Canberra Austen Au 1969 Einstein Jupiter Portuguese 100 Leonardo Nile "
                        "75 Mirzakhani Ouagadougou 1648")
        result = evaluate(lambda: Stub(), log=lambda *_: None)
        self.assertEqual(len(made), len(QUESTIONS))
        self.assertEqual(result["n"], 14)
        self.assertEqual(result["correct"], 14)
        self.assertEqual(result["read_page"], 14)
        self.assertEqual(result["supported"], 0)  # the stub's tool result does not contain the facts
        self.assertEqual(result["invented_answers"], 14)


class GroundTestTests(unittest.TestCase):
    def test_cases_are_valid_and_cannot_be_answered_from_memory_or_vague_snippets(self):
        self.assertEqual(len(gt.CASES), 6)
        for c in gt.CASES:
            self.assertRegex(c["page"], re.compile(c["expect"], re.I), c["q"])      # the page has the fact
            self.assertNotRegex(c["q"], re.compile(c["expect"], re.I))              # the question doesn't leak it
            if c["fetch"]:
                self.assertNotRegex(c["snippet"], re.compile(c["expect"], re.I), c["q"])  # must open the page
            else:
                self.assertRegex(c["snippet"], re.compile(c["expect"], re.I), c["q"])     # answer is in the snippet

    def test_simulated_web_serves_only_its_own_case(self):
        case = gt.CASES[3]
        web = gt.web_for(case)
        self.assertIn("18,764", web.fetch(case["url"]))
        self.assertIn(case["url"], web.search("anything"))
        with self.assertRaises(ConnectionError):
            web.fetch("https://elsewhere.example/")

    def run_with(self, reply_fn):
        fake = FakeOllama(reply_fn)
        try:
            def make(case):
                tmp = tempfile.mkdtemp()
                tools = build_tools(web=gt.web_for(case))
                brain = OllamaBrain("fake", fake.host, tools.describe(), role=ROLE)
                return Agent(brain, Memory(Path(tmp) / "m.jsonl"), tools, Journal(Path(tmp) / "j"), max_steps=6,
                             opening_calls=opening_steps, finalize=verify_sources)
            return gt.run(make, log=lambda *_: None)
        finally:
            fake.close()

    def test_a_model_that_reads_what_it_was_given_passes_everything(self):
        def reader(messages):
            return "The page says: " + messages[-1]["content"].replace("Tool result: fetch: ", "")[:200]
        r = self.run_with(reader)
        self.assertEqual(r["passed"], {"snippet": 3, "fetch": 3})

    def test_a_model_that_gives_up_fails_everything(self):
        r = self.run_with(lambda messages: "I could not find a reliable answer.")
        self.assertEqual(r["passed"], {"snippet": 0, "fetch": 0})

    def test_a_model_that_answers_from_memory_fails_everything(self):
        r = self.run_with(lambda messages: "I believe the answer is 42.")
        self.assertEqual(r["passed"], {"snippet": 0, "fetch": 0})


if __name__ == "__main__":
    unittest.main()
