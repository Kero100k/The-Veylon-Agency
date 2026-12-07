"""Web access for the researcher: search, read a page, Wikipedia.

Uses only the standard library, except web search, which uses the optional `ddgs` package
(pip install ddgs) and falls back to Wikipedia's search when it isn't available.

Safety: pages are untrusted, and the model could be tricked into asking for an address on your own
network (router, local services). Every URL, and every redirect, must resolve to a public address.
"""
import html
import ipaddress
import json
import re
import socket
import urllib.parse
import urllib.request
from html.parser import HTMLParser

USER_AGENT = "Mozilla/5.0 (compatible; KeroResearcher/0.1)"
MAX_BYTES = 1_000_000
SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe"}
BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote"}
WIKI_API = "https://en.wikipedia.org/w/api.php"


class UnsafeURL(ValueError):
    pass


# ---------- safety ----------
def is_public_host(host: str, resolve=socket.getaddrinfo) -> bool:
    try:
        infos = resolve(host, None)
    except OSError:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            return False
        if not ip.is_global:  # loopback, private, link-local, reserved...
            return False
    return bool(infos)


def check_url(url: str, resolve=socket.getaddrinfo) -> str:
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeURL("only http and https web addresses are allowed")
    if not is_public_host(parts.hostname, resolve):
        raise UnsafeURL("blocked: that address is not a public website")
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, resolve):
        self.resolve = resolve

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl, self.resolve)  # a public page must not bounce us to a private one
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def default_get(url: str, timeout: float = 15, resolve=socket.getaddrinfo):
    """Download a URL. Returns (bytes, content_type)."""
    check_url(url, resolve)
    opener = urllib.request.build_opener(_SafeRedirect(resolve))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
    with opener.open(req, timeout=timeout) as r:
        return r.read(MAX_BYTES), r.headers.get("Content-Type", "")


# ---------- reading pages ----------
class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(page: str) -> str:
    """Readable text of a web page: no scripts, menus or footers, short menu-like lines dropped."""
    parser = _TextExtractor()
    parser.feed(page)
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    keep = [l for l in lines if len(l) >= 40 or (l and l[-1] in ".!?:")]
    title = " ".join(parser.title.split())
    return (title + "\n\n" if title else "") + "\n".join(keep)


def _decode(data: bytes, content_type: str) -> str:
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    try:
        return data.decode(m.group(1) if m else "utf-8", errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


# ---------- Wikipedia ----------
def _strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def wiki_search(get, query: str, limit: int = 5) -> list:
    url = WIKI_API + "?" + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"})
    data, _ = get(url)
    rows = json.loads(data.decode("utf-8")).get("query", {}).get("search", [])
    return [{"title": r["title"], "snippet": _strip_tags(r.get("snippet", "")),
             "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_"))}
            for r in rows]


def wiki_intro(get, title: str) -> str:
    url = WIKI_API + "?" + urllib.parse.urlencode(
        {"action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1, "redirects": 1,
         "titles": title, "format": "json"})
    data, _ = get(url)
    pages = json.loads(data.decode("utf-8")).get("query", {}).get("pages", {})
    return next(iter(pages.values()), {}).get("extract", "")


# ---------- web search ----------
def ddgs_search(query: str, max_results: int = 5) -> list:
    from ddgs import DDGS  # ImportError here means "not installed"; the caller handles it

    rows = DDGS().text(query, max_results=max_results)
    return [{"title": r.get("title", ""), "url": r.get("href") or r.get("url") or "", "snippet": r.get("body", "")}
            for r in rows]


class Web:
    """The three researcher tools. `get` and `search_fn` can be replaced in tests (no network needed)."""

    def __init__(self, get=default_get, search_fn=ddgs_search, max_chars: int = 3000):
        self.get, self.search_fn, self.max_chars = get, search_fn, max_chars

    def search(self, query: str) -> str:
        query = query.strip().strip("\"'")
        if not query:
            raise ValueError("empty search query")
        results, note = [], ""
        try:
            results = self.search_fn(query)
        except ImportError:
            note = "(web search needs 'pip install ddgs'; showing Wikipedia results instead)\n"
        except Exception as e:
            note = f"(web search failed: {type(e).__name__}; showing Wikipedia results instead)\n"
        if not results:
            results = wiki_search(self.get, query)
        if not results:
            return note + "No results found."
        return note + "\n".join(f"{i}. {r['title']} - {r['url']}\n   {r['snippet'][:200]}"
                                for i, r in enumerate(results, 1))

    def fetch(self, url: str) -> str:
        url = url.strip().strip("\"'<>")
        data, ctype = self.get(url)
        kind = (ctype or "").lower()
        if "html" in kind or not kind:
            text = html_to_text(_decode(data, ctype))
        elif kind.startswith("text/") or "json" in kind:
            text = _decode(data, ctype)
        else:
            raise ValueError(f"can't read this kind of file ({ctype})")
        if not text.strip():
            return "The page had no readable text."
        if len(text) > self.max_chars:
            return text[:self.max_chars] + f"\n[... page cut off after {self.max_chars} characters]"
        return text

    def wiki(self, topic: str) -> str:
        hits = wiki_search(self.get, topic.strip(), 1)
        if not hits:
            return "No Wikipedia article found."
        text = wiki_intro(self.get, hits[0]["title"])[:self.max_chars]
        return f"{hits[0]['title']} ({hits[0]['url']})\n{text}"
