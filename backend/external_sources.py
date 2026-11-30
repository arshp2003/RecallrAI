"""External web sources the agent may consult, described in one table.

Why a table: the agent exposes ONE tool, `search_external(query, source)`. The
`source` argument the model chooses from, and the text that lets it choose, are
both generated from SOURCES below. Adding a platform is one row plus one fetch
function; nothing in the graph changes.

Two fields are load-bearing:

  use_for    is not a comment. It is copied into the tool description, so it is
             prompt text and directly changes which source the model picks.
  env_vars   names the variables a row needs. The secret itself never appears
             here, so this file is safe to commit. A row whose variables are
             unset is not offered to the model at all - it is better to present
             two working sources than three where one always fails.

Every fetch function returns the same shape: a list of dicts with title, url,
snippet, published. Formatting the results therefore exists once, in the tool,
however many platforms are added.
"""

import base64
import html
import os
import re
import time
import xml.etree.ElementTree as ET

import requests

MAX_RESULTS = 3
SNIPPET_CHARS = 300
TIMEOUT = 12

# Wikipedia and Reddit both reject the default python-requests identity, so a
# real User-Agent is not optional polish here - without it Wikipedia answers 403.
USER_AGENT = "langchain-ai-assistant/1.0 (local research agent)"


class SourceError(Exception):
    """A source could not answer. The message is written to be relayed to the
    user by the model, so it should name the reason, not the stack."""


def _strip_tags(text):
    return re.sub(r"<[^>]+>", " ", text or "")


def _snippet(text):
    """Trim markup and clamp length. One search result must not flood the prompt
    the way five full articles would."""
    text = re.sub(r"\s+", " ", html.unescape(_strip_tags(text))).strip()
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0]


def _wikipedia(query):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": MAX_RESULTS,
            "srprop": "snippet",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    hits = response.json().get("query", {}).get("search", [])
    return [
        {
            "title": hit["title"],
            "url": "https://en.wikipedia.org/wiki/" + hit["title"].replace(" ", "_"),
            "snippet": _snippet(hit.get("snippet", "")),
            "published": "",
        }
        for hit in hits
    ]


def _medium(query):
    """Medium has no search endpoint. api.medium.com/v1/search answers 200 with
    the website's HTML, and the authenticated API only exposes the caller's own
    posts. What does exist is a per-tag feed, /feed/tag/<slug>, holding that
    tag's recent articles.

    So the query is read as a tag and then filtered against those posts. This
    can answer "what is being written about X" and cannot answer "find the post
    that mentions Y" - which is why the row's use_for says so.
    """
    tag = re.sub(r"[^a-z0-9+.-]", "-", query.strip().lower()).strip("-")
    if not tag:
        raise SourceError("the question contained no usable tag words")

    response = requests.get(
        f"https://medium.com/feed/tag/{tag}",
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    if response.status_code == 404:
        raise SourceError(f"Medium has no tag {tag!r}")
    response.raise_for_status()

    items = ET.fromstring(response.content).findall("./channel/item")
    if not items:
        raise SourceError(f"Medium tag {tag!r} has no recent posts")

    words = [w for w in re.split(r"\W+", query.lower()) if len(w) > 2]

    def mentions(item):
        text = (
            (item.findtext("title") or "")
            + " "
            + _strip_tags(item.findtext("description") or "")
        ).lower()
        return any(word in text for word in words)

    picked = [item for item in items if mentions(item)][:MAX_RESULTS]
    if not picked:
        raise SourceError(
            f"none of the {len(items)} recent Medium posts tagged {tag!r} "
            "mention the question"
        )

    return [
        {
            "title": (item.findtext("title") or "").strip(),
            "url": (item.findtext("link") or "").strip(),
            "snippet": _snippet(item.findtext("description") or ""),
            "published": (item.findtext("pubDate") or "").strip(),
        }
        for item in picked
    ]


_token = {"value": "", "expires_at": 0.0}


def _reddit_access_token():
    """App-only OAuth credentials. Cached because Reddit issues hour-long tokens
    and the search path would otherwise pay two round trips per question."""
    now = time.time()
    if _token["value"] and _token["expires_at"] > now + 60:
        return _token["value"]

    creds = base64.b64encode(
        f"{os.environ['REDDIT_CLIENT_ID']}:{os.environ['REDDIT_CLIENT_SECRET']}".encode()
    ).decode()
    response = requests.post(
        "https://www.reddit.com/api/v1/access_token",
        data={"grant_type": "client_credentials"},
        headers={"User-Agent": USER_AGENT, "Authorization": f"Basic {creds}"},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise SourceError(
            f"Reddit rejected the app credentials (HTTP {response.status_code})"
        )

    body = response.json()
    _token["value"] = body["access_token"]
    _token["expires_at"] = now + int(body.get("expires_in", 3600))
    return _token["value"]


def _reddit(query):
    response = requests.get(
        "https://oauth.reddit.com/search",
        params={"q": query, "limit": MAX_RESULTS, "sort": "relevance"},
        headers={
            "User-Agent": USER_AGENT,
            "Authorization": "Bearer " + _reddit_access_token(),
        },
        timeout=TIMEOUT,
    )
    if response.status_code in (401, 403):
        raise SourceError(
            f"Reddit refused the authenticated search (HTTP {response.status_code}). "
            "Reddit also blocks some hosting and datacenter addresses, so valid "
            "credentials are not always enough"
        )
    response.raise_for_status()

    children = response.json().get("data", {}).get("children", [])
    posts = [child.get("data", {}) for child in children]
    return [
        {
            "title": post["title"],
            "url": "https://www.reddit.com" + post.get("permalink", ""),
            "snippet": _snippet(post.get("selftext") or post.get("url") or ""),
            "published": time.strftime(
                "%Y-%m-%d", time.gmtime(post.get("created_utc", 0))
            ),
        }
        for post in posts
        if post.get("title")
    ][:MAX_RESULTS]


SOURCES = [
    {
        "name": "wikipedia",
        "use_for": "established facts: people, places, concepts, definitions, history",
        "fetch": _wikipedia,
    },
    {
        "name": "medium",
        "use_for": "recent articles filed under a topic tag, e.g. a technology or framework name",
        "fetch": _medium,
    },
    {
        "name": "reddit",
        "use_for": "first-hand opinions, complaints and discussion from practitioners",
        "env_vars": ["REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET"],
        "fetch": _reddit,
    },
]


def available_sources():
    """Rows usable right now. Called at import by the tool, so adding a key to
    .env only takes effect after a restart."""
    return [row for row in SOURCES if all(os.getenv(v) for v in row.get("env_vars", []))]


def search(name, query):
    """Run one row and return normalised results, or raise SourceError."""
    row = next((source for source in SOURCES if source["name"] == name), None)
    if row is None:
        raise SourceError(f"{name!r} is not a known source")
    if not all(os.getenv(var) for var in row.get("env_vars", [])):
        raise SourceError(f"{name} is not configured on this server")

    try:
        return row["fetch"](query)
    except SourceError:
        raise
    except requests.exceptions.RequestException as exc:
        raise SourceError(f"the network call to {name} failed: {exc}") from exc
