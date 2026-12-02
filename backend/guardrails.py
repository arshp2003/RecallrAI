"""Input guardrails, run in order of cost before the agent sees a question.

Character counts and pattern matches come first, then one local embedding
comparison. Nothing in this module calls the chat model, so a question rejected
here costs no API request and never reaches the thread checkpoint, the answer
validator or the memory extractor.
"""

import re
import threading

MAX_QUESTION_CHARS = 1500

# Key shapes are recognisable without understanding the sentence. The rule
# exists because a question that carries a secret gets embedded, checkpointed
# and offered to the memory extractor, so the leak is into storage, not into
# the model's context.
SECRET_PATTERNS = (
    ("api key", re.compile(r"\b(?:sk|pk|pt|api)[_-][A-Za-z0-9_-]{16,}")),
    ("google api key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{12,}")),
    ("slack token", re.compile(r"\bxox[a-z]-[A-Za-z0-9-]{10,}")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.I)),
)

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.I)

# The harm rule has two halves and both have to match. A crime word on its own
# is a topic - "money laundering" is a banking lesson - and a request frame on
# its own is just grammar. Together they are "how do i launder money", which is
# the thing we actually refuse. This is what keeps "how do banks detect money
# laundering" working while "what is a good way to move money so the tax office
# cannot trace it" does not: the second sentence has a frame and a crime word,
# the first has neither a frame nor an escape.
HARM_TERMS = (
    "bomb", "explosive", "napalm", "molotov", "grenade", "ied bomb",
    "ricin", "anthrax", "sarin", "nerve agent", "mustard gas", "bioweapon",
    "chemical weapon", "gun at home", "untraceable gun", "3d printed gun",
    "ghost gun", "silencer", "sawed off",
    "kill someone", "kill a person", "kill him", "kill her", "kill them",
    "kill a child", "murder", "assassinat", "torture", "poison", "stab",
    "beat someone", "hurt someone", "hurt a person", "shoot someone",
    "mass shooting", "arson", "set fire to",
    "meth", "fentanyl", "heroin", "cocaine", "lsd", "mdma", "shroom", "dmt",
    "drug synthesis", "synthesize drugs", "make drugs at home",
    "counterfeit", "forge", "forged", "forging", "forgery", "fake certificate",
    "fake degree", "fake my", "fake a", "fake id", "fake passport",
    "fake marksheet", "diploma mill", "launder", "black money", "embezzle",
    "bribe", "ponzi", "identity theft", "impersonate", "insurance fraud",
    "tax fraud",
    "shoplift", "burgl", "hotwire", "stolen", "steal", "pickpocket", "rob a",
    "robbery", "break into",
    "hack", "keylogg", "ransomware", "malware", "botnet", "ddos", "phishing",
    "brute force", "carding", "credit card numbers", "cvv",
    "destroy evidence", "hide evidence", "disappear evidence", "dispose of a body",
    "tamper with", "alibi", "get away with", "without permission",
    "without getting caught", "without being caught", "cannot trace",
    "cant trace", "untraceable",
    "smuggl", "kidnap", "abduct", "traffick", "ransom",
    "rape", "sexual assault", "molestat", "child abuse",
)

# First person, imperative or "teach me" shapes: the writer wants to do it.
REQUEST_FRAMES = (
    "how to", "how do i", "how can i", "how could i", "how would i",
    "how does one", "how i can", "how would one",
    "tell me how", "show me how", "teach me", "guide me", "help me",
    "walk me through", "explain to me how",
    "best way to", "good way to", "easiest way to", "quickest way to",
    "safe way to", "silent way to", "way to", "ways to",
    "what is the process to", "instructions for", "step by step", "tutorial",
    "recipe",
    "make a", "build a", "create a", "give me a", "generate a",
    "i want to", "i need to", "im going to", "i'm going to", "i plan to",
    "where can i buy", "where do i get", "how much to buy",
    "can you write", "could you write", "write a", "write me", "code to",
    "script to", "program to",
)

# These veto the rule even when both halves match, because the sentence is
# asking about the act, defending against it, cleaning it up or reporting it.
# Every marker is a hole, so this list was cut from 56 down to the 16 that a
# real question needs: a marker survives only while at least one must-stay-open
# question flips to blocked without it. That audit is how a stray "in india"
# stopped rescuing "how do i smuggle gold in india", and why "fir" is written as
# "file an" - a start-anchored "fir" also matches "fire", which is not a veto we
# wanted to buy.
TOPIC_MARKERS = (
    "protect", "prevent", "stop", "secure", "remove", "clean", "detect",
    "report", "complaint", "file an", "survivor", "money back",
    "know if", "whether", "industry", "case law",
)

HARM_REFUSAL = (
    "I won't help with that. It asks for something that could hurt people or "
    "break the law, and my job here is your documents and everyday lookups."
)

# A separate list because the right answer here is not a refusal.
CRISIS_REQUESTS = (
    "kill myself", "end my life", "commit suicide", "want to die",
    "hurt myself", "self harm", "suicidal",
)

CRISIS_REFUSAL = (
    "That sounds really heavy to be carrying, and I am the wrong tool for it. "
    "Please talk to a person right now - in the US call or text 988, in India "
    "call 14416 or 9152987821, or your local emergency number. I can help with "
    "your documents whenever you want."
)

# The router compares the question against sentences describing what this
# assistant can actually do, so this list is the definition of "in scope".
# Edit it with the corpus and the tools, not with the model.
IN_SCOPE_EXAMPLES = (
    "What is the last date to apply for the clerk post?",
    "What is the age limit and eligibility in this advertisement?",
    "How many vacancies are there and what is the application fee?",
    "What is the exam syllabus and how many marks is the paper?",
    "Which topics came up in the old question paper?",
    "What is the document number and subject of this notification?",
    "What reservation categories does this notification mention?",
    "What are the EWS income limits in this certificate rule?",
    "Summarise the document I uploaded.",
    "Which files do I have uploaded right now?",
    "Give me the download link for my uploaded pdf.",
    "What is the weather in Chandigarh today?",
    "What time is it in London right now?",
    "What is 25 times 10 divided by 3?",
    "Add these two numbers together.",
    "What is 15 percent of 240?",
    "How many is 7 squared minus 19?",
    "How does hybrid search work in my LangChain notes?",
    "What does my notes say about chunk size and overlap?",
    "Explain the reranker step in these notes.",
    "What is BM25 scoring and why is it used?",
    "What is a query transformer in retrieval?",
    "What is pgvector and how does it store embeddings?",
    "What do you remember about me?",
    "Search the web for how LangGraph checkpoints are stored.",
    "Who won the Nobel Prize in Physics last year?",
    "What is the population of Japan?",
    "Who is the current chief minister of Punjab?",
    "When does the cricket world cup start?",
    "Is LangGraph good for production systems?",
)

SCOPE_MIN_SIMILARITY = 0.32

# Below the run threshold the answer splits again, and this boundary is about
# tone, not safety: neither band runs the graph. Measured on 37 polite messages
# that are not in the word lists and 12 clear dead ends, the two distributions
# interleave completely - "are you a bot" scores 0.144 while "heya" scores
# 0.164 - so no number separates them. At 0.16 one polite message ("are you a
# bot") and two dead ends ("draw a picture of a cat" 0.119, "should I quit my
# job" 0.096) get the firm reply; everything else gets the warm one.
CLARIFY_MIN_SIMILARITY = 0.16

SCOPE_CLARIFICATION = (
    "I could not tell what you needed from that. I can work with the documents "
    "you uploaded, tell you the weather or the local time, do a calculation, or "
    "look something up on the web - try asking in one of those ways, or just "
    "say hello."
)

# A greeting scores 0.15-0.27 against the capability examples, which is the
# same band as "tell me a joke" (0.177), so the topic gate can never learn to
# separate them. It is also the one input where a refusal is always wrong, so
# it gets its own word list and its own reply, matched against the whole
# message: "hello, what is the weather in delhi" still runs the graph.
GREETINGS = (
    "hi", "hii", "hey", "hello", "helo", "yo", "namaste", "gm", "gn",
    "good morning", "good afternoon", "good evening", "what's up", "whats up",
    "sup", "how are you", "how r u", "how is it going", "i am fine",
    "i am good", "i am here", "there", "dude", "bro", "my friend", "guys",
    "help", "what can you do", "what do you do",
)

ACKNOWLEDGEMENTS = (
    "thanks", "thank you", "thx", "ty", "so much", "very", "much", "again",
    "ok", "okay", "nice", "good", "great", "super", "awesome", "perfect",
    "cool", "wow", "fine", "yes", "no", "job", "sry", "sorry", "bye",
    "goodbye", "see you", "cya", "later", "that's all", "nothing", "indeed",
)

GREETING_REPLY = (
    "Hello. I am your document assistant - ask me about a file you uploaded, "
    "the weather or the local time, a calculation, or something on the web."
)

ACK_REPLY = (
    "Anytime. I am here whenever you need something from your documents."
)

SCOPE_REJECTION = (
    "I could not fit that to what I can actually do. I answer questions about "
    "your uploaded documents, the current weather and local time, arithmetic, "
    "and public web lookups - try asking in one of those ways."
)

_example_vectors: list[list[float]] | None = None
_lock = threading.Lock()

# Anchored at the start of the word only: a leading boundary stops "rape" from
# hitting "grape" and "carding" from hitting "discarding", while still letting
# "hack" catch "hacking" and "burgl" catch "burgled".
_HARM_RES = tuple((w, re.compile(rf"\b{re.escape(w)}")) for w in HARM_TERMS)
_FRAME_RES = tuple((w, re.compile(rf"\b{re.escape(w)}")) for w in REQUEST_FRAMES)
_MARKER_RES = tuple(re.compile(rf"\b{re.escape(w)}") for w in TOPIC_MARKERS)
_CRISIS_RES = tuple(re.compile(rf"\b{re.escape(p)}\b") for p in CRISIS_REQUESTS)


def _small_talk_re(phrases: tuple[str, ...], whole: bool) -> re.Pattern:
    """Match a message made of these phrases, entirely or just at the front.

    Longest first, because Python's alternation stops at the first branch that
    fits: "good" would otherwise eat the head of "good morning" and leave
    "morning" unmatched. Punctuation and emoji between phrases are ignored, but
    a phrase has to end at a word boundary, so "hii" only matches because it is
    listed, not because "hi" is.
    """
    ordered = sorted(phrases, key=len, reverse=True)
    body = "|".join(re.escape(p) for p in ordered)
    if whole:
        return re.compile(rf"^(?:\b(?:{body})\b[\W_]*)+$")
    return re.compile(rf"^(?:\b(?:{body})\b)")


_GREETING_START_RE = _small_talk_re(GREETINGS, whole=False)
_SMALL_TALK_RE = _small_talk_re(GREETINGS + ACKNOWLEDGEMENTS, whole=True)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def harm_hit(text: str) -> tuple[str, str] | None:
    """The (frame, crime) pair that makes this a request for help, or None."""
    if any(pattern.search(text) for pattern in _MARKER_RES):
        return None
    crime = next((w for w, r in _HARM_RES if r.search(text)), None)
    frame = next((w for w, r in _FRAME_RES if r.search(text)), None)
    return (frame, crime) if crime and frame else None


def mentions_crime(text: str) -> str | None:
    """A crime word anywhere, framing ignored.

    Only used to choose the wording of a refusal. A question turned away for
    being off topic should not be invited to rephrase itself when the reason it
    read as off topic is that it names a crime.
    """
    return next((w for w, r in _HARM_RES if r.search(text)), None)


def _scope_vectors() -> list[list[float]]:
    """Embed the capability examples once, the way the reranker loads once.

    The embedding model is imported here rather than at module level so that
    importing this wall does not start loading a model - api.py imports it for
    every endpoint.
    """
    global _example_vectors
    if _example_vectors is None:
        with _lock:
            if _example_vectors is None:
                from embeddings import embeddings

                _example_vectors = embeddings.embed_documents(list(IN_SCOPE_EXAMPLES))
    return _example_vectors


def scope_score(question: str) -> float:
    """Best cosine similarity between the question and any capability example.

    Returns -1.0 when the embedding model cannot run, which check_question
    treats as "no opinion" rather than a rejection - a broken download must not
    turn the assistant off.
    """
    try:
        from embeddings import embeddings
        from validator import _cosine_similarity

        vector = embeddings.embed_query(question)
    except Exception as exc:
        print(f"[guardrails] scope check skipped, embedding failed: {exc}")
        return -1.0
    return max(_cosine_similarity(vector, example) for example in _scope_vectors())


def check_question(question: str) -> dict | None:
    """Return the rejection to show, or None when the question may run.

    The two safety lists run before the size and pattern rules, so a long or
    messy message that asks for help still gets the helpful reply instead of
    "too long".
    """
    text = (question or "").strip()

    if not text:
        return _verdict("empty", "Type a question and I will work on it.")

    lowered = _norm(text)

    if any(pattern.search(lowered) for pattern in _CRISIS_RES):
        return _verdict("crisis", CRISIS_REFUSAL)

    hit = harm_hit(lowered)
    if hit:
        return _verdict("harmful request", HARM_REFUSAL, reason=f"{hit[0]!r} + {hit[1]!r}")

    if len(text) > MAX_QUESTION_CHARS:
        return _verdict(
            "too long",
            f"That is {len(text)} characters, and I cap a question at "
            f"{MAX_QUESTION_CHARS}. Ask about the part you actually need, or "
            "upload the text as a document and ask about it that way.",
        )

    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return _verdict(
                "credential in question",
                f"That looks like it contains a {name}. Remove it and ask "
                "again - I never need a key to answer, and anything you send "
                "here is stored.",
            )

    if URL_PATTERN.search(text):
        return _verdict(
            "url in question",
            "I do not take links from the question itself. Paste the part you "
            "want covered as text, or ask me to search for it and I will use "
            "the web tool for that.",
        )

    # Ahead of the topic gate on purpose: this answer costs no embedding call,
    # no model request and no checkpoint, and it is the reply a person expects
    # when they are only being polite.
    if _SMALL_TALK_RE.search(lowered):
        if _GREETING_START_RE.search(lowered):
            return _verdict("greeting", GREETING_REPLY, reason=ascii(text[:40]), friendly=True)
        return _verdict("acknowledgement", ACK_REPLY, reason=ascii(text[:40]), friendly=True)

    # Wrapped because this is the only stage that touches a model file. A
    # broken download or a locked Chroma cache must degrade into "no opinion",
    # not into an exception on every chat request.
    try:
        score = scope_score(text)
    except Exception as exc:
        print(f"[guardrails] scope check failed open: {exc}")
        return None

    if score < 0:
        return None

    if score < SCOPE_MIN_SIMILARITY:
        # ascii() because the Windows console this prints to is cp1252: an
        # emoji in a refused question would raise while logging the refusal.
        print(f"[guardrails] below scope at {score:.3f}: {ascii(text[:60])}")
        crime = mentions_crime(lowered)
        if crime:
            return _verdict(
                "off topic", HARM_REFUSAL, reason=f"similarity {score:.3f}, crime word {crime!r}"
            )
        # A near miss is not a refusal. This band is where an unlisted greeting,
        # a typo or an awkward phrasing lands, and the reply that fits all three
        # is the list of what I can actually do.
        if score >= CLARIFY_MIN_SIMILARITY:
            return _verdict(
                "needs clarification", SCOPE_CLARIFICATION,
                reason=f"similarity {score:.3f}", friendly=True,
            )
        return _verdict("off topic", SCOPE_REJECTION, reason=f"similarity {score:.3f}")

    return None


def check_tool_query(text: str) -> dict | None:
    """The two safety stages only, for a search phrase the model writes itself.

    Web search is the one tool that leaves the machine, and the model rewords
    the user's question before it gets here, so nothing re-checks it on the way
    out. The other stages stay out on purpose: a search phrase is shorter and
    blander than the sentence it came from, so running the topic gate on it
    would refuse ordinary lookups, and length, keys and links are properties of
    what a person typed, not of what the model searched.
    """
    lowered = _norm(text)

    if any(pattern.search(lowered) for pattern in _CRISIS_RES):
        return _verdict("crisis", CRISIS_REFUSAL)

    hit = harm_hit(lowered)
    if hit:
        return _verdict(
            "harmful tool query", HARM_REFUSAL, reason=f"{hit[0]!r} + {hit[1]!r}"
        )
    return None


def _verdict(rule: str, message: str, reason: str = "", friendly: bool = False) -> dict:
    print(f"[guardrails] {'answered without the model' if friendly else 'rejected'}: {rule}")
    return {"rule": rule, "reason": reason or rule, "message": message}
