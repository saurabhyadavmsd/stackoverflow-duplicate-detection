"""Text preprocessing with NLTK: tokenizing, stop-word removal and stemming."""
import html
import re

from nltk.stem import PorterStemmer

_FALLBACK_STOPWORDS = set(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have having
    he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
    nor not now of off on once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you your yours yourself yourselves
    get got use using used want trying try way work works working need problem question""".split()
)


def _load_stopwords():
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english")) | _FALLBACK_STOPWORDS
    except LookupError:  # corpus not downloaded: python -m nltk.downloader stopwords
        return _FALLBACK_STOPWORDS


STOPWORDS = _load_stopwords()
_STEMMER = PorterStemmer()
_CODE_BLOCK = re.compile(r"<pre>.*?</pre>|<code>.*?</code>", re.S)
_TAG = re.compile(r"<[^>]+>")
# Keeps programming tokens such as c++, c#, .net, node.js, std::vector
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#._:-]*[a-z0-9+#]|[a-z0-9]")


def clean_html(text: str, keep_code: bool = False) -> str:
    """Strip HTML from a Stack Overflow post body; code blocks are dropped by default."""
    text = text or ""
    if not keep_code:
        text = _CODE_BLOCK.sub(" ", text)
    return html.unescape(_TAG.sub(" ", text))


def tokenize(text: str, stem: bool = True) -> list:
    tokens = [t for t in _TOKEN.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1]
    return [_STEMMER.stem(t) for t in tokens] if stem else tokens


def parse_tags(tags) -> list:
    """Accept '<python><list>', 'python|list', 'python list' or a list."""
    if isinstance(tags, (list, tuple, set)):
        return sorted({t.lower() for t in tags})
    tags = tags or ""
    if "<" in tags:
        return sorted({t.lower() for t in re.findall(r"<([^>]+)>", tags)})
    return sorted({t.lower() for t in re.split(r"[|,\s]+", tags) if t})
