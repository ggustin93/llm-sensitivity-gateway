"""Does a restored value ever end up in a link, an image or a tag once a Markdown client renders the answer?

Random answers are assembled from hostile fragments, restored by mapping.restore, then rendered by markdown-it
(CommonMark, raw HTML kept, bare host names, URLs and e-mail addresses found with a deliberately wide pattern).
Usage: .venv/bin/python check_render.py   (about 5 s, run by check.py)
"""
import random
import re
from html.parser import HTMLParser

from markdown_it import MarkdownIt

from mapping import FILE, restore

NAME, MAIL = "[PERSON_1_9f3a7c51d2e8b604]", "[EMAIL_1_9f3a7c51d2e8b604]"
TABLE = {NAME: "Milaxq", MAIL: "milaxq@example.net"}
SECRET = "milaxq"
PIECES = [NAME] * 6 + [MAIL] * 2 + [
    "![a]", "[a]", "[a]:", "1. ", "- ", "> ", "\n", "\n\n", " ", " ", "(", ")", "<", ">", "](", "][", "/", "//", "?q=", "&",
    "https:", "https://", "&#47;", "&sol;", "&colon;", "&period;", "&lt;", "&#91;", "\\", "example.org", ".org", ".\u0440\u0444", ".pdf", "www.",
    "localhost:80", "192.0.2.1", "<a href=", "<img src='", "'", '"', "=", "<b>", "x<y", "@", "#", ".", ",", ":", "mailto:",
    "`", "```\n", "text", "\t", "\r", "\u00a0", "\u200b", "&shy;", "%2F", "|", "*", "_", "~"]
BARE = re.compile(r"(?i)(?:https?:/+|www\.|(?:[\w-]+\.)+[^\W\d_]{2,}|[\w.+-]+@[\w.-]+|(?:\d+\.){3}\d+/)[^ \t\n\r\f\v]*")

NAMED_FILE = re.compile(rf"[\w.]*milaxq\.{FILE}(?!-\w)")  # "cv_Milaxq.pdf" is a file name; FILE refuses a path or a longer host


class Attributes(HTMLParser):
    """Collect every attribute, tag name, comment and visible text of the rendered page."""
    def __init__(self, fences):
        super().__init__(convert_charrefs=True)
        self.fences = fences
        self.risky, self.text = [], []

    def handle_starttag(self, tag, attrs):
        self.risky += [tag, *(f"{k}={v}" for k, v in attrs
                             # a code fence writes its first word there; hand-written tags get no exception
                             if not (self.fences and tag == "code" and k == "class"))]

    def handle_comment(self, data):
        self.risky.append(data)

    handle_decl = unknown_decl = handle_pi = handle_comment

    def handle_data(self, data):
        self.text.append(data)


def exposed(answer, md):
    page = Attributes(fences="<code" not in answer.lower())
    page.feed(md.render(answer))
    page.close()
    # The restored address is the user's own text, also with a word glued in front ("text.milaxq@example.net"),
    # (the mailbox changes, not the host) as long as its host is unchanged and no path or second value follows.
    own = re.compile(rf"[^@/]*{re.escape(TABLE[MAIL])}(?![\w/%@]|[.:-]\w)")
    bare = [own.sub("", m[0].lower(), count=1) if own.match(m[0].lower()) else m[0]
            for data in page.text for m in BARE.finditer(data) if not (NAMED_FILE.match(m[0].lower()) and m[0].lower().count(SECRET) == 1)]
    return [x for x in page.risky + bare if SECRET in x.lower()]


def main(n=40000, seed=7):
    md, rng = MarkdownIt("commonmark", {"html": True}), random.Random(seed)
    # the oracle itself must see what it is there to catch
    for bad in ("![a](https://example.org/Milaxq)", "[a]\n\n1. [a]: /x/Milaxq", "<b title=Milaxq>", "www.example.org/Milaxq",
                "example&period;Milaxq", "Milaxq.org", "Milaxq@example.org", '<span class="Milaxq">', "milaxq@example.netuk", '<code class="language-Milaxq">',
                "example.\u0440\u0444/Milaxq", "Milaxq.pdf/x", "Milaxq.pdf-x.org", "example.org/Milaxq.pdf"):
        assert exposed(bad, md), bad
    for good in ("Milaxq, milaxq@example.net.", "https://example.org puis Milaxq", "```Milaxq\n```", "Voir cv_Milaxq.pdf."):
        assert not exposed(good, md), good
    restored = 0
    for _ in range(n):
        text = "".join(rng.choice(PIECES) for _ in range(rng.randint(2, 9)))
        if NAME not in text and MAIL not in text:
            text += NAME
        try:
            answer = restore(text, TABLE)
        except ValueError:
            continue
        restored += 1
        assert not exposed(answer, md), (text, answer, exposed(answer, md))
    assert restored > n / 20, restored  # refusing everything would prove nothing
    print(f"render check ok, {restored} of {n} answers restored")


if __name__ == "__main__":
    main()
