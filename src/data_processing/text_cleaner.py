
import re
import html
import unicodedata
from html.parser import HTMLParser


class DocumentHTMLParser(HTMLParser):

    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "table", "tr", "section", "article"
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):

        if tag in {"script", "style"}:
            self.hidden += 1
            return

        if self.hidden:
            return

        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

        if tag == "li":
            self.parts.append("- ")

        if tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):

        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
            return

        if not self.hidden and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):

        if not self.hidden:
            self.parts.append(data)

    def get_text(self):
        return "".join(self.parts)


def clean_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    # Decode HTML entities.
    text = html.unescape(text)

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFC", text)

    # Remove HTML tags while preserving sections.
    if re.search(
        r"</?(?:p|div|br|li|ul|ol|h[1-6]|span|strong|em|a|table|tr|td|th|section|article|script|style|b|i|html|body)\b[^>]*>",
        text,
        flags=re.IGNORECASE
    ):

        parser = DocumentHTMLParser()
        parser.feed(text)
        parser.close()

        text = parser.get_text()

    # Normalize line breaks.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Replace non-breaking spaces.
    text = text.replace("\xa0", " ")

    # Remove invisible characters.
    text = re.sub(
        r"[\u200b\u200c\u200d\ufeff]",
        "",
        text
    )

    # Remove unwanted control characters.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # Normalize horizontal whitespace.
    text = re.sub(r"[^\S\n]+", " ", text)

    # Remove spaces around individual lines.
    text = "\n".join(
        line.strip()
        for line in text.split("\n")
    )

    # Preserve sections but remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
