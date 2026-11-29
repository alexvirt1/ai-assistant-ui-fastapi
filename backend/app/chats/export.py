"""A conversation as a single PDF document.

Built from the same replayed transcript the frontend restores from
(to_core_messages), so the PDF shows what the chat shows: one block per turn,
system prompt left out, tool calls folded into the answer that made them.

fpdf2 rather than an HTML-to-PDF engine: WeasyPrint needs Pango and Chromium
needs a browser, neither of which the slim image or the VM has. fpdf2 is pure
Python and renders the subset of HTML that markdown produces - which is all an
answer contains.

Kept free of FastAPI so it can be tested without it.
"""

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from io import BytesIO
from urllib.parse import quote

from fpdf import FPDF, FontFace, TextStyle
from markdown_it import MarkdownIt
from PIL import Image
from markdown_it.common.utils import escapeHtml
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin

from .pdf_math import display_svg, inline_html, inline_text

logger = logging.getLogger(__name__)

# DejaVu, bundled rather than looked up on the host: the core PDF fonts are
# Latin-1 only, so a Russian answer would come out as blanks, and the slim
# Docker image has no fonts at all. It has no CJK or emoji glyphs; those are
# dropped from the page, with a warning from fpdf2, rather than failing.
FONT_DIR = Path(__file__).parent / "fonts"
SANS = "DejaVuSans"
MONO = "DejaVuSansMono"
_FONT_FILES = {
    SANS: {
        "": "DejaVuSans.ttf",
        "B": "DejaVuSans-Bold.ttf",
        "I": "DejaVuSans-Oblique.ttf",
        "BI": "DejaVuSans-BoldOblique.ttf",
    },
    MONO: {
        "": "DejaVuSansMono.ttf",
        "B": "DejaVuSansMono-Bold.ttf",
        "I": "DejaVuSansMono-Oblique.ttf",
        "BI": "DejaVuSansMono-BoldOblique.ttf",
    },
}

BODY_SIZE = 10.5
# Matches the spacing write_html gives an answer, so a question and its answer
# read as the same document.
LINE_HEIGHT = 4.6
MUTED = "#6b7280"
# Display math is set a little larger than the text around it, as KaTeX does.
MATH_SIZE = 12.5
PT_TO_MM = 25.4 / 72
# A CSS pixel, the unit a diagram's size arrives in.
PX_TO_MM = 25.4 / 96


@dataclass(frozen=True)
class Diagram:
    """A Mermaid diagram the browser drew, to stand in for its source.

    The backend has nothing to draw Mermaid with - it is JavaScript and needs a
    browser to lay out text - so the frontend sends each diagram as a PNG,
    keyed by its source, and the size it shows at on screen.
    """

    png: bytes
    width_px: float
    height_px: float


def diagram_key(source: str) -> str:
    """How a ```mermaid block is matched to its image: the text, trimmed."""
    return source.strip()

# fpdf2's defaults colour headings dark red and bullets bright red; these match
# the chat instead. Sizes are stepped down because an answer's "# Heading" is a
# section inside a turn, not the title of the document.
TAG_STYLES = {
    "h1": TextStyle(font_size_pt=16, font_style="B", t_margin=4, b_margin=1),
    "h2": TextStyle(font_size_pt=14, font_style="B", t_margin=4, b_margin=1),
    "h3": TextStyle(font_size_pt=12.5, font_style="B", t_margin=3, b_margin=1),
    "h4": TextStyle(font_size_pt=11.5, font_style="B", t_margin=3, b_margin=1),
    "h5": TextStyle(font_size_pt=BODY_SIZE, font_style="B", t_margin=2),
    "h6": TextStyle(font_size_pt=BODY_SIZE, font_style="B", t_margin=2),
    # Explicit margins, because fpdf2 otherwise puts a full blank line above
    # every paragraph - including the first in an answer, under its label - and
    # nothing below one, so a table started flush against the sentence that
    # introduced it.
    "p": TextStyle(t_margin=1, b_margin=1.5),
    "ul": TextStyle(t_margin=1, b_margin=2),
    "ol": TextStyle(t_margin=1, b_margin=2),
    "pre": TextStyle(font_family=MONO, font_size_pt=9, t_margin=2, b_margin=2),
    "code": FontFace(family=MONO),
    "blockquote": TextStyle(color=MUTED, l_margin=6, t_margin=2, b_margin=2),
    "a": FontFace(color="#2563eb", emphasis="UNDERLINE"),
}


def _image_as_alt_text(self, tokens, idx, options, env) -> str:
    """Render an image as its alt text.

    fpdf2 fetches an <img src> itself. An answer is model output, so an image
    in it would have the server request any URL the model wrote - including
    addresses on the LAN that only this machine can reach.
    """
    alt = self.renderInlineAsText(tokens[idx].children or [], options, env)
    return f"<em>[{escapeHtml(alt or 'image')}]</em>"


def _math_inline(self, tokens, idx, options, env) -> str:
    return inline_html(tokens[idx].content)


def _math_block_as_text(self, tokens, idx, options, env) -> str:
    """Display math where an image cannot go - inside a list or a quote.

    Top-level display math never reaches this: _rich typesets it as an image.
    """
    return f'<p align="center">{inline_html(tokens[idx].content)}</p>\n'


_ALIGN = re.compile(r"text-align:\s*(left|center|right)")


def _prepare_tables(tokens: list[Token]) -> None:
    """Adjust table cells to what fpdf2 can lay out.

    - Alignment moves from markdown-it's style attribute to the align
      attribute, the only one fpdf2 reads. An unaligned cell is set to left
      explicitly; fpdf2 would otherwise justify it, stretching the spaces of
      a short wrapped note across the whole column.
    - A cell with mixed formatting is reduced to its plain text. fpdf2 lays a
      cell out from a single run: "good at `tool calls`" is two runs and
      raises NotImplementedError, which would send the whole answer to the
      plain-text fallback. A cell that is one run - all bold, all code -
      keeps its formatting.
    """
    in_cell = False
    for token in tokens:
        if token.type in ("th_open", "td_open"):
            in_cell = True
            match = _ALIGN.search(str(token.attrGet("style") or ""))
            token.attrs.pop("style", None)
            token.attrSet("align", match.group(1) if match else "left")
        elif token.type in ("th_close", "td_close"):
            in_cell = False
        elif in_cell and token.type == "inline" and token.children:
            # Math in a cell becomes plain Unicode first: the cell takes no
            # markup, and as text it joins the run count below like any other.
            for i, child in enumerate(token.children):
                if child.type in ("math_inline", "math_inline_double"):
                    as_text = Token("text", "", 0)
                    as_text.content = inline_text(child.content)
                    token.children[i] = as_text
            runs = [c for c in token.children if c.type in ("text", "code_inline") and c.content.strip()]
            if len(runs) > 1:
                plain = Token("text", "", 0)
                plain.content = "".join(
                    " " if c.type in ("softbreak", "hardbreak") else c.content
                    for c in token.children
                    if c.type in ("text", "code_inline", "softbreak", "hardbreak")
                )
                token.children = [plain]


def _tighten_lists(tokens: list[Token]) -> None:
    """Drop the paragraph wrapping the first block of each list item.

    A list with blank lines between its items ("loose", and how models
    usually write them) wraps every item in <p>, and fpdf2 starts a new
    paragraph for it without the bullet or number - the list rendered as
    plain unmarked lines. Unwrapping the first paragraph puts the text where
    the marker is; any further paragraphs in the item stay as they are.
    """
    for i, token in enumerate(tokens[:-1]):
        if token.type == "list_item_open" and tokens[i + 1].type == "paragraph_open":
            opening = tokens[i + 1]
            opening.hidden = True
            # Its closing tag is the next paragraph_close at the same level.
            for later in tokens[i + 2 :]:
                if later.type == "paragraph_close" and later.level == opening.level:
                    later.hidden = True
                    break


def _parser() -> MarkdownIt:
    """markdown-it-py set up to read an answer as the chat does.

    GFM tables and strikethrough, as remark-gfm; $...$ and $$...$$ math, as
    remark-math. The same nesting rules too, so a list indented two or three
    spaces nests here as it does on screen. `html` is off, so raw HTML in an
    answer is shown as text rather than handed to fpdf2 - a stray unclosed
    tag would otherwise derail everything after it.
    """
    md = (
        MarkdownIt("commonmark", {"html": False})
        .enable(["table", "strikethrough"])
        .use(dollarmath_plugin, double_inline=True)
    )
    md.add_render_rule("image", _image_as_alt_text)
    md.add_render_rule("math_inline", _math_inline)
    md.add_render_rule("math_inline_double", _math_inline)
    md.add_render_rule("math_block", _math_block_as_text)
    return md


def _is_diagram(token: Token, diagrams: dict[str, Diagram]) -> bool:
    language = token.info.strip().split(maxsplit=1)
    return (
        token.type == "fence"
        and language[:1] == ["mermaid"]
        and diagram_key(token.content) in diagrams
    )


def _blocks(
    text: str, diagrams: dict[str, Diagram] | None = None
) -> list[str | tuple[str, str]]:
    """An answer split into HTML runs, top-level display math and diagrams.

    Display math is typeset as an image, which write_html cannot place, so the
    answer is cut around each formula: HTML before it, the formula, HTML
    after. Only top-level formulas are cut out; one inside a list or a quote
    stays in the HTML as centred text rather than breaking the list in two.
    A top-level ```mermaid block with an image in `diagrams` is cut out the
    same way; one without stays a code block, showing its source.
    """
    diagrams = diagrams or {}
    md = _parser()
    tokens = md.parse(text)
    _prepare_tables(tokens)
    _tighten_lists(tokens)

    blocks: list[str | tuple[str, str]] = []
    run: list[Token] = []
    for token in tokens:
        if token.type == "math_block" and token.level == 0:
            if run:
                blocks.append(md.renderer.render(run, md.options, {}))
                run = []
            blocks.append(("math", token.content))
        elif token.level == 0 and _is_diagram(token, diagrams):
            if run:
                blocks.append(md.renderer.render(run, md.options, {}))
                run = []
            blocks.append(("diagram", diagram_key(token.content)))
        else:
            run.append(token)
    if run:
        blocks.append(md.renderer.render(run, md.options, {}))
    return blocks


def markdown_to_html(text: str) -> str:
    """An answer as one HTML string, display math included as centred text."""
    md = _parser()
    tokens = md.parse(text)
    _prepare_tables(tokens)
    _tighten_lists(tokens)
    return md.renderer.render(tokens, md.options, {})


class _ChatPDF(FPDF):
    def __init__(self, title: str):
        super().__init__(format="A4")
        self.chat_title = title
        for family, styles in _FONT_FILES.items():
            for style, filename in styles.items():
                self.add_font(family, style, str(FONT_DIR / filename))
        self.set_margins(18, 18, 18)
        self.set_auto_page_break(True, margin=18)
        self.set_title(title)
        self.set_creator("assistant-ui-langgraph-fastapi")

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(SANS, size=8)
        self.set_text_color(MUTED)
        self.cell(0, 5, f"{self.page_no()} / {{nb}}", align="C")


def _role_label(pdf: _ChatPDF, label: str, color: str) -> None:
    pdf.ln(3)
    pdf.set_font(SANS, "B", 9)
    pdf.set_text_color(color)
    pdf.cell(0, 5, label.upper(), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_font(SANS, size=BODY_SIZE)


def _plain(pdf: _ChatPDF, text: str) -> None:
    pdf.set_font(SANS, size=BODY_SIZE)
    # align="L": multi_cell justifies by default, which stretches the spaces of
    # every wrapped line of a question.
    pdf.multi_cell(0, LINE_HEIGHT, text, align="L", new_x="LMARGIN", new_y="NEXT")


def _display_math(pdf: _ChatPDF, tex: str) -> None:
    """A display formula, typeset and centred; its source if it will not typeset."""
    typeset = display_svg(tex, MATH_SIZE)
    if typeset is None:
        # Malformed LaTeX: show what the model wrote rather than nothing.
        pdf.set_font(MONO, size=9)
        pdf.multi_cell(0, LINE_HEIGHT, tex.strip(), align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(SANS, size=BODY_SIZE)
        return

    svg, width_pt, height_pt = typeset
    width, height = width_pt * PT_TO_MM, height_pt * PT_TO_MM
    if width > pdf.epw:
        # A long equation shrinks to the page rather than running off it.
        width, height = pdf.epw, height * pdf.epw / width
    gap = 2
    # pdf.image does not break the page when given a y, so check by hand.
    if pdf.get_y() + gap + height > pdf.page_break_trigger:
        pdf.add_page()
    y = pdf.get_y() + gap
    pdf.image(BytesIO(svg), x=pdf.l_margin + (pdf.epw - width) / 2, y=y, w=width, h=height)
    pdf.set_xy(pdf.l_margin, y + height + gap)


def _diagram(pdf: _ChatPDF, diagram: Diagram) -> None:
    """A diagram, centred, at its on-screen size if it fits the page."""
    width = diagram.width_px * PX_TO_MM
    height = diagram.height_px * PX_TO_MM
    # Shrunk to the text width, then to a page: a tall flowchart split across
    # pages would be unreadable, and pdf.image cannot split it anyway.
    scale = min(1.0, pdf.epw / width, (pdf.eph - 4) / height)
    width, height = width * scale, height * scale
    gap = 2
    if pdf.get_y() + gap + height > pdf.page_break_trigger:
        pdf.add_page()
    y = pdf.get_y() + gap
    pdf.image(
        BytesIO(diagram.png), x=pdf.l_margin + (pdf.epw - width) / 2, y=y, w=width, h=height
    )
    pdf.set_xy(pdf.l_margin, y + height + gap)


def _rich(pdf: _ChatPDF, text: str, diagrams: dict[str, Diagram] | None = None) -> None:
    """An answer's markdown, falling back to plain text if it will not render.

    The export must not fail because one answer contains a construct fpdf2's
    HTML renderer rejects. A failure can leave part of the formatted text on
    the page before the plain copy; a duplicated paragraph is a better outcome
    than no PDF at all.
    """
    try:
        for block in _blocks(text, diagrams):
            if isinstance(block, tuple):
                kind, content = block
                if kind == "diagram":
                    _diagram(pdf, diagrams[content])
                else:
                    _display_math(pdf, content)
                continue
            pdf.write_html(
                block,
                font_family=SANS,
                tag_styles=TAG_STYLES,
                table_line_separators=True,
                ul_bullet_char="•",
                li_prefix_color=MUTED,
                warn_on_tags_not_matching=False,
            )
    except Exception:
        logger.exception("could not format an answer for PDF; using plain text")
        pdf.ln(LINE_HEIGHT)
        _plain(pdf, text)


# The delimiters the frontend wraps attachments in (frontend/lib/attachments.ts).
# A closing tag may be missing if the text was cut, so end-of-string closes too.
_ATTACHMENT = re.compile(r"<attachment name=([^>\n]*)>\n?(.*?)(?:\n?</attachment>|\Z)", re.S)
# A reference photo attached to a user message (frontend lib/references.ts).
_REFERENCE = re.compile(r'\s*<reference-image id="([^"]+)" name="([^"]*)" />\s*')
_DOCUMENT_REF = re.compile(
    r'<attached-document\b[^>]*?\bname="([^"]*)"[^>]*>.*?(?:</attached-document>|\Z)', re.S
)


def _summarize_attachments(text: str) -> str:
    """Replace an attached file's contents with a line naming it.

    A text attachment is inlined into the message it was sent with - measured
    on a real chat, two book-length files made a 987-page, 2 MB PDF that took
    43 s to build, almost none of it the conversation. The file is the user's
    already; the export is the conversation about it.
    """
    def file_line(match: re.Match) -> str:
        size = len(match.group(2))
        unit = "character" if size == 1 else "characters"
        return f"\n[Attached file: {match.group(1).strip()}, {size:,} {unit}]\n"

    text = _ATTACHMENT.sub(file_line, text)
    text = _DOCUMENT_REF.sub(lambda m: f"\n[Attached document: {m.group(1)}]\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_references(text: str) -> tuple[str, list[str]]:
    """A user message's text without its reference markers, and their ids in order."""
    ids = _REFERENCE.findall(text)
    return _REFERENCE.sub("\n", text).strip(), [ref_id for ref_id, _name in ids]


# Reference photos are printed as a row of small thumbnails.
REFERENCE_THUMB_MM = 18


def _reference_row(
    pdf: _ChatPDF,
    ids: list[str],
    references: dict[str, tuple[bytes | None, str]],
    label: str = "",
) -> None:
    """Thumbnails of reference photos in a row, wrapping; a deleted one is named instead."""
    shown = [references[i] for i in ids if i in references]
    if not shown:
        return
    pdf.set_font(SANS, "I", 8.5)
    pdf.set_text_color(MUTED)
    if label:
        pdf.multi_cell(0, 4.5, label, align="L", new_x="LMARGIN", new_y="NEXT")
    side, gap = REFERENCE_THUMB_MM, 2
    x, y = pdf.l_margin, pdf.get_y() + 1
    gone: list[str] = []
    for png, name in shown:
        if png is None:
            gone.append(name)
            continue
        with Image.open(BytesIO(png)) as image:
            px_width, px_height = image.size
        width, height = (side, side * px_height / px_width) if px_width >= px_height \
            else (side * px_width / px_height, side)
        if x + width > pdf.l_margin + pdf.epw:
            x, y = pdf.l_margin, y + side + gap
        if y + side > pdf.page_break_trigger:
            pdf.add_page()
            x, y = pdf.l_margin, pdf.get_y()
        pdf.image(BytesIO(png), x=x, y=y + (side - height) / 2, w=width, h=height)
        x += width + gap
    if len(gone) < len(shown):
        pdf.set_xy(pdf.l_margin, y + side + gap)
    for name in gone:
        pdf.multi_cell(0, 4.5, f"[Photo deleted: {name}]", align="L",
                       new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_font(SANS, size=BODY_SIZE)


def _tool_line(pdf: _ChatPDF, names: list[str]) -> None:
    pdf.set_font(SANS, "I", 8.5)
    pdf.set_text_color(MUTED)
    pdf.multi_cell(
        0, 4.5, "Used " + ", ".join(names), align="L", new_x="LMARGIN", new_y="NEXT"
    )
    pdf.set_text_color(0)
    pdf.set_font(SANS, size=BODY_SIZE)


# Generated images are printed at most this wide, so a square one leaves room
# on the page for the text around it.
IMAGE_MAX_WIDTH_MM = 120


def _image_result(part: dict) -> dict | None:
    if part.get("toolName") != "generate_image" or part.get("isError"):
        return None
    try:
        result = json.loads(part.get("result") or "")
    except (TypeError, ValueError):
        return None
    return result if isinstance(result, dict) else None


def generated_image_id(part: dict) -> str | None:
    """The image id in a finished generate_image call, if it succeeded."""
    result = _image_result(part)
    image_id = result.get("image_id") if result else None
    return str(image_id) if image_id else None


def generated_image_references(part: dict) -> list[str]:
    """The ids of the reference photos a finished generate_image call used."""
    result = _image_result(part) or {}
    refs = result.get("references")
    if not isinstance(refs, list):
        return []
    return [str(r["id"]) for r in refs if isinstance(r, dict) and r.get("id")]


def _generated_image(pdf: _ChatPDF, png: bytes | None, prompt: str) -> None:
    """A generated image, centred, with its prompt underneath."""
    if png is None:
        pdf.set_font(SANS, "I", 9)
        pdf.set_text_color(MUTED)
        pdf.multi_cell(0, 5, "[Image deleted]", align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0)
        pdf.set_font(SANS, size=BODY_SIZE)
        return
    with Image.open(BytesIO(png)) as image:
        px_width, px_height = image.size
    width = min(pdf.epw, IMAGE_MAX_WIDTH_MM)
    height = width * px_height / px_width
    scale = min(1.0, (pdf.eph - 12) / height)
    width, height = width * scale, height * scale
    gap = 2
    if pdf.get_y() + gap + height > pdf.page_break_trigger:
        pdf.add_page()
    y = pdf.get_y() + gap
    pdf.image(BytesIO(png), x=pdf.l_margin + (pdf.epw - width) / 2, y=y, w=width, h=height)
    pdf.set_xy(pdf.l_margin, y + height + 1)
    pdf.set_font(SANS, "I", 8.5)
    pdf.set_text_color(MUTED)
    pdf.multi_cell(0, 4.5, prompt, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_font(SANS, size=BODY_SIZE)
    pdf.ln(gap)


def render_chat_pdf(
    title: str,
    messages: list[dict],
    exported_at: datetime | None = None,
    diagrams: dict[str, Diagram] | None = None,
    images: dict[str, tuple[bytes | None, str]] | None = None,
    references: dict[str, tuple[bytes | None, str]] | None = None,
) -> bytes:
    """The conversation as PDF bytes.

    `messages` is to_core_messages output. `diagrams` are images for ```mermaid
    blocks, keyed by diagram_key(source); a block without one shows its source.
    `images` are generated images by id, as (png or None once deleted, prompt);
    a generate_image call is printed as its image. `references` are reference
    photos by id, as (png or None once deleted, name): shown as thumbnails in the
    message that attached them and under an image made from them. Other tool calls are named but their
    arguments and results are left out: a document search returns ~11 000
    tokens of passages, which would bury the conversation it was part of.
    """
    exported_at = exported_at or datetime.now().astimezone()
    references = references or {}
    pdf = _ChatPDF(title)
    pdf.add_page()

    pdf.set_font(SANS, "B", 18)
    pdf.multi_cell(0, 8, title, align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(SANS, size=9)
    pdf.set_text_color(MUTED)
    turns = sum(1 for m in messages if m.get("role") == "user")
    pdf.cell(
        0,
        6,
        f"Exported {exported_at:%Y-%m-%d %H:%M} · "
        f"{turns} question{'s' if turns != 1 else ''}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(0)
    pdf.set_draw_color(220)
    pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
    pdf.ln(3)

    if not messages:
        _plain(pdf, "This conversation has no messages.")

    for message in messages:
        parts = message.get("content") or []
        if message.get("role") == "user":
            _role_label(pdf, "You", "#374151")
            # As typed, not as markdown: the chat shows a prompt verbatim, so
            # "*" or "#" in a question must not turn into formatting here.
            text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
            text, ref_ids = split_references(text)
            if text:
                _plain(pdf, _summarize_attachments(text))
            _reference_row(pdf, ref_ids, references)
            continue

        _role_label(pdf, "Assistant", "#2563eb")
        tools: list[str] = []
        for part in parts:
            if part.get("type") == "tool-call":
                image_id = generated_image_id(part)
                if image_id is not None and images is not None and image_id in images:
                    if tools:
                        _tool_line(pdf, tools)
                        tools = []
                    _generated_image(pdf, *images[image_id])
                    _reference_row(pdf, generated_image_references(part), references,
                                   label="Made from these reference photos:")
                    continue
                tools.append(part.get("toolName", "tool"))
                continue
            # Consecutive calls share one line, ahead of the text they led to.
            if tools:
                _tool_line(pdf, tools)
                tools = []
            if part.get("type") == "text" and part.get("text", "").strip():
                _rich(pdf, part["text"], diagrams)
        if tools:
            _tool_line(pdf, tools)

    return bytes(pdf.output())


def chat_filename(title: str, extension: str) -> str:
    """A filename for a download of the chat, from its title."""
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", title)
    name = re.sub(r"\s+", " ", name).strip(" .")[:80].rstrip(" .")
    return f"{name or 'chat'}.{extension}"


def pdf_filename(title: str) -> str:
    return chat_filename(title, "pdf")


def content_disposition(filename: str) -> str:
    """An attachment header that survives a non-ASCII title.

    `filename` alone must be ASCII, so it carries a transliterated fallback;
    `filename*` carries the real name for every browser that reads it (all
    current ones do).
    """
    stem, dot, extension = filename.rpartition(".")
    if not dot:
        stem, extension = filename, "pdf"
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem)
    # Dropped non-Latin words leave runs of spaces behind: "Найди на X" -> "  X".
    stem = re.sub(r"\s+", " ", stem).strip(" _.")
    ascii_name = f"{stem or 'chat'}.{extension}"
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


# --- Markdown -------------------------------------------------------------------


def _md_reference_line(ids: list[str], references: dict[str, tuple[bytes | None, str]],
                       label: str) -> str:
    names = []
    for ref_id in ids:
        png, name = references.get(ref_id, (None, "photo"))
        names.append(f"{name} (deleted)" if png is None else name)
    return f"*{label}: {', '.join(names)}*" if names else ""


def render_chat_markdown(
    title: str,
    messages: list[dict],
    exported_at: datetime | None = None,
    images: dict[str, tuple[bytes | None, str]] | None = None,
    references: dict[str, tuple[bytes | None, str]] | None = None,
) -> str:
    """The conversation as a Markdown document.

    Answers are Markdown already and go in as written; questions too, with
    attached files named rather than inlined (as in the PDF). A generated
    image becomes a line with its prompt, a reference photo its file name, a
    Claude answer a line saying so; other tool calls are named. Images are not
    embedded: the file stays small, and they can be downloaded from the chat.
    """
    exported_at = exported_at or datetime.now().astimezone()
    images, references = images or {}, references or {}
    turns = sum(1 for m in messages if m.get("role") == "user")
    out = [f"# {title}", "",
           f"_Exported {exported_at:%Y-%m-%d %H:%M} · "
           f"{turns} question{'s' if turns != 1 else ''}_", ""]
    if not messages:
        out += ["This conversation has no messages.", ""]

    for message in messages:
        parts = message.get("content") or []
        if message.get("role") == "user":
            text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
            text, ref_ids = split_references(text)
            out += ["---", "", "## You", ""]
            if text:
                out += [_summarize_attachments(text), ""]
            line = _md_reference_line(ref_ids, references, "Reference photos")
            if line:
                out += [line, ""]
            continue

        out += ["## Assistant", ""]
        tools: list[str] = []

        def flush_tools():
            if tools:
                out.extend([f"_Used {', '.join(tools)}_", ""])
                tools.clear()

        for part in parts:
            if part.get("type") == "tool-call":
                name = part.get("toolName", "tool")
                image_id = generated_image_id(part)
                if image_id is not None:
                    flush_tools()
                    png, prompt = images.get(image_id, (None, ""))
                    gone = " (deleted)" if image_id in images and png is None else ""
                    out += [f"*[Generated image{gone}: {prompt or 'image'}]*", ""]
                    line = _md_reference_line(generated_image_references(part), references,
                                              "Made from these reference photos")
                    if line:
                        out += [line, ""]
                    continue
                if name == "cloud_answer":
                    flush_tools()
                    try:
                        model = json.loads(part.get("result") or "{}").get("model") or "a cloud model"
                    except (TypeError, ValueError):
                        model = "a cloud model"
                    out += [f"_Answered by {model}_", ""]
                    continue
                tools.append(name)
                continue
            flush_tools()
            if part.get("type") == "text" and part.get("text", "").strip():
                out += [part["text"].strip(), ""]
        flush_tools()

    return "\n".join(out).rstrip() + "\n"
