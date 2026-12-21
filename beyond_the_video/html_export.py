"""Render Markdown learning notes as a self-explanatory HTML page."""
from __future__ import annotations

import html
import re
from urllib.parse import parse_qs, urlparse

# A citation such as [13:08] rarely lands exactly on a sample; a frame this close still shows the same moment.
FRAME_TOLERANCE_SECONDS = 15
FRAME_INDEX_HEADING = "\n\n## Sampled frames\n"

_TIME = r"(?:\d+:)?\d{1,2}:\d{2}"
_CITATION = rf"\[{_TIME}(?:\s*[,;–-]\s*{_TIME})*\]"
_INLINE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<link>!?\[[^\]]*\]\([^)]+\))"
    rf"|(?P<cite>{_CITATION})"
    r"|(?P<display>\$\$[^$\n]+\$\$)"
    # Same rule as Pandoc, so prices such as "$5 and $10" are not read as math.
    r"|(?P<math>\$(?![\s$])[^$`\n]*?(?<![\s\\])\$(?!\d))"
    r"|(?P<strong>\*\*.+?\*\*|(?<!\w)__.+?__(?!\w))"
    r"|(?P<em>\*[^*\n]+\*|(?<!\w)_[^_\n]+_(?!\w))")
_LIST_ITEM = re.compile(r"^(\s*)(?:[-*+]|(\d+)[.)])\s+(.+)$")
_FENCE = re.compile(r"^(\s*)```\s*([\w+-]*)\s*$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$")


def _safe_url(value: str) -> str | None:
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme == "https" and parsed.hostname in (
            "youtube.com", "www.youtube.com", "youtu.be", "m.youtube.com"):
        return value
    if parsed.scheme or parsed.netloc or value.startswith(("/", "\\")):
        return None
    if not re.fullmatch(r"[A-Za-z0-9._/#-]+", value):
        return None
    if any(part == ".." for part in value.split("/")):
        return None
    return value


def _seconds(label: str) -> int:
    total = 0
    for part in label.split(":"):
        total = total * 60 + int(part)
    return total


def _label(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{second:02}" if hours else f"{minutes}:{second:02}"


def _linked_seconds(url: str) -> int | None:
    value = parse_qs(urlparse(url).query).get("t", [""])[0].removesuffix("s")
    return int(value) if value.isascii() and value.isdigit() else None


class _Renderer:
    """Markdown subset renderer that shows each frame where the notes first cite its moment."""

    def __init__(self, video_id: str, frames: list[dict], chosen: bool = False):
        self.video_id = video_id
        self.chosen = chosen  # The notes place their own snapshots, so citations add none.
        self.frames = [frame for frame in frames if _safe_url(frame["file"])]
        self.shown: set[int] = set()
        self.cited: list[int] = []
        self.blocks: list[str] = []
        self.lists: list[tuple[int, str]] = []
        self.sections: list[tuple[str, str]] = []

    def watch_url(self, seconds: float) -> str:
        return f"https://youtu.be/{self.video_id}?t={int(seconds)}"

    # Inline content

    def inline(self, text: str) -> str:
        result, offset = [], 0
        for match in _INLINE.finditer(text):
            result.append(html.escape(text[offset:match.start()]))
            result.append(getattr(self, "_" + match.lastgroup)(match.group()))
            offset = match.end()
        result.append(html.escape(text[offset:]))
        return "".join(result)

    def _code(self, value: str) -> str:
        return f"<code>{html.escape(value[1:-1])}</code>"

    def _link(self, value: str) -> str:
        image, text, url = re.fullmatch(r"(!?)\[([^\]]*)\]\(([^)]+)\)", value).groups()
        target = _safe_url(url)
        if target is None:
            return self.inline(text)
        if image:
            return f'<img src="{html.escape(target, quote=True)}" alt="{html.escape(text, quote=True)}">'
        seconds = _linked_seconds(target)
        if seconds is not None:
            self.cited.append(seconds)
        style = ' class="cite"' if re.fullmatch(_TIME, text.strip()) else ""
        return f'<a{style} href="{html.escape(target, quote=True)}">{self.inline(text)}</a>'

    def _cite(self, value: str) -> str:
        def link(match):
            seconds = _seconds(match.group())
            self.cited.append(seconds)
            return f'<a class="cite" href="{self.watch_url(seconds)}">{match.group()}</a>'
        return re.sub(_TIME, link, value[1:-1])

    def _display(self, value: str) -> str:
        return f'<span class="math" data-display="true">{html.escape(value[2:-2].strip())}</span>'

    def _math(self, value: str) -> str:
        if re.fullmatch(r"[\d,.+%-]+", value[1:-1]):
            return html.escape(value[1:-1])  # Plain numbers need no typesetting.
        return f'<span class="math">{html.escape(value[1:-1])}</span>'

    def _strong(self, value: str) -> str:
        return f"<strong>{self.inline(value[2:-2])}</strong>"

    def _em(self, value: str) -> str:
        return f"<em>{self.inline(value[1:-1])}</em>"

    # Frames

    def _figure(self, index: int, caption: str = "") -> str:
        self.shown.add(index)
        frame = self.frames[index]
        label = _label(frame["timestamp"])
        source = html.escape(frame["file"], quote=True)
        return (f'<figure><a class="zoom" href="{source}"><img src="{source}" loading="lazy" '
                f'alt="{html.escape(caption or f"Video frame at {label}", quote=True)}"></a>'
                f'<figcaption>{self.inline(caption) if caption else f"Frame at {label}"} · '
                f'<a href="{self.watch_url(frame.get("visible_from", frame["timestamp"]))}">Watch this moment</a>'
                "</figcaption></figure>")

    def snapshot(self, line: str) -> str | None:
        """Render a line that holds only an image of a known frame as a captioned figure."""
        match = re.fullmatch(r"\s*!\[([^\]]*)\]\(([^)]+)\)\s*", line)
        for index, frame in enumerate(self.frames):
            if match and frame["file"] == match.group(2):
                return f'<div class="frames">{self._figure(index, match.group(1))}</div>'
        return None

    def _distance(self, index: int, seconds: int) -> float:
        frame = self.frames[index]
        # int() makes a citation of 1:01 match the frame sampled at 61.667 seconds exactly.
        if "visible_from" in frame and int(frame["visible_from"]) <= seconds < frame["visible_until"]:
            return 0
        return abs(int(frame["timestamp"]) - seconds)

    def place_frames(self) -> None:
        """Show the frames for citations made since the last call, each frame only once per page."""
        figures = []
        for seconds in self.cited:
            if not self.frames or self.chosen:
                break
            distance, index = min((self._distance(index, seconds), index) for index in range(len(self.frames)))
            if distance <= FRAME_TOLERANCE_SECONDS and index not in self.shown:
                figures.append(self._figure(index))
        self.cited.clear()
        if figures:
            self.blocks.append('<div class="frames">' + "".join(figures) + "</div>")

    def other_frames(self, notice: str, skipped: int) -> str:
        remaining = [index for index in range(len(self.frames)) if index not in self.shown]
        text = html.escape(notice)
        if skipped:
            text += f" {skipped} planned frames could not be decoded; see the frame manifest."
        note = f'<p class="meta">{text.strip()}</p>' if text.strip() else ""
        if not remaining:
            return note
        figures = "".join(self._figure(index) for index in remaining)
        return (f'<details class="other-frames"><summary>Other sampled frames ({len(remaining)})</summary>'
                f'<p>The notes do not use these moments.</p><div class="frames">{figures}</div></details>{note}')

    # Blocks

    def close_lists(self, indent: int = -1) -> None:
        while self.lists and self.lists[-1][0] > indent:
            self.blocks.append(f"</li></{self.lists.pop()[1]}>")

    def list_item(self, indent: int, number: str | None, text: str) -> None:
        tag = "ol" if number else "ul"
        while len(self.lists) > 1 and indent < self.lists[-1][0]:
            self.blocks.append(f"</li></{self.lists.pop()[1]}>")
        nested = bool(self.lists) and indent > self.lists[-1][0] + 1
        if self.lists and not nested:
            if self.lists[-1][1] == tag:
                self.blocks.append("</li>")
            else:
                self.blocks.append(f"</li></{self.lists.pop()[1]}>")
                nested = True
        if nested or not self.lists:
            start = f' start="{int(number)}"' if number and int(number) != 1 else ""
            self.blocks.append(f"<{tag}{start}>")
            self.lists.append((indent, tag))
        self.blocks.append(f"<li>{self.inline(text)}")
        self.place_frames()

    def heading(self, level: int, text: str) -> None:
        content = self.inline(text)
        anchor = ""
        if level == 2:
            name = f"section-{len(self.sections) + 1}"
            self.sections.append((name, re.sub(r"</?a\b[^>]*>", "", content)))
            anchor = f' id="{name}"'
        self.blocks.append(f"<h{level}{anchor}>{content}</h{level}>")
        self.place_frames()

    def code_block(self, source: str, language: str) -> None:
        if language == "mermaid":
            self.blocks.append(f'<pre class="mermaid">{html.escape(source)}</pre>')
        else:
            style = f' class="language-{html.escape(language, quote=True)}"' if language else ""
            self.blocks.append(f"<pre><code{style}>{html.escape(source)}</code></pre>")

    def table(self, rows: list[str]) -> None:
        def cells(row, tag):
            # Pipes inside inline code or escaped as \| belong to the cell.
            parts = re.findall(r"(?:`[^`]*`|\\\||[^|])+", row.strip().strip("|"))
            return "<tr>" + "".join(f"<{tag}>{self.inline(part.strip().replace(chr(92) + '|', '|'))}</{tag}>"
                                    for part in parts) + "</tr>"
        body = "".join(cells(row, "td") for row in rows[2:])
        self.blocks.append(f'<div class="table"><table><thead>{cells(rows[0], "th")}</thead>'
                           f"<tbody>{body}</tbody></table></div>")
        self.place_frames()

    def quote(self, markdown: str) -> None:
        outer, self.blocks, self.lists, open_lists = self.blocks, [], [], self.lists
        content = self.render(markdown)
        self.blocks, self.lists = outer, open_lists
        style = ' class="beyond"' if re.match(r"\s*\*\*Beyond the video", markdown, re.IGNORECASE) else ""
        self.blocks.append(f"<blockquote{style}>{content}</blockquote>")

    def render(self, markdown: str) -> str:
        lines = markdown.splitlines()
        paragraph: list[str] = []

        def flush_paragraph():
            if paragraph:
                self.blocks.append("<p>" + self.inline(" ".join(paragraph)) + "</p>")
                paragraph.clear()
                self.place_frames()

        index = 0
        while index < len(lines):
            line = lines[index]
            indented = line[:1].isspace()
            if not line.strip():
                flush_paragraph()
                following = next((item for item in lines[index:] if item.strip()), "")
                # Blank lines between items, or before an item's indented content, do not end a list.
                if not (_LIST_ITEM.match(following) or following[:1].isspace()):
                    self.close_lists()
                index += 1
                continue
            fence = _FENCE.match(line)
            if fence:
                flush_paragraph()
                if not indented:
                    self.close_lists()
                index += 1
                code = []
                while index < len(lines) and not re.fullmatch(r"\s*```\s*", lines[index]):
                    code_line = lines[index]
                    margin = len(code_line) - len(code_line.lstrip())
                    code.append(code_line[min(margin, len(fence.group(1))):])
                    index += 1
                self.code_block("\n".join(code), fence.group(2).lower())
                index += 1
                continue
            heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            item = _LIST_ITEM.match(line)
            if heading:
                flush_paragraph()
                self.close_lists()
                self.heading(len(heading.group(1)), heading.group(2))
            elif re.match(r"^\s*(---+|___+|\*\*\*+)\s*$", line):
                flush_paragraph()
                self.close_lists()
                self.blocks.append("<hr>")
            elif line.lstrip().startswith(">"):
                flush_paragraph()
                if not indented:
                    self.close_lists()
                quote = []
                while index < len(lines) and lines[index].lstrip().startswith(">"):
                    quote.append(lines[index].lstrip()[1:].removeprefix(" "))
                    index += 1
                self.quote("\n".join(quote))
                continue
            elif "|" in line and index + 1 < len(lines) and _TABLE_RULE.match(lines[index + 1]):
                flush_paragraph()
                if not indented:
                    self.close_lists()
                rows = []
                while index < len(lines) and "|" in lines[index]:
                    rows.append(lines[index])
                    index += 1
                self.table(rows)
                continue
            elif figure := self.snapshot(line):
                flush_paragraph()
                if not indented:
                    self.close_lists()
                self.blocks.append(figure)
            elif item:
                flush_paragraph()
                self.list_item(len(item.group(1).expandtabs(4)), item.group(2), item.group(3))
            else:
                if not indented and not paragraph:
                    self.close_lists()
                paragraph.append(line.strip())
            index += 1
        flush_paragraph()
        self.close_lists()
        return "\n".join(self.blocks)


_STYLE = """
:root { color-scheme: light dark; --line: #8885; --soft: #8881; --muted: #666; --link: #1f64c0;
  font-family: system-ui, sans-serif; line-height: 1.65; }
@media (prefers-color-scheme: dark) { :root { --muted: #aaa; --link: #7db2ff; } }
* { box-sizing: border-box; }
body { max-width: 820px; margin: 0 auto; padding: 2rem 1.25rem 4rem; overflow-wrap: break-word; }
header { border-bottom: 1px solid var(--line); margin-bottom: 2rem; padding-bottom: 1rem; }
header h1 { margin: 0 0 1rem; }
.meta, figcaption { color: var(--muted); font-size: .875rem; }
h1, h2, h3, h4 { line-height: 1.25; text-wrap: balance; scroll-margin-top: 1rem; }
h2 { margin-top: 2.5rem; }
h3 { margin-top: 2rem; }
a { color: var(--link); }
.cite { font-size: .85em; white-space: nowrap; font-variant-numeric: tabular-nums; }
pre { overflow-x: auto; padding: 1rem; border-radius: .5rem; background: var(--soft); }
code { font-family: ui-monospace, Consolas, monospace; font-size: .92em; }
:not(pre) > code { background: var(--soft); padding: .1em .3em; border-radius: .25rem; }
blockquote { border-left: 4px solid var(--line); margin-left: 0; padding-left: 1rem; }
.beyond { border: 1px solid var(--line); border-left: 4px solid #8a63d2; border-radius: .5rem; margin: 1.25rem 0; padding: .25rem 1rem; }
hr { border: 0; border-top: 1px solid var(--line); margin: 2.5rem 0; }
img { max-width: 100%; height: auto; }
li { margin: .4rem 0; }
.table { overflow-x: auto; }
table { border-collapse: collapse; }
th, td { border: 1px solid var(--line); padding: .4rem .7rem; text-align: left; vertical-align: top; }
.mermaid[data-processed] { text-align: center; background: none; }
nav { border: 1px solid var(--line); border-radius: .5rem; padding: .75rem 1rem; }
nav ul { list-style: none; margin: .5rem 0 0; padding: 0; }
nav li { margin: .2rem 0; }
nav a { text-decoration: none; }
nav a:hover { text-decoration: underline; }
.frames { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: 1rem; margin: 1rem 0 1.5rem; }
figure { margin: 0; max-width: 560px; }
figure img { display: block; width: 100%; border: 1px solid var(--line); border-radius: .5rem; }
figcaption { margin-top: .35rem; }
.zoom { display: block; cursor: zoom-in; }
.other-frames { margin-top: 3rem; border-top: 1px solid var(--line); padding-top: 1rem; }
summary { cursor: pointer; font-weight: 600; }
dialog { padding: 0; border: 0; background: none; max-width: 96vw; max-height: 96vh; }
dialog::backdrop { background: #000c; }
dialog img { display: block; max-width: 96vw; max-height: 96vh; cursor: zoom-out; }
@media print { body { max-width: none; } a { color: inherit; } nav { display: none; } figure { break-inside: avoid; max-width: 420px; } }
"""

_ZOOM = """<dialog id="viewer" aria-label="Enlarged video frame"><img alt=""></dialog>
<script>
(() => {
  const viewer = document.getElementById("viewer"), image = viewer.querySelector("img");
  document.querySelectorAll("a.zoom").forEach(link => link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const frame = link.querySelector("img");
    image.src = frame.src;
    image.alt = frame.alt;
    viewer.showModal();
  }));
  viewer.addEventListener("click", () => viewer.close());
})();
</script>"""

_MERMAID = """<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>if (window.mermaid) mermaid.initialize({startOnLoad: true, securityLevel: "strict",
  theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "default"});</script>"""

_KATEX = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16/dist/katex.min.js"></script>
<script>addEventListener("DOMContentLoaded", () => {
  if (window.katex) document.querySelectorAll(".math").forEach(item =>
    katex.render(item.textContent, item, {throwOnError: false, displayMode: "display" in item.dataset}));
});</script>"""


def render_page(video_id: str, summary: str, meta: str, source_note: str,
                visual_metadata: dict | None = None) -> str:
    """Build the page. Frames listed in visual_metadata["frames"] appear beside the text that cites them."""
    visual_metadata = visual_metadata or {}
    frames = visual_metadata.get("frames") or []
    if frames and FRAME_INDEX_HEADING in summary:
        # The Markdown export lists every frame at the end; here they are placed in context instead.
        summary = summary.rpartition(FRAME_INDEX_HEADING)[0]
    title = "BeyondTheVideo learning notes"
    first = re.match(r"\s*#\s+(.+?)\s*#*\s*(?:\n|$)", summary)
    renderer = _Renderer(video_id, frames, chosen=any(f"]({frame['file']})" in summary for frame in frames))
    heading = title
    if first:
        heading = renderer.inline(first.group(1))
        renderer.cited.clear()
        title = re.sub(r"[*_`$]", "", first.group(1))
        summary = summary[first.end():]
    body = renderer.render(summary)
    if frames:
        body += "\n" + renderer.other_frames(visual_metadata.get("sampling_notice", ""),
                                             visual_metadata.get("skipped_frame_count", 0))
    contents = ""
    if len(renderer.sections) >= 3:
        links = "".join(f'<li><a href="#{name}">{text}</a></li>' for name, text in renderer.sections)
        contents = f'<nav aria-label="Contents"><strong>Contents</strong><ul>{links}</ul></nav>\n'
    scripts = [_MERMAID] if '<pre class="mermaid">' in body else []
    if 'class="math"' in heading + body:
        scripts.append(_KATEX)
    return "\n".join([
        "<!doctype html>", '<html lang="en">', "<head>", '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="color-scheme" content="light dark">',
        f"<title>{html.escape(title)}</title>", f"<style>{_STYLE}</style>", *scripts, "</head>", "<body>",
        "<header>", f"<h1>{heading}</h1>",
        f'<p><a href="https://www.youtube.com/watch?v={video_id}">Open the source video</a></p>',
        f'<p class="meta">{html.escape(meta)}</p>', f'<p class="meta">{html.escape(source_note)}</p>', "</header>",
        f"{contents}<main>{body}</main>", *([_ZOOM] if renderer.shown else []), "</body>", "</html>", ""])
