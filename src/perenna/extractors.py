"""Document text extractors for Markdown, plain text, PDF, and EPUB inputs."""

from __future__ import annotations

import posixpath
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".text", ".rst", ".pdf", ".epub"})

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|[-\u2013\u2014]?\s*\d+\s*[-\u2013\u2014]?)\s*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ExtractedDocument:
    """Raw extracted text plus format metadata."""

    text: str
    kind: str  # "markdown" | "text" | "pdf" | "epub"
    title: str
    source_path: Path


def extract_document(path: Path) -> ExtractedDocument:
    """Read a supported document into normalized text/markdown."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Expected a file, got directory: {resolved}")

    suffix = resolved.suffix.lower()
    title = _clean_stem(resolved.stem)

    if suffix == ".pdf":
        text = _extract_pdf(resolved)
        return ExtractedDocument(text=text, kind="pdf", title=title, source_path=resolved)

    if suffix == ".epub":
        epub_title, text = _extract_epub(resolved)
        return ExtractedDocument(
            text=text,
            kind="epub",
            title=epub_title or title,
            source_path=resolved,
        )

    raw = resolved.read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    kind = "markdown" if suffix in (".md", ".markdown") else "text"
    return ExtractedDocument(text=raw, kind=kind, title=title, source_path=resolved)


def extract_to_voice_markdown(path: Path, *, mode: str = "narrator") -> str:
    """Convert a `.pdf`, `.epub`, `.txt`, or `.md` file into an editable `.voice.md` skeleton."""
    doc = extract_document(path)
    safe_title = doc.title.replace('"', "'")
    dynamic_val = "true" if mode.strip().lower() == "qa" else "false"
    header = (
        "---\n"
        f'title: "{safe_title}"\n'
        f"mode: {mode}\n"
        "flow: true\n"
        f"dynamic: {dynamic_val}\n"
        "speed: 1.0\n"
        "# Optional named cast and pronunciation overrides:\n"
        "# cast:\n"
        "#   narrator: male-flow\n"
        "#   interviewer: uk-male-flow\n"
        "#   female_lead: female-studio\n"
        "# pronounce:\n"
        "#   Sernine: Sairneen\n"
        "---\n\n"
    )
    body = doc.text.strip()
    if body.startswith("---\n"):
        return body + "\n"
    return header + body + "\n"


def _clean_stem(stem: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    return cleaned or "Untitled"


def _extract_pdf(path: Path) -> str:
    """Extract PDF in reading order, stripping page numbers and repeated headers/footers."""
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required to read PDF files. Install with: pip install pymupdf"
        ) from exc

    doc = pymupdf.open(path)
    try:
        page_blocks: list[list[tuple[str, float]]] = []
        edge_lines: Counter[str] = Counter()
        all_sizes: list[float] = []

        for page in doc:
            page_dict = page.get_text("dict", sort=True)
            blocks_for_page: list[tuple[str, float]] = []
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                lines_text: list[str] = []
                block_sizes: list[float] = []
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    joined = "".join(span.get("text", "") for span in spans).strip()
                    if not joined:
                        continue
                    lines_text.append(joined)
                    for span in spans:
                        size = float(span.get("size", 0.0))
                        if size > 0 and span.get("text", "").strip():
                            block_sizes.append(size)
                if not lines_text:
                    continue
                text = _join_wrapped_lines(lines_text)
                if _PAGE_NUM_RE.match(text):
                    continue
                median_size = sorted(block_sizes)[len(block_sizes) // 2] if block_sizes else 11.0
                all_sizes.append(median_size)
                blocks_for_page.append((text, median_size))

            if blocks_for_page:
                first_txt = blocks_for_page[0][0]
                last_txt = blocks_for_page[-1][0]
                if len(first_txt) <= 100:
                    edge_lines[first_txt] += 1
                if len(last_txt) <= 100 and last_txt != first_txt:
                    edge_lines[last_txt] += 1
            page_blocks.append(blocks_for_page)

        num_pages = len(page_blocks)
        repeated_edges = {
            txt
            for txt, count in edge_lines.items()
            if num_pages >= 3 and count >= max(2, int(num_pages * 0.5))
        }
        body_size = sorted(all_sizes)[len(all_sizes) // 2] if all_sizes else 11.0

        markdown_parts: list[str] = []
        for blocks in page_blocks:
            for text, size in blocks:
                if text in repeated_edges:
                    continue
                is_heading = (
                    size >= body_size * 1.22
                    and len(text) <= 120
                    and "\n" not in text
                    and not text.endswith(".")
                )
                if is_heading:
                    level = "#" if size >= body_size * 1.45 else "##"
                    markdown_parts.append(f"{level} {text}")
                else:
                    markdown_parts.append(text)

        return "\n\n".join(markdown_parts)
    finally:
        doc.close()


class _EpubHtmlToMarkdown(HTMLParser):
    """Lightweight stdlib HTML -> Markdown converter for EPUB chapter XHTML."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "head", "title", "svg", "noscript"})
    _VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "blockquote", "section", "article"})
    _HEADING_MAP = {"h1": "#", "h2": "##", "h3": "###", "h4": "###"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._skip_depth = 0
        self._cur_heading: str | None = None
        self._in_blockquote = False
        self._buf: list[str] = []

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf.clear()
        if not text:
            return
        if self._cur_heading:
            self.blocks.append(f"{self._cur_heading} {text}")
        elif self._in_blockquote:
            self.blocks.append(f"> {text}")
        else:
            self.blocks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            if t not in self._VOID_TAGS:
                self._skip_depth += 1
            return
        if t in self._SKIP_TAGS:
            if t not in self._VOID_TAGS:
                self._skip_depth = 1
            return
        # Skip epub:type="footnote" / "noteref" / "pagebreak" noisy aside tags.
        attr_map = {k.lower(): (v or "").lower() for k, v in attrs}
        epub_type = attr_map.get("epub:type", "")
        if epub_type in ("pagebreak", "noteref", "footnote", "toc"):
            if t not in self._VOID_TAGS:
                self._skip_depth = 1
            return

        if t in self._HEADING_MAP:
            self._flush()
            self._cur_heading = self._HEADING_MAP[t]
        elif t == "blockquote":
            self._flush()
            self._in_blockquote = True
        elif t in self._BLOCK_TAGS:
            self._flush()
        elif t == "br":
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            if t not in self._VOID_TAGS:
                self._skip_depth = max(0, self._skip_depth - 1)
            return
        if t in self._HEADING_MAP:
            self._flush()
            self._cur_heading = None
        elif t == "blockquote":
            self._flush()
            self._in_blockquote = False
        elif t in self._BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._buf.append(data)

    def finish(self) -> str:
        self._flush()
        return "\n\n".join(self.blocks)


def _extract_epub(path: Path) -> tuple[str, str]:
    """Extract EPUB spine chapters cleanly using only Python's standard library."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a valid EPUB archive: {path.name}")

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        opf_path = _locate_epub_opf(zf, names)
        opf_root = ET.fromstring(zf.read(opf_path))
        opf_dir = posixpath.dirname(opf_path)

        # Extract dc:title if present.
        title = ""
        for elem in opf_root.iter():
            if elem.tag.lower().endswith("}title") or elem.tag.lower() == "title":
                if elem.text and elem.text.strip():
                    title = elem.text.strip()
                    break

        manifest: dict[str, tuple[str, str]] = {}
        for item in opf_root.iter():
            if item.tag.lower().endswith("}item") or item.tag.lower() == "item":
                iid = item.attrib.get("id", "")
                href = item.attrib.get("href", "")
                mtype = item.attrib.get("media-type", "")
                props = item.attrib.get("properties", "")
                if iid and href:
                    manifest[iid] = (href, f"{mtype} {props}".lower())

        spine_hrefs: list[str] = []
        for itemref in opf_root.iter():
            if itemref.tag.lower().endswith("}itemref") or itemref.tag.lower() == "itemref":
                idref = itemref.attrib.get("idref", "")
                if idref not in manifest:
                    continue
                href, meta = manifest[idref]
                if "nav" in meta or ("html" not in meta and "xml" not in meta):
                    continue
                clean_href = urllib.parse.unquote(href.split("#", 1)[0])
                full_href = posixpath.normpath(posixpath.join(opf_dir, clean_href)) if opf_dir else clean_href
                if full_href in names:
                    spine_hrefs.append(full_href)

        chapters_md: list[str] = []
        for member in spine_hrefs:
            html_raw = zf.read(member).decode("utf-8", errors="replace")
            parser = _EpubHtmlToMarkdown()
            parser.feed(html_raw)
            md = parser.finish().strip()
            if md:
                chapters_md.append(md)

        return title, "\n\n".join(chapters_md)


def _locate_epub_opf(zf: zipfile.ZipFile, names: set[str]) -> str:
    if "META-INF/container.xml" in names:
        root = ET.fromstring(zf.read("META-INF/container.xml"))
        for elem in root.iter():
            if elem.tag.lower().endswith("}rootfile") or elem.tag.lower() == "rootfile":
                full_path = elem.attrib.get("full-path", "").strip()
                if full_path and full_path in names:
                    return full_path
    for name in sorted(names):
        if name.lower().endswith(".opf"):
            return name
    raise ValueError("EPUB archive is missing an OPF package document.")


def _join_wrapped_lines(lines: list[str]) -> str:
    """Rejoin PDF hard-wrapped lines and heal hyphenated line breaks."""
    out: list[str] = []
    for line in lines:
        if not out:
            out.append(line)
            continue
        prev = out[-1]
        if prev.endswith("-") and not prev.endswith(" -") and line and line[0].islower():
            out[-1] = prev[:-1] + line
        elif re.match(r"^(?:[-*•\u2022]|\d+[.)])\s+", line):
            out.append("\n" + line)
        else:
            out[-1] = prev + " " + line
    return "\n".join(out).strip()
