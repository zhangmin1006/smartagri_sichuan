"""In-place editing helpers for the legacy Word documents.

python-docx can create documents but has no API for replacing a paragraph,
rebuilding a table in place or inserting content mid-document. These helpers
do that while keeping the existing styles, so an updated document still looks
like the original.
"""
from __future__ import annotations

import copy

from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


class Editor:
    def __init__(self, doc):
        self.doc = doc
        self.log = []

    # ---- finding -------------------------------------------------------
    def paragraphs(self):
        return [Paragraph(p, self.doc) for p in self.doc.element.body.iter(qn("w:p"))
                if p.getparent() is self.doc.element.body]

    def find(self, prefix, required=True):
        """First body paragraph whose text starts with `prefix`."""
        for p in self.paragraphs():
            if p.text.strip().startswith(prefix):
                return p
        if required:
            raise KeyError(f"paragraph not found: {prefix[:70]!r}")
        return None

    def find_all(self, prefix):
        return [p for p in self.paragraphs() if p.text.strip().startswith(prefix)]

    def table_after(self, par):
        el = par._p.getnext()
        while el is not None and el.tag != qn("w:tbl"):
            if el.tag == qn("w:p") and Paragraph(el, self.doc).text.strip():
                break
            el = el.getnext()
        if el is None or el.tag != qn("w:tbl"):
            raise KeyError(f"no table after: {par.text[:60]!r}")
        return Table(el, self.doc)

    def table_with_header(self, *cells):
        for t in self.doc.tables:
            head = [c.text.strip() for c in t.rows[0].cells]
            if all(i < len(head) and head[i].startswith(c) for i, c in enumerate(cells)):
                return t
        raise KeyError(f"no table with header {cells}")

    # ---- text ----------------------------------------------------------
    @staticmethod
    def _set_runs(par, text):
        runs = par.runs
        if not runs:
            par.add_run(text)
            return
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)

    def set(self, par_or_prefix, text):
        par = self.find(par_or_prefix) if isinstance(par_or_prefix, str) else par_or_prefix
        self._set_runs(par, text)
        self.log.append(("set", text[:60]))
        return par

    def delete(self, par):
        par._p.getparent().remove(par._p)

    def insert_after(self, anchor, text, style=None, bold=False, italic=False):
        """Insert a paragraph after a paragraph or table; returns it."""
        new = self.doc.add_paragraph(text, style=style)
        if bold or italic:
            for r in new.runs:
                r.bold, r.italic = bold or None, italic or None
        el = anchor._p if isinstance(anchor, Paragraph) else anchor._tbl
        el.addnext(new._p)
        return new

    def insert_many(self, anchor, items):
        """items: (text, style) or ('TABLE', header, rows, style_source_table)."""
        last = anchor
        for it in items:
            if it[0] == "TABLE":
                last = self.insert_table_after(last, it[1], it[2], it[3] if len(it) > 3 else None)
            else:
                text, style = it[0], (it[1] if len(it) > 1 else None)
                last = self.insert_after(last, text, style)
        return last

    # ---- tables --------------------------------------------------------
    @staticmethod
    def _set_cell(cell, text):
        pars = cell.paragraphs
        Editor._set_runs(pars[0], str(text))
        for p in pars[1:]:
            p._p.getparent().remove(p._p)

    def fill_table(self, table, header, rows):
        """Rewrite a table in place. Keeps row formatting when column counts
        match; otherwise rebuilds with the same table style."""
        ncols = len(table.rows[0].cells)
        if ncols != len(header):
            new = self._new_table(header, rows, table)
            table._tbl.addnext(new._tbl)
            table._tbl.getparent().remove(table._tbl)
            return new
        body_rows = table.rows[1:]
        template = copy.deepcopy((body_rows[-1] if body_rows else table.rows[0])._tr)
        for r in body_rows[len(rows):]:
            table._tbl.remove(r._tr)
        while len(table.rows) - 1 < len(rows):
            table._tbl.append(copy.deepcopy(template))
        for i, h in enumerate(header):
            self._set_cell(table.rows[0].cells[i], h)
        for ri, row in enumerate(rows, start=1):
            cells = table.rows[ri].cells
            for ci, val in enumerate(row):
                self._set_cell(cells[ci], val)
        return table

    def _new_table(self, header, rows, like=None):
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        try:
            t.style = like.style if like is not None and like.style is not None else "Table Grid"
        except Exception:
            t.style = "Table Grid"
        for i, h in enumerate(header):
            t.rows[0].cells[i].text = str(h)
            for r in t.rows[0].cells[i].paragraphs[0].runs:
                r.bold = True
        for ri, row in enumerate(rows, start=1):
            for ci, val in enumerate(row):
                t.rows[ri].cells[ci].text = str(val)
        return t

    def insert_table_after(self, anchor, header, rows, like=None):
        like = like or (self.doc.tables[0] if self.doc.tables else None)
        t = self._new_table(header, rows, like)
        el = anchor._p if isinstance(anchor, Paragraph) else anchor._tbl
        el.addnext(t._tbl)
        return t

    def delete_table(self, table):
        table._tbl.getparent().remove(table._tbl)

    def remove_drawings_before(self, par, max_back=3):
        """Delete image-only paragraphs immediately preceding `par`."""
        el = par._p.getprevious()
        n = 0
        while el is not None and n < max_back:
            prev = el.getprevious()
            if el.tag == qn("w:p") and el.findall(".//" + qn("w:drawing")):
                el.getparent().remove(el)
            elif el.tag == qn("w:p") and not Paragraph(el, self.doc).text.strip():
                pass
            else:
                break
            el, n = prev, n + 1


def body_order(doc):
    """(kind, object) for body children in order."""
    out = []
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:p"):
            out.append(("p", Paragraph(el, doc)))
        elif el.tag == qn("w:tbl"):
            out.append(("t", Table(el, doc)))
    return out
