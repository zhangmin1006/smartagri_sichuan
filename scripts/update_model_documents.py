"""Update the legacy model Word documents in place from current outputs.

Run from the repository root after a full rerun:
    python scripts/update_model_documents.py [--out-dir DIR] [--only NAME ...]

The five documents were written for model version 0.2-0.3 and have no
generator of their own. This script edits them in place: it inserts a
version status section, regenerates every table that has a reproducible
producer, and rewrites the prose that interprets those tables. Figures in
the documents come from `docupdate.facts`, which reads only files on disk.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from docx import Document

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from docupdate.docx_edit import Editor  # noqa: E402
from docupdate.facts import Facts  # noqa: E402

WORKSPACE = HERE.parents[1]
DOCS = {
    "results": ("Sichuan_SmartAgri_Results_and_Implications.docx", "docupdate.results_doc"),
    "method": ("Sichuan_SmartAgri_Methodology_Section.docx", "docupdate.method_doc"),
    "detailed": ("Sichuan_SmartAgri_Detailed_Model_ABM_SD_CLD_Results.docx", "docupdate.detailed_doc"),
    "spec": ("Sichuan_SmartAgri_ABM-SD_Model_Design_and_Technical_Specification_v0.2.docx", "docupdate.spec_doc"),
    "audit": ("Sichuan_SmartAgri_Data_and_Model_Audit_and_Data_Needs.docx", "docupdate.audit_doc"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write updated copies here instead of in place")
    ap.add_argument("--source-dir", type=Path, default=WORKSPACE)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    F = Facts()
    for key, (name, module) in DOCS.items():
        if args.only and key not in args.only:
            continue
        src = args.source_dir / name
        doc = Document(src)
        E = Editor(doc)
        importlib.import_module(module).update(E, F)
        # Round-11 proofreading fixes for legacy text the first pass missed.
        try:
            fixes = importlib.import_module(module.replace("_doc", "_fixes"))
        except ModuleNotFoundError:
            fixes = None
        if fixes is not None:
            fixes.update(E, F)
        dest = (args.out_dir / name) if args.out_dir else (WORKSPACE / name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        doc.save(dest)
        print(f"updated {key}: {dest}")


if __name__ == "__main__":
    main()
