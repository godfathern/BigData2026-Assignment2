"""Draw the schema graph of the 8 tables (Question 1) from SCHEMA.md with Graphviz.

Each table is a node listing its primary key (PK), foreign keys (FK) and row time; the header gives
the table's total number of columns (all of them are described in SCHEMA.md).
Each foreign key is an edge from the FK column to the primary key it references.

Usage:  python scripts/schema_graph.py [--schema SCHEMA.md] [--out docs/schema_graph]
Writes <out>.dot and, if Graphviz `dot` is installed, <out>.png, <out>.pdf and <out>.svg.
"""
import argparse
import re
import shutil
import subprocess
from pathlib import Path

ORDER = ["Users", "Repositories", "PullRequests", "Issues", "IssueComments",
         "PRReviews", "PRReviewComments", "Pushes"]
COLORS = {"PK": "#1f4e79", "FK": "#8a3b12", "TIME": "#2e6b30"}


def parse_schema(path):
    """Return {table: [(column, type, key_text), ...]} from the SCHEMA.md tables."""
    tables, current = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\w+)\s*$", line)
        if m:
            current = m.group(1)
            tables[current] = []
            continue
        m = re.match(r"^\| `(\w+)` \| (\w+) \| ([^|]*) \|", line)
        if current and m:
            tables[current].append((m.group(1), m.group(2), m.group(3).strip()))
    return tables


def key_info(tables):
    """Primary key per table and the list of FK edges (table, column, referenced table)."""
    pks, fks = {}, []
    for t, cols in tables.items():
        for col, _, key in cols:
            if key == "PK":
                pks[t] = col
            m = re.match(r"FK → (\w+)", key)
            if m:
                fks.append((t, col, m.group(1)))
    return pks, fks


def node_label(table, cols):
    rows = [f'<TR><TD COLSPAN="2" BGCOLOR="#dbe5f1"><B>{table}</B> ({len(cols)} columns)</TD></TR>']
    for col, typ, key in cols:
        if key == "PK":
            tag, color = "PK", COLORS["PK"]
        elif key.startswith("FK"):
            tag, color = "FK", COLORS["FK"]
            if "known only later" in key:
                tag = "FK*"
        elif "row time" in key:
            tag, color = "row time", COLORS["TIME"]
        else:
            continue
        name = f"<U>{col}</U>" if tag == "PK" else col
        rows.append(f'<TR><TD ALIGN="LEFT" PORT="{col}_in"><FONT COLOR="{color}">{name}</FONT></TD>'
                    f'<TD ALIGN="LEFT" PORT="{col}"><FONT COLOR="{color}" POINT-SIZE="10">{tag}</FONT></TD></TR>')
    return '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">' + "".join(rows) + "</TABLE>>"


def build_dot(tables):
    pks, fks = key_info(tables)
    out = ["digraph schema {",
           '  graph [rankdir=LR, fontname="Helvetica", nodesep=0.5, ranksep=1.3, '
           'label="Assignment 2 schema: 8 tables, %d foreign keys (FK -> referenced PK). '
           'FK* = known only later; row time = column that sets when a row exists. '
           'Each box shows keys and row time only; all columns are in SCHEMA.md.", '
           'labelloc=b, fontsize=12];' % len(fks),
           '  node [shape=plaintext, fontname="Helvetica", fontsize=11];',
           '  edge [fontname="Helvetica", fontsize=9, color="#555555", arrowsize=0.7];']
    for t in ORDER:
        out.append(f"  {t} [label={node_label(t, tables[t])}];")
    for t, col, ref in fks:
        # edges leave from the right edge of the FK row and enter the left edge of the PK row;
        # a self-reference loops around the right side of its table
        head = f"{pks[ref]}:e" if t == ref else f"{pks[ref]}_in:w"
        style = ', style=dashed' if t == ref else ""
        out.append(f'  {t}:{col}:e -> {ref}:{head} [tooltip="{t}.{col} -> {ref}.{pks[ref]}"{style}];')
    out.append("}")
    return "\n".join(out) + "\n", pks, fks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--schema", default="SCHEMA.md")
    ap.add_argument("--out", default="docs/schema_graph")
    args = ap.parse_args()
    tables = parse_schema(args.schema)
    missing = [t for t in ORDER if t not in tables]
    if missing:
        raise SystemExit(f"tables not found in {args.schema}: {missing}")
    dot, pks, fks = build_dot(tables)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".dot").write_text(dot, encoding="utf-8")
    print(f"{len(pks)} tables, {len(fks)} foreign keys")
    for t, col, ref in fks:
        print(f"  {t}.{col} -> {ref}.{pks[ref]}")
    if shutil.which("dot"):
        for fmt in ("png", "pdf", "svg"):
            args_ = ["dot", f"-T{fmt}", str(out.with_suffix(".dot")), "-o", str(out.with_suffix("." + fmt))]
            if fmt == "png":
                args_.insert(1, "-Gdpi=200")
            subprocess.run(args_, check=True)
        print(f"wrote {out}.dot/.png/.pdf/.svg")
    else:
        print(f"wrote {out}.dot (install Graphviz to render it)")


if __name__ == "__main__":
    main()
