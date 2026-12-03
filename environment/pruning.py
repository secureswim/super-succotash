"""Conservative prompt pruning for an A2 measurement using question text only."""
import re

TABLE_START = re.compile(r"(?im)^CREATE TABLE\s+(?:IF NOT EXISTS\s+)?(\w+)")
REFERENCES = re.compile(r"(?i)\bREFERENCES\s+(\w+)")


def prune_schema(schema, question, anchors):
    """Keep tables whose manually reviewed aliases match and their foreign-key targets.

    With no matches, keep the full schema. Anchors map table names to lists of phrases.
    """
    starts = list(TABLE_START.finditer(schema))
    if not starts:
        return schema
    blocks = {
        match[1]: schema[match.start():starts[i + 1].start() if i + 1 < len(starts) else len(schema)]
        for i, match in enumerate(starts)
    }
    keep = {
        table for table, phrases in anchors.items() if table in blocks
        and any(re.search(r"\b" + re.escape(p) + r"\b", question, re.I) for p in phrases if p)
    }
    if not keep:
        return schema
    while True:
        expanded = keep | {ref for table in keep for ref in REFERENCES.findall(blocks[table]) if ref in blocks}
        if expanded == keep:
            break
        keep = expanded
    return schema[:starts[0].start()] + "".join(block for table, block in blocks.items() if table in keep)
