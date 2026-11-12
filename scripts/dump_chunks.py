"""Print chunks of a document (page, heading, text) for golden-set authoring."""
import sys

from indic_rag.chunking import load_chunks
from indic_rag.config import get_settings

doc = sys.argv[1]
pages = [int(x) for x in sys.argv[2].split("-")] if len(sys.argv) > 2 else None
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
for c in load_chunks(get_settings().chunks_dir):
    if c.doc_id != doc:
        continue
    if pages and not (c.page_start <= pages[1] and c.page_end >= pages[0]):
        continue
    head = " > ".join(c.heading_path[-2:])
    print(f"=== {c.chunk_id} p{c.page_start}-{c.page_end} [{head}]")
    print(c.text[:limit])
    print()
