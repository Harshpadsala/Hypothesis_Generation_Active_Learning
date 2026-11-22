"""Reader for the NCBI Disease corpus in PubTator format
(NCBItrainset_corpus.txt, NCBIdevelopset_corpus.txt, NCBItestset_corpus.txt).

File layout: documents separated by blank lines; each document is
    PMID|t|title
    PMID|a|abstract
    PMID<TAB>start<TAB>end<TAB>mention<TAB>type<TAB>concept_id
    ...
Offsets are character positions in  title + " " + abstract.
"""

import pandas as pd


def read_pubtator(path):
    """Return a list of documents: dicts with pmid, title, abstract, text, mentions."""
    docs, doc = [], None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():                 # blank line = end of document
                if doc:
                    docs.append(doc)
                doc = None
                continue
            if "|t|" in line[:30]:
                pmid, _, title = line.split("|", 2)
                doc = {"pmid": pmid, "title": title, "abstract": "", "mentions": []}
            elif "|a|" in line[:30]:
                doc["abstract"] = line.split("|", 2)[2]
            else:
                parts = line.split("\t")
                if len(parts) < 6:               # skip malformed lines
                    continue
                pmid, start, end, mention, mtype, cid = parts[:6]
                doc["mentions"].append({
                    "start": int(start), "end": int(end),
                    "mention": mention, "type": mtype, "concept_id": cid.strip(),
                })
    if doc:
        docs.append(doc)
    for d in docs:
        d["text"] = d["title"] + " " + d["abstract"]
    return docs


def mentions_table(docs, split_name=None):
    """One row per mention, with the concept IDs split into a list.

    '|' separates the concepts of a composite mention ("breast and ovarian cancer");
    '+' joins a combination concept. Both are expanded into `concept_list`.
    """
    rows = []
    for d in docs:
        for m in d["mentions"]:
            ids = [x.strip() for part in m["concept_id"].split("|") for x in part.split("+")]
            rows.append({
                "split": split_name, "pmid": d["pmid"], **m,
                "concept_list": ids,
                "is_composite": len(ids) > 1,
                "offset_ok": d["text"][m["start"]:m["end"]] == m["mention"],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    # usage: python ncbi_disease_reader.py NCBItrainset_corpus.txt NCBIdevelopset_corpus.txt NCBItestset_corpus.txt
    names = ["train", "dev", "test"]
    for name, path in zip(names, sys.argv[1:]):
        docs = read_pubtator(path)
        df = mentions_table(docs, name)
        df.to_csv(f"ncbi_disease_{name}.csv", index=False)
        print(f"{name}: {len(docs)} docs, {len(df)} mentions, "
              f"{df['is_composite'].sum()} composite, "
              f"{(~df['offset_ok']).sum()} offset mismatches")
