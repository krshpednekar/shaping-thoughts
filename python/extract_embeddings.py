"""
extract_embeddings.py
=====================
Step 1 of the "Shapes of Thoughts" pipeline.

Reads all .md files in your Obsidian vault, generates text embeddings via
OpenAI (or a free local model via sentence-transformers), reduces them to
3D with UMAP, detects edges, asks an LLM to label each edge, then saves
graph.json ready for the visualizer.

Usage
-----
  # With OpenAI (best quality):
  python extract_embeddings.py --vault /path/to/vault --openai-key sk-...

  # Fully local / free (uses sentence-transformers + ollama for labels):
  python extract_embeddings.py --vault /path/to/vault --local

  # Use the included sample vault:
  python extract_embeddings.py --vault ../sample_vault --local

Output
------
  ../web/graph.json   — loaded by the visualizer
"""

import os, re, json, argparse, math
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────

def read_vault(vault_path: str) -> list[dict]:
    """Return list of {id, title, body} for every .md file."""
    notes = []
    for md in Path(vault_path).rglob("*.md"):
        body = md.read_text(encoding="utf-8", errors="ignore")
        title = md.stem.replace("_", " ").replace("-", " ").title()
        notes.append({"id": md.stem, "title": title, "body": body, "path": str(md)})
    print(f"[OK] Found {len(notes)} notes")
    return notes


def get_embeddings_openai(texts: list[str], api_key: str) -> list[list[float]]:
    """Call OpenAI text-embedding-3-small."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [d.embedding for d in resp.data]


def get_embeddings_local(texts: list[str]) -> list[list[float]]:
    """Use sentence-transformers (runs fully offline after first download)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return vecs.tolist()


def reduce_to_3d(embeddings: list[list[float]]) -> list[list[float]]:
    """UMAP → 3 dimensions.  Falls back to PCA if umap not installed."""
    import numpy as np
    arr = np.array(embeddings)
    try:
        import umap
        reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=min(15, len(arr)-1))
        coords = reducer.fit_transform(arr)
    except ImportError:
        print("[!] umap-learn not found, using PCA instead (less accurate)")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=3, random_state=42)
        coords = pca.fit_transform(arr)

    # Normalise to [-1, 1] range
    for i in range(3):
        col = coords[:, i]
        mn, mx = col.min(), col.max()
        coords[:, i] = 2 * (col - mn) / (mx - mn + 1e-9) - 1

    return coords.tolist()


def cosine_similarity(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    na  = math.sqrt(sum(x*x for x in a))
    nb  = math.sqrt(sum(x*x for x in b))
    return dot / (na * nb + 1e-9)


def build_edges(notes, embeddings, threshold=0.45, max_edges_per_node=4):
    """Connect notes whose embeddings are cosine-similar above threshold."""
    n = len(notes)
    scores = []
    for i in range(n):
        for j in range(i+1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if sim >= threshold:
                scores.append((sim, i, j))

    # Also add explicit [[wikilinks]] found in the text
    id_map = {note["id"]: idx for idx, note in enumerate(notes)}
    wiki_edges = set()
    for idx, note in enumerate(notes):
        for link in re.findall(r'\[\[([^\]]+)\]\]', note["body"]):
            link_id = link.replace(" ", "_").lower()
            for candidate_id, candidate_idx in id_map.items():
                if candidate_id.lower() == link_id and candidate_idx != idx:
                    pair = (min(idx, candidate_idx), max(idx, candidate_idx))
                    wiki_edges.add(pair)

    # Limit semantic edges to top-k per node
    from collections import defaultdict
    edge_count = defaultdict(int)
    filtered = []
    scores.sort(reverse=True)
    for sim, i, j in scores:
        if edge_count[i] < max_edges_per_node and edge_count[j] < max_edges_per_node:
            filtered.append((i, j, sim))
            edge_count[i] += 1
            edge_count[j] += 1

    # Merge with wikilinks (sim=1.0 placeholder)
    existing = {(i,j) for i,j,_ in filtered}
    for i,j in wiki_edges:
        if (i,j) not in existing:
            filtered.append((i, j, 1.0))

    print(f"[OK] Built {len(filtered)} edges")
    return filtered


def label_edge_openai(note_a, note_b, api_key: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    prompt = (
        f'In 5 words or fewer, describe how these two concepts relate:\n'
        f'A: {note_a["title"]} — {note_a["body"][:200]}\n'
        f'B: {note_b["title"]} — {note_b["body"][:200]}\n'
        f'Response (5 words max):'
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        max_tokens=20,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip().strip('"')


def label_edge_local(note_a, note_b) -> str:
    """Simple keyword-overlap fallback when no LLM is available."""
    stop = {"the","a","an","is","are","of","in","and","or","to","it","for",
            "this","that","be","with","from","by","on","as","at","its"}
    def keywords(text):
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        return set(w for w in words if w not in stop)
    shared = keywords(note_a["body"]) & keywords(note_b["body"])
    top = sorted(shared, key=lambda w: note_a["body"].lower().count(w) +
                                       note_b["body"].lower().count(w), reverse=True)
    if top:
        return " & ".join(top[:3])
    return "related concepts"


def label_edges(notes, edges, api_key=None, local=False):
    labels = []
    total = len(edges)
    for k, (i, j, sim) in enumerate(edges):
        print(f"  labelling edge {k+1}/{total} ...", end="\r")
        if local or not api_key:
            label = label_edge_local(notes[i], notes[j])
        else:
            try:
                label = label_edge_openai(notes[i], notes[j], api_key)
            except Exception as e:
                label = label_edge_local(notes[i], notes[j])
        labels.append(label)
    print(f"\n[OK] Labelled {total} edges")
    return labels


def topology_distributed(coords):
    """As-is from UMAP/PCA — organic, distributed layout."""
    return coords


def topology_radial(coords, notes):
    """Nodes arranged on concentric spherical shells by degree."""
    import numpy as np
    # use index as proxy for 'importance'
    n = len(coords)
    result = []
    for i, (x,y,z) in enumerate(coords):
        r = 0.3 + 0.7 * (i / n)
        phi   = math.acos(max(-1, min(1, z / (math.sqrt(x**2+y**2+z**2)+1e-9))))
        theta = math.atan2(y, x)
        result.append([r*math.sin(phi)*math.cos(theta),
                        r*math.sin(phi)*math.sin(theta),
                        r*math.cos(phi)])
    return result


def topology_grid(coords, notes):
    """Force nodes onto a 3D grid."""
    n = len(notes)
    side = math.ceil(n ** (1/3))
    result = []
    for i in range(n):
        x = (i % side) / side * 2 - 1
        y = ((i // side) % side) / side * 2 - 1
        z = (i // (side*side)) / side * 2 - 1
        result.append([x, y, z])
    return result


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Shapes of Thoughts — embedding pipeline")
    parser.add_argument("--vault",      default="../sample_vault", help="Path to Obsidian vault")
    parser.add_argument("--openai-key", default=None,              help="OpenAI API key")
    parser.add_argument("--local",      action="store_true",        help="Use local models only")
    parser.add_argument("--threshold",  type=float, default=0.40,  help="Edge cosine threshold")
    parser.add_argument("--output",     default="../web/graph.json",help="Output path")
    args = parser.parse_args()

    api_key = args.openai_key or os.environ.get("OPENAI_API_KEY")
    use_local = args.local or not api_key

    # 1. Read notes
    notes = read_vault(args.vault)
    if not notes:
        print("No .md files found. Point --vault at your Obsidian folder.")
        return

    texts = [f"{n['title']}\n\n{n['body']}" for n in notes]

    # 2. Embed
    print("[INFO] Generating embeddings ...")
    if use_local:
        embeddings = get_embeddings_local(texts)
    else:
        embeddings = get_embeddings_openai(texts, api_key)

    # 3. Reduce to 3D
    print("[INFO] Reducing to 3D ...")
    coords_distributed = reduce_to_3d(embeddings)
    coords_radial       = topology_radial(coords_distributed, notes)
    coords_grid         = topology_grid(coords_distributed, notes)

    # 4. Build edges
    edges = build_edges(notes, embeddings, threshold=args.threshold)

    # 5. Label edges
    print("[INFO] Labelling edges ...")
    labels = label_edges(notes, edges, api_key=api_key, local=use_local)

    # 6. Assemble graph.json
    graph = {
        "nodes": [
            {
                "id":    n["id"],
                "title": n["title"],
                "body":  n["body"][:400],
                "coords": {
                    "distributed": coords_distributed[i],
                    "radial":       coords_radial[i],
                    "grid":         coords_grid[i],
                }
            }
            for i, n in enumerate(notes)
        ],
        "edges": [
            {
                "source":     edges[k][0],
                "target":     edges[k][1],
                "similarity": round(edges[k][2], 3),
                "label":      labels[k],
            }
            for k in range(len(edges))
        ]
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(graph, indent=2))
    print(f"\n[OK] Saved to {out.resolve()}")
    print(f"    {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")
    print("\nNext step: open web/index.html in your browser (or run: python -m http.server 8080 inside web/)")


if __name__ == "__main__":
    main()
