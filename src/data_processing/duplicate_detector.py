
import re

from collections import defaultdict, Counter
from functools import lru_cache

from datasketch import MinHash, MinHashLSH


# ==========================================
# Text normalization for comparison only
# ==========================================

def normalize_value(value):

    return " ".join(
        str(value or "").casefold().split()
    )


def create_shingles(text, size=3):

    tokens = re.findall(
        r"[\w+#]+(?:[.-][\w+#]+)*",
        text.casefold()
    )

    if not tokens:
        return set()

    if len(tokens) < size:
        return {" ".join(tokens)}

    return {
        " ".join(tokens[i:i + size])
        for i in range(len(tokens) - size + 1)
    }


def jaccard_similarity(a, b):

    if not a or not b:
        return 0.0

    intersection = len(a & b)

    union = len(a) + len(b) - intersection

    return intersection / union


# ==========================================
# Union-Find for duplicate grouping
# ==========================================

class UnionFind:

    def __init__(self):

        self.parent = {}
        self.size = {}

    def find(self, item):

        if item not in self.parent:

            self.parent[item] = item
            self.size[item] = 1

        while self.parent[item] != item:

            self.parent[item] = (
                self.parent[self.parent[item]]
            )

            item = self.parent[item]

        return item

    def union(self, a, b):

        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return False

        if self.size[root_a] < self.size[root_b]:

            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        self.size[root_a] += self.size[root_b]

        return True


# ==========================================
# Job description near-duplicates
# ==========================================

def detect_job_duplicates(
    rows,
    exact_groups,
    threshold=0.85,
    shingle_size=3,
    num_perm=96,
    bands=12,
    rows_per_band=8,
    seed=42
):

    lsh = MinHashLSH(
        num_perm=num_perm,
        params=(bands, rows_per_band)
    )

    uf = UnionFind()

    seen_exact_groups = set()

    stored_texts = {}

    links = []

    stats = Counter()


    @lru_cache(maxsize=256)
    def get_previous_shingles(document_id):

        return create_shingles(
            stored_texts[document_id],
            shingle_size
        )


    for row in rows:

        stats["documents_seen"] += 1

        doc_id = row["document_id"]

        exact_group = exact_groups[doc_id]

        # Compare one representative per exact group.

        if exact_group in seen_exact_groups:

            stats["exact_representatives_skipped"] += 1

            continue

        seen_exact_groups.add(exact_group)

        shingles = create_shingles(
            row["text"],
            shingle_size
        )

        if not shingles:

            stats["empty_shingle_sets"] += 1

            continue

        signature = MinHash(
            num_perm=num_perm,
            seed=seed
        )

        signature.update_batch([
            shingle.encode("utf-8")
            for shingle in shingles
        ])


        # Find likely near-duplicate candidates.

        candidates = sorted(
            lsh.query(signature)
        )

        stats["candidate_pairs"] += len(candidates)


        for candidate_id in candidates:

            # Already connected to the same group.

            if uf.find(doc_id) == uf.find(candidate_id):

                continue

            other_shingles = get_previous_shingles(
                candidate_id
            )

            similarity = jaccard_similarity(
                shingles,
                other_shingles
            )

            stats["verified_pairs"] += 1

            if similarity >= threshold:

                if uf.union(doc_id, candidate_id):

                    links.append({
                        "document_id_a": doc_id,

                        "document_id_b": candidate_id,

                        "similarity": similarity,

                        "method": "minhash_lsh_jaccard"
                    })

                    stats["accepted_links"] += 1


        stored_texts[doc_id] = row["text"]

        lsh.insert(
            doc_id,
            signature
        )

        stats["indexed_representatives"] += 1

        if stats["indexed_representatives"] % 10000 == 0:

            print(
                "Indexed:",
                stats["indexed_representatives"],
                "| Accepted links:",
                stats["accepted_links"],
                flush=True
            )


    get_previous_shingles.cache_clear()

    return links, dict(stats)


# ==========================================
# Synthetic CV near-duplicates
# ==========================================

def detect_cv_duplicates(
    rows,
    skills_threshold=0.80,
    max_year_difference=1
):

    buckets = defaultdict(list)

    uf = UnionFind()

    links = []

    stats = Counter()


    for row in rows:

        stats["documents_seen"] += 1

        doc_id = row["document_id"]

        # Compare meaningful profile attributes.

        key = (
            normalize_value(row["role"]),
            normalize_value(row["seniority"]),
            normalize_value(row["industry"]),
            normalize_value(row["education"])
        )

        years = int(row["years_experience"])

        skills = {
            normalize_value(skill)
            for skill in row["skills"]
            if normalize_value(skill)
        }

        if not all(key) or not skills:

            stats["incomplete_profiles"] += 1

            continue


        for other_id, other_years, other_skills in buckets[key]:

            if abs(years - other_years) > max_year_difference:

                continue

            if uf.find(doc_id) == uf.find(other_id):

                continue

            similarity = jaccard_similarity(
                skills,
                other_skills
            )

            stats["verified_pairs"] += 1

            if similarity >= skills_threshold:

                if uf.union(doc_id, other_id):

                    links.append({
                        "document_id_a": doc_id,

                        "document_id_b": other_id,

                        "similarity": similarity,

                        "method": "structured_cv_similarity"
                    })

                    stats["accepted_links"] += 1


        buckets[key].append((
            doc_id,
            years,
            skills
        ))


    stats["profile_buckets"] = len(buckets)

    return links, dict(stats)
