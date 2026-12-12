
import numpy as np
import pandas as pd


def allocate_integer_targets(total, ratios):

    raw_targets = total * ratios

    targets = np.floor(
        raw_targets
    ).astype(int)

    remaining = total - targets.sum()

    order = np.argsort(
        -(raw_targets - targets),
        kind="stable"
    )

    targets[order[:remaining]] += 1

    return targets


def assign_groups(
    documents,
    split_ratios,
    seed=42
):

    split_names = list(split_ratios.keys())

    ratios = np.array(
        list(split_ratios.values()),
        dtype=float
    )

    if not np.isclose(ratios.sum(), 1.0):

        raise ValueError(
            "Split ratios must sum to 1."
        )

    if np.any(ratios <= 0):

        raise ValueError(
            "Split ratios must be positive."
        )

    if documents.empty:

        raise ValueError(
            "No documents provided."
        )

    rng = np.random.default_rng(seed)


    # ======================================
    # Group sizes
    # ======================================

    group_sizes = (
        documents.groupby("duplicate_group_id")
        .size()
        .sort_index()
    )

    group_ids = group_sizes.index

    sizes = group_sizes.to_numpy(
        dtype=np.int64
    )


    # ======================================
    # Role distribution inside each group
    # ======================================

    role_counts = pd.crosstab(

        documents["duplicate_group_id"],

        documents["primary_role"]

    ).reindex(
        group_ids,
        fill_value=0
    )


    # ======================================
    # Freshness distribution per group
    # ======================================

    date_counts = pd.crosstab(

        documents["duplicate_group_id"],

        documents["freshness_bucket"]

    ).reindex(
        group_ids,
        fill_value=0
    )


    role_matrix = role_counts.to_numpy(
        dtype=np.int64
    )

    date_matrix = date_counts.to_numpy(
        dtype=np.int64
    )


    # ======================================
    # Combined feature matrix
    # ======================================

    features = np.column_stack([

        sizes,

        role_matrix,

        date_matrix

    ])


    total_targets = allocate_integer_targets(

        len(documents),

        ratios

    )


    targets = (

        ratios[:, None]

        * features.sum(axis=0)[None, :]

    )

    targets[:, 0] = total_targets


    current = np.zeros_like(targets)


    # Balance total size, roles and freshness.

    feature_weights = np.concatenate([

        np.array([4.0]),

        np.full(
            role_matrix.shape[1],
            2.0
        ),

        np.full(
            date_matrix.shape[1],
            1.0
        )

    ])


    scales = np.maximum(
        targets,
        1.0
    )


    # ======================================
    # Process large and rare-role groups
    # ======================================

    role_totals = role_matrix.sum(
        axis=0
    )

    rarity = np.where(

        role_matrix > 0,

        role_totals[None, :],

        np.inf

    ).min(axis=1)


    random_ties = rng.random(
        len(group_ids)
    )


    order = np.lexsort((

        random_ties,

        rarity,

        -sizes

    ))


    assignments = {}


    # ======================================
    # Allocate entire groups to splits
    # ======================================

    for position in order:

        vector = features[position]

        active = np.flatnonzero(vector)

        values = vector[active]

        before = (
            current[:, active]
            - targets[:, active]
        )


        # Change in weighted allocation error.

        costs = (

            (
                2 * before * values
                + values ** 2
            )

            * feature_weights[active]

            / scales[:, active]

        ).sum(axis=1)


        # Prefer splits that have enough space.

        remaining = (

            total_targets
            - current[:, 0]

        )

        feasible = np.flatnonzero(

            remaining >= sizes[position]

        )


        if len(feasible):

            candidates = feasible

        else:

            overflow = np.maximum(

                0,

                sizes[position] - remaining

            )

            candidates = np.flatnonzero(

                overflow == overflow.min()

            )


        candidate_costs = costs[candidates]

        best_candidates = candidates[
            np.isclose(

                candidate_costs,

                candidate_costs.min(),

                rtol=0,

                atol=1e-10

            )
        ]


        selected = int(
            rng.choice(best_candidates)
        )


        assignments[group_ids[position]] = (
            split_names[selected]
        )


        current[selected] += vector


    return assignments
