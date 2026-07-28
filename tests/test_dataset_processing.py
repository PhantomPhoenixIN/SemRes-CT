from semres_ct.data.splitting import (
    assert_content_disjoint,
    assert_problem_disjoint,
    assign_content_disjoint_splits,
    assign_problem_splits,
    create_directed_examples,
)


def test_problem_split_is_deterministic_and_disjoint() -> None:
    ids = [f"p{index}" for index in range(100)]
    first = assign_problem_splits(ids, seed=7)
    second = assign_problem_splits(reversed(ids), seed=7)
    assert first == second
    assert set(first) == set(ids)
    assert set(first.values()) == {"train", "validation", "test"}


def test_directions_share_the_problem_split() -> None:
    records = [
        {
            "problem_id": "p1",
            "solutions": {"java": ["J"], "python": ["P"], "cpp": ["C"]},
        }
    ]
    examples = create_directed_examples(records, {"p1": "test"})
    assert len(examples) == 6
    assert {example.split for example in examples} == {"test"}
    assert_problem_disjoint(examples)


def test_duplicate_programs_are_grouped_before_splitting() -> None:
    records = [
        {
            "problem_id": "p1",
            "solutions": {"java": ["same"], "python": ["a"], "cpp": ["b"]},
        },
        {
            "problem_id": "p2",
            "solutions": {"java": [" same "], "python": ["c"], "cpp": ["d"]},
        },
        {
            "problem_id": "p3",
            "solutions": {"java": ["other"], "python": ["e"], "cpp": ["f"]},
        },
    ]
    assignments, duplicate_groups = assign_content_disjoint_splits(
        records, train_fraction=0.34, validation_fraction=0.33
    )
    assert assignments["p1"] == assignments["p2"]
    assert ["p1", "p2"] in duplicate_groups
    examples = create_directed_examples(records, assignments)
    assert_content_disjoint(examples)
