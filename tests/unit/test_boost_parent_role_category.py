"""A boosted category covers every call of its role, and only that role's calls."""
import pytest

from backend.shared.boost_manager import CATEGORY_PREFIXES, boost_manager


@pytest.mark.parametrize("task_id, category", [
    ("agg_sub1_001", "agg_sub1"),
    ("agg_sub10_004", "agg_sub10"),
    ("agg_sub1_005_retry", "agg_sub1"),
    ("agg_sub2_005_retry1", "agg_sub2"),
    ("agg_val_002_batch_retry", "agg_val"),
    ("agg_val_002_json_retry", "agg_val"),
    ("agg_sub1_direct_answer_001", "agg_sub1"),
    ("agg_sub1_director_solution_003", "agg_sub1"),
    ("agg_val_director_verify_003", "agg_val"),
    ("comp_writer_003_fallback", "comp_writer"),
    ("comp_hp_003_integrity", "comp_hp"),
    ("critique_sub1_002", "comp_hp"),
    ("critique_val_002_retry", "comp_val"),
    ("leanoj_path_001", "leanoj_final"),
])
def test_role_calls_resolve_to_their_category(task_id, category):
    assert boost_manager._extract_role_prefix(task_id) == category


@pytest.mark.parametrize("task_id", [
    "proof_form_001", "proof_id_001_retry", "leanoj_final_review_001", "leanoj_brainstorm_prune_001",
])
def test_unlisted_helper_calls_join_no_category(task_id):
    assert boost_manager._extract_role_prefix(task_id) not in CATEGORY_PREFIXES
