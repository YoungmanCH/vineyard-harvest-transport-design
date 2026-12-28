"""Skip the tests of parts that are not in this repository (plotting, animation, development harness, other experiments' settings)."""
import pytest

NOT_INCLUDED = {
    "test_frames_and_colors_show_the_attached_robot", "test_animation_draws_ground_crates_only_when_present", "test_animation_adds_the_attached_legend_only_when_a_robot_is_attached",
    "test_choose_rejects_a_run_with_a_crate_in_the_way_on_the_headland", "test_the_harness_shows_the_monitor_the_state_before_the_first_move", "test_new_phases_have_a_colour_and_a_label",
    "test_method_catalog_is_single_source", "test_only_exp003_has_breaks_on", "test_output_formats_are_per_experiment_default_off", "test_each_experiment_owns_its_files", "test_each_experiment_loads_its_own_setup",
    "test_track_captures_pursuit_staircase", "test_exp005_registers_oracle_reject",
}


def pytest_collection_modifyitems(items):
    for item in items:
        if getattr(item, "originalname", item.name) in NOT_INCLUDED:
            item.add_marker(pytest.mark.skip(reason="tests a part that is not in this repository"))
