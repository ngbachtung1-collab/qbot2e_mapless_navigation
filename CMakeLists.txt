cmake_minimum_required(VERSION 3.8)
project(qbot2e_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(gz_gui_vendor REQUIRED)
find_package(gz-gui8 REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Core)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/QbotObservation.msg"
  DEPENDENCIES std_msgs
)

qt5_add_resources(QBOT_TELEOP_EVENT_OBSERVER_QRC src/qbot_teleop_event_observer.qrc)
add_library(QbotTeleopEventObserver SHARED src/qbot_teleop_event_observer.cc ${QBOT_TELEOP_EVENT_OBSERVER_QRC})
target_link_libraries(QbotTeleopEventObserver gz-gui8::gz-gui8)
install(TARGETS QbotTeleopEventObserver LIBRARY DESTINATION lib/${PROJECT_NAME})
set(QBOT_TELEOP_RECORDING_ENABLED false)
configure_file(gui/teleop.config.in ${CMAKE_CURRENT_BINARY_DIR}/teleop.config @ONLY)
set(QBOT_TELEOP_RECORDING_ENABLED true)
configure_file(gui/teleop.config.in ${CMAKE_CURRENT_BINARY_DIR}/teleop_recording.config @ONLY)
configure_file(gui/teleop_key_cycle_test.config.in ${CMAKE_CURRENT_BINARY_DIR}/teleop_key_cycle_test.config @ONLY)
configure_file(gui/teleop_chord_test.config.in ${CMAKE_CURRENT_BINARY_DIR}/teleop_chord_test.config @ONLY)

install(
  DIRECTORY launch worlds models params gui
  DESTINATION share/${PROJECT_NAME}
  PATTERN "*.in" EXCLUDE
)

install(
  DIRECTORY dataset/scenario_design/results/handoff_approved
  DESTINATION share/${PROJECT_NAME}/dataset/scenario_design/results
)
install(
  DIRECTORY dataset/scenario_design/generated_contact_v2
  DESTINATION share/${PROJECT_NAME}/dataset/scenario_design
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/teleop.config
              ${CMAKE_CURRENT_BINARY_DIR}/teleop_recording.config
              ${CMAKE_CURRENT_BINARY_DIR}/teleop_key_cycle_test.config
              ${CMAKE_CURRENT_BINARY_DIR}/teleop_chord_test.config
        DESTINATION share/${PROJECT_NAME}/gui)

install(
  FILES
    real_test/parameter.yaml
    real_test/obstacle_library.yaml
    real_test/interface_bindings.yaml
    real_test/evaluation_manifest.yaml
  DESTINATION share/${PROJECT_NAME}/real_test
)

install(
  DIRECTORY real_test/worlds real_test/scenarios real_test/tools
  DESTINATION share/${PROJECT_NAME}/real_test
  PATTERN "__pycache__" EXCLUDE
)

install(
  FILES real_test/launch/real_test.launch.py
  DESTINATION share/${PROJECT_NAME}/launch
)

install(
  PROGRAMS
    scripts/apf_controller.py
    scripts/depth_diagnostic.py
    scripts/dwa_controller.py
    scripts/export_actor_onnx.py
    scripts/metric_aggregator.py
    scripts/metric_collector.py
    scripts/qbot_observation.py
    scripts/raw_depth_capture.py
    scripts/unified_traceability_links.py
    scripts/tld3_actor_node.py
    scripts/tld3_episode_manager.py
    scripts/tld3_train_node.py
    scripts/tld3_train_node_sim09.py
    scripts/terminal_authority_node.py
    scripts/inspect_terminal_handshake.py
    scripts/tld3_eval_node_sim09.py
    scripts/tld3_plot_analysis_sim09.py
    scripts/tld3_dashboard_sim09.py
    scripts/tld3_training_observer.py
    scripts/training_manager_preflight.py
    scripts/training_manager_scenario.py
    scripts/teleop_preflight_recorder.py
    scripts/teleop_preflight_validate.py
    scripts/teleop_mapping_validate.py
    scripts/validation_checklist_tracker.py
    scripts/sim09_validation_preflight.py
    scripts/fixed_s8_transition_pilot_validate.py
    scripts/collection_handoff.py
    scripts/unified_collection_dry_run.py
    scripts/expert_transition_recorder.py
    scripts/handler_readiness_smoke.py
    scripts/handler_zero_action_smoke.py
    scripts/sim09_contact_terminal_probe.py
    scripts/sim09_expert_step_authority_node.py
    scripts/expert_episode_lifecycle_node.py
    scripts/expert_collection_host.py
  DESTINATION lib/${PROJECT_NAME}
)

# Kept separate from the legacy bulk node list so these opt-in expert
# authority entry points are always installed as ROS executables.
install(
  PROGRAMS
    scripts/sim09_expert_step_authority_node.py
    scripts/expert_episode_lifecycle_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  FILES
    scripts/actor_mat_recorder.py
    scripts/tld3_training_core.py
    scripts/tld3_td3.py
    scripts/tld3_metrics.py
    scripts/planner_timing.py
    scripts/unified_ledger.py
    scripts/raw_capture_core.py
    scripts/unified_traceability.py
    scripts/unified_capture_finalize.py
    scripts/teleop_evidence.py
    scripts/expert_transition_core.py
    scripts/expert_recorder_runtime.py
    scripts/dynamic_obstacle_evidence.py
    scripts/expert_episode_contract.py
    scripts/expert_recorder_publishers.py
    scripts/expert_episode_session.py
    scripts/expert_tick_contract.py
    scripts/sim09_checkpoint_compatibility.py
    scripts/sim09_shadow_actor.py
    scripts/autonomous_action_contract.py
    scripts/autonomous_exploration_controller.py
    scripts/autonomous_collection_host.py
    scripts/sim09_exploration_policy.py
    scripts/laser_distance.py
    scripts/sim09_step_evaluator.py
    scripts/terminal_confirmation.py
    scripts/terminal_episode_quarantine.py
    scripts/terminal_gazebo_goal.py
    scripts/depth_pose_sync.py
    scripts/terminal_authority.py
    scripts/terminal_authority_protocol.py
    scripts/terminal_trainer_client.py
    scripts/terminal_ros_handshake.py
    scripts/terminal_inspection.py
    scripts/pose_source_contract.py
    scripts/sim09_expert_tick_authority.py
    scripts/unified_collection_store.py
    scripts/collection_replay_adapter.py
    scripts/collection_session_manager.py
    scripts/collection_session_runtime.py
    scripts/training_manager_exploration.py
    scripts/training_manager_replay.py
    scripts/frozen_c6_h9_replay.py
    scripts/fixed_replay_mix.py
    scripts/training_manager_experiment.py
    scripts/training_manager_training.py
    scripts/training_manager_curriculum.py
    scripts/training_manager_status.py
    scripts/training_observer_telemetry.py
    scripts/training_manager_facade.py
    scripts/s8_runtime_scenario.py
    scripts/scenario_manifest_binding.py
    scripts/scenario_handler_runtime.py
    scripts/scenario_handler_gazebo.py
    scripts/episode_handler_runtime.py
    scripts/episode_readiness_gate.py
    scripts/gazebo_scene_pose_verifier.py
    scripts/scenario_ready_evidence.py
    scripts/handler_session_coordinator.py
    scripts/episode_artifact_reader.py
    scripts/observed_command_evidence.py
    scripts/episode_expert_gate.py
    scripts/episode_expert_action_binder.py
    scripts/episode_terminal_contract.py
    scripts/sim09_handler_binding.py
    scripts/sim09_handler_trace_regression.py
    scripts/sim09_compound_collision_regression.py
    scripts/sim09_handler_reset_authority.py
    scripts/sim09_validation_protocol.py
    dataset/transition_collection/filter_contract.py
    dataset/transition_collection/ledger_contract.py
    dataset/transition_collection/history_reference_contract.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_python_install_package(core)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
