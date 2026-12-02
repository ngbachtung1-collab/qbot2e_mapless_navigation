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
    scripts/depth_diagnostic.py
    scripts/tld3_train_node.py
    tools/tld3_plot_analysis_sim09.py
    tools/tld3_dashboard_sim09.py
    scripts/test/handler_zero_action_smoke.py
    scripts/test/sim09_contact_terminal_probe.py
  DESTINATION lib/${PROJECT_NAME}
)

# Keep separate ROS executable names while sharing the source entry point.
install(PROGRAMS scripts/evaluate.py DESTINATION lib/${PROJECT_NAME} RENAME tld3_eval_node_sim09.py)
install(PROGRAMS scripts/deploy.py DESTINATION lib/${PROJECT_NAME} RENAME tld3_actor_node.py)
install(PROGRAMS scripts/train.py DESTINATION lib/${PROJECT_NAME} RENAME tld3_train_node_sim09.py)
install(PROGRAMS core/observation.py DESTINATION lib/${PROJECT_NAME} RENAME qbot_observation.py)
install(PROGRAMS core/episode_manager.py DESTINATION lib/${PROJECT_NAME} RENAME tld3_episode_manager.py)
install(PROGRAMS core/episode_manager.py DESTINATION lib/${PROJECT_NAME} RENAME terminal_authority_node.py)
install(PROGRAMS core/episode_manager.py DESTINATION lib/${PROJECT_NAME} RENAME handler_readiness_smoke.py)
install(PROGRAMS scripts/depth_diagnostic.py DESTINATION lib/${PROJECT_NAME} RENAME raw_depth_capture.py)
install(PROGRAMS core/controllers.py DESTINATION lib/${PROJECT_NAME} RENAME apf_controller.py)
install(PROGRAMS core/controllers.py DESTINATION lib/${PROJECT_NAME} RENAME dwa_controller.py)
install(PROGRAMS tools/export_onnx.py DESTINATION lib/${PROJECT_NAME} RENAME export_actor_onnx.py)
install(PROGRAMS tools/fixed_s8_transition_pilot_validate.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/tld3_training_observer.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS core/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME expert_transition_recorder.py)
install(PROGRAMS core/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_expert_step_authority_node.py)
install(PROGRAMS core/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME expert_episode_lifecycle_node.py)
# This recorder historically uses system Python even when a venv is active.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/core/expert_collection.py")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/core/expert_collection.py" QBOT_TELEOP_RECORDER_SOURCE)
string(REGEX REPLACE "^#![^\n]*" "#!/usr/bin/python3" QBOT_TELEOP_RECORDER_SOURCE "${QBOT_TELEOP_RECORDER_SOURCE}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/teleop_preflight_recorder.py" "${QBOT_TELEOP_RECORDER_SOURCE}")
file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/teleop_preflight_recorder.py"
  PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/teleop_preflight_recorder.py" DESTINATION lib/${PROJECT_NAME})

install(
  FILES
    scripts/evaluate.py
    scripts/deploy.py
    scripts/train.py
    scripts/autonomous_collection.py
    scripts/expert_collection.py
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES core/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME teleop_evidence.py)
install(FILES core/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME expert_tick_contract.py)
install(FILES core/scenario_manager.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_handler_binding.py)
install(FILES core/scenario_manager.py DESTINATION lib/${PROJECT_NAME} RENAME scenario_handler_runtime.py)
install(FILES core/scenario_manager.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_validation_protocol.py)
install(FILES core/gazebo_interface.py DESTINATION lib/${PROJECT_NAME} RENAME dynamic_obstacle_evidence.py)
install(FILES core/reward.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_step_evaluator.py)
install(FILES core/replay_buffer.py DESTINATION lib/${PROJECT_NAME} RENAME tld3_training_core.py)
install(FILES core/td3.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_checkpoint_compatibility.py)

install(FILES scripts/autonomous_collection.py DESTINATION lib/${PROJECT_NAME} RENAME autonomous_collection_host.py)
install(PROGRAMS scripts/autonomous_collection.py DESTINATION lib/${PROJECT_NAME} RENAME autonomous_exploration_controller.py)

install(PROGRAMS scripts/expert_collection.py DESTINATION lib/${PROJECT_NAME} RENAME expert_collection_host.py)

install(PROGRAMS tools/teleop_validation.py DESTINATION lib/${PROJECT_NAME} RENAME teleop_preflight_validate.py)
install(PROGRAMS tools/teleop_validation.py DESTINATION lib/${PROJECT_NAME} RENAME teleop_mapping_validate.py)

install(PROGRAMS tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME collection_handoff.py)
install(PROGRAMS tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME inspect_terminal_handshake.py)
install(PROGRAMS core/metrics.py DESTINATION lib/${PROJECT_NAME} RENAME metric_aggregator.py)
install(PROGRAMS core/metrics.py DESTINATION lib/${PROJECT_NAME} RENAME metric_collector.py)
install(PROGRAMS scripts/run_sim09_training.py DESTINATION lib/${PROJECT_NAME} RENAME training_manager_preflight.py)
install(PROGRAMS core/scenario_manager.py DESTINATION lib/${PROJECT_NAME} RENAME sim09_validation_preflight.py)
install(PROGRAMS tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME unified_traceability_links.py)
install(FILES tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME unified_capture_finalize.py)

install(PROGRAMS tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME validation_checklist_tracker.py)
install(PROGRAMS tools/dataset_inspection.py DESTINATION lib/${PROJECT_NAME} RENAME unified_collection_dry_run.py)

ament_python_install_package(core)
ament_get_python_install_dir(QBOT_PYTHON_INSTALL_DIR)
install(FILES core/replay_buffer.py DESTINATION ${QBOT_PYTHON_INSTALL_DIR} RENAME tld3_training_core.py)
install(FILES core/reward.py DESTINATION ${QBOT_PYTHON_INSTALL_DIR} RENAME sim09_step_evaluator.py)
install(FILES core/td3.py DESTINATION ${QBOT_PYTHON_INSTALL_DIR} RENAME sim09_checkpoint_compatibility.py)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
