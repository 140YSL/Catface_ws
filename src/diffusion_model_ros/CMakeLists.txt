cmake_minimum_required(VERSION 3.8)
project(diffusion_model_ros)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME} "srv/StartEmotion.srv")

# rosidl_generator_py installs the Python package and its srv subpackage.
# Add the application modules to that package without installing it a second time.
install(FILES
  diffusion_model_ros/emotion_show.py
  diffusion_model_ros/joint2au_decode.py
  diffusion_model_ros/model_pipe_client.py
  diffusion_model_ros/model_pipe_worker.py
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")

configure_file(scripts/emotion_show.in "${CMAKE_CURRENT_BINARY_DIR}/emotion_show" @ONLY)
install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/emotion_show"
  DESTINATION "lib/${PROJECT_NAME}")
install(DIRECTORY config DESTINATION "share/${PROJECT_NAME}")
install(FILES README.md DESTINATION "share/${PROJECT_NAME}")

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(emotion_pipeline test/test_emotion_pipeline.py
    TIMEOUT 60
    ENV "PYTHONDONTWRITEBYTECODE=1")
  ament_add_pytest_test(model_pipes test/test_model_pipes.py
    TIMEOUT 60
    ENV "PYTHONDONTWRITEBYTECODE=1")
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
