cmake_minimum_required(VERSION 3.8)
project(diffusion_model)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
# Install only Python code. Checkpoints and training data remain in the workspace.
ament_python_install_module(__init__.py DESTINATION_SUFFIX ${PROJECT_NAME})
install(FILES config.py dataset.py diffusion.py model.py sample.py
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")
ament_package()
