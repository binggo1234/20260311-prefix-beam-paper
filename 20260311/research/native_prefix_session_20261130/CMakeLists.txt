cmake_minimum_required(VERSION 3.28)
project(PrefixSessionResearch LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(PACKINGSOLVER_BUILD_MAIN OFF CACHE BOOL "" FORCE)
set(PACKINGSOLVER_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(PACKINGSOLVER_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(PACKINGSOLVER_USE_CLP OFF CACHE BOOL "" FORCE)
set(PACKINGSOLVER_USE_HIGHS ON CACHE BOOL "" FORCE)
if(NOT DEFINED PACKINGSOLVER_SOURCE_DIR)
    set(PACKINGSOLVER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/packingsolver-0.1.1397")
endif()
add_subdirectory("${PACKINGSOLVER_SOURCE_DIR}" packingsolver EXCLUDE_FROM_ALL)
add_executable(prefix_session session.cpp)
target_include_directories(prefix_session PRIVATE "${PACKINGSOLVER_SOURCE_DIR}/src")
target_link_libraries(prefix_session PRIVATE PackingSolver::rectangle)
enable_testing()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME native_prefix_session_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_native.py" "$<TARGET_FILE:prefix_session>")

add_executable(default_rectangle ../default_packingsolver_20261130/default_rectangle.cpp)
target_link_libraries(default_rectangle PRIVATE PackingSolver::rectangle)

add_test(NAME default_rectangle_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../default_packingsolver_20261130/check_default.py" "$<TARGET_FILE:default_rectangle>")

add_test(NAME default_prefix_integration_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../default_packingsolver_20261130/check_prefix_solver.py" "$<TARGET_FILE:default_rectangle>")

add_executable(prefix_svc ../single_board_prefix_svc_20261201/prefix_svc.cpp)
target_include_directories(prefix_svc PRIVATE "${PACKINGSOLVER_SOURCE_DIR}/src")
target_link_libraries(prefix_svc PRIVATE PackingSolver::rectangle)
add_test(NAME single_board_prefix_svc_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../single_board_prefix_svc_20261201/check_pilot.py" "$<TARGET_FILE:prefix_svc>")

add_executable(prefix_pricing ../prefix_pricing_20261201/prefix_pricing.cpp)
target_include_directories(prefix_pricing PRIVATE "${PACKINGSOLVER_SOURCE_DIR}/src")
target_link_libraries(prefix_pricing PRIVATE PackingSolver::rectangle)
add_test(NAME prefix_pricing_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../prefix_pricing_20261201/check_pricing.py" "$<TARGET_FILE:prefix_pricing>")

add_test(NAME svc_first_pass_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../default_packingsolver_20261130/check_svc_first_pass.py" "$<TARGET_FILE:default_rectangle>")

add_executable(native_board ../native_board_bridge_20261204/board.cpp)
target_link_libraries(native_board PRIVATE PackingSolver::rectangle)
add_test(NAME native_board_bridge_checks
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../native_board_bridge_20261204/check_backend.py" "$<TARGET_FILE:native_board>")
