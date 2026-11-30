cmake_minimum_required(VERSION 3.18)
cmake_policy(SET CMP0091 NEW)
project(CrossroadNLOS LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build")
endif()

# External application: Chrono itself is installed separately.
find_package(Chrono REQUIRED COMPONENTS Vehicle Irrlicht CONFIG)
set(CROSSROADS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/chrono-main/src/demos/vehicle/crossroads")
add_executable(demo_VEH_Crossroads
    "${CROSSROADS_DIR}/demo_VEH_Crossroads.cpp"
    "${CROSSROADS_DIR}/crossroads_export.cpp")
target_compile_definitions(demo_VEH_Crossroads PRIVATE
    "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"")
target_link_libraries(demo_VEH_Crossroads PRIVATE ${CHRONO_TARGETS})
if(MSVC)
    set_target_properties(demo_VEH_Crossroads PROPERTIES
        MSVC_RUNTIME_LIBRARY ${CHRONO_MSVC_RUNTIME_LIBRARY})
endif()
if(APPLE)
    set(CMAKE_MACOSX_BUNDLE ON)
endif()
add_CHRONO_DLLS_copy_command()
