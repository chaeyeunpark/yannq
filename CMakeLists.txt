cmake_minimum_required(VERSION 3.18)

project(Yannq)

if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()

function(get_blas_version OUT_VAR)
    if(NOT BLAS_LIBRARIES)
        message(FATAL_ERROR "BLAS_LIBRARIES variable is not set.")
    endif()

    # Use the first library from BLAS_LIBRARIES
    list(GET BLAS_LIBRARIES 0 BLAS_LIB)

    if(NOT EXISTS "${BLAS_LIB}")
        message(FATAL_ERROR "BLAS library does not exist: ${BLAS_LIB}")
    endif()

    set(VERSION "")

    #
    # ---- Try OpenBLAS ----
    #
    if(NOT VERSION)
        if(BLAS_LIB MATCHES ".*libopenblas.*")
            set(VERSION "OpenBLAS")
        endif()
    endif()

    #
    # ---- Try Intel MKL ----
    #
    if(NOT VERSION)
        if(BLAS_LIB MATCHES ".*libmkl.*")
            set(VERSION "MKL")
        endif()
    endif()

    if(NOT VERSION)
        set(VERSION "unknown")
    endif()

    set(${OUT_VAR} "${VERSION}" PARENT_SCOPE)
endfunction()


set(CMAKE_CXX_STANDARD 20)

set(LINK_WHAT_YOU_USE TRUE)
set(BUILD_RPATH_USE_ORIGIN TRUE)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(yannq INTERFACE)

include(FetchContent)

# Set nlohmann::json
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz)
FetchContent_MakeAvailable(json)
target_link_libraries(yannq INTERFACE nlohmann_json::nlohmann_json)

# Set cereal
FetchContent_Declare(
    cereal
    GIT_REPOSITORY https://github.com/USCiLab/cereal.git
    GIT_TAG v1.3.2
    SYSTEM
)
set(BUILD_DOC OFF)
set(BUILD_SANDBOX OFF)
FetchContent_MakeAvailable(cereal)
target_link_libraries(yannq INTERFACE cereal::cereal)

# TBB is required
find_package(TBB REQUIRED)
target_link_libraries(yannq INTERFACE TBB::tbb)

message(STATUS "Finding BLAS")
find_package(BLAS REQUIRED)
get_blas_version(BLAS_VERSION)

target_link_libraries(yannq INTERFACE BLAS::BLAS)

message(STATUS "Using BLAS library with ${BLAS_VERSION}."
    "To use another BLAS implementation, set BLA_VENDOR variable in CMake.")

target_include_directories(yannq INTERFACE "${PROJECT_SOURCE_DIR}/Yannq")
target_link_libraries(yannq INTERFACE Eigen3::Eigen)
if (BLA_VERSION MATCHES "MKL")
    target_compile_options(yannq INTERFACE "-DEIGEN_USE_MKL_ALL")
endif()

if (YANNQ_BUILD_TESTS)
	add_subdirectory(Tests)
endif()

if (YANNQ_BUILD_EXAMPLES)
	add_subdirectory(Examples)
endif()
