cmake_minimum_required(VERSION 3.16)
project(sbp_dirichlet_diffusion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The operators, RK4, and the SBP-SAT Dirichlet diffusion scheme. No external dependencies.
add_library(sbplab_core
    src/sbp1d.cpp
    src/time_integrators.cpp
    src/diffusion1d_sbp_sat.cpp
)
target_include_directories(sbplab_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Every test returns non-zero when a check fails; each file's header states its criterion.
enable_testing()
set(SBP_TESTS
    test_sbp1d_structure
    test_sbp1d_p2_structure
    test_sbp1d_ibp
    test_sbp1d_coeffs
    test_sbp1d
    test_sbp1d_d2_mode
    test_sbp1d_d2_boundary_stub
    test_rk4_ode
    test_diffusion1d_sbp_sat_energy
    test_diffusion1d_sbp_sat_dirichlet
)
foreach(t ${SBP_TESTS})
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE sbplab_core)
    target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# Exact rational check of the second derivative against the C++ operator: Python 3 standard library only.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME check_d2_exact
             COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_d2_exact.py)
    set_tests_properties(check_d2_exact PROPERTIES ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}")
endif()

# The example: the three boundary treatments side by side. Not a test, because the prototype does not converge
# and so has no honest pass criterion; compare its output with tests/expected/ instead.
add_executable(diag_diffusion1d_sbp_sat_conv tests/diag_diffusion1d_sbp_sat_conv.cpp)
target_link_libraries(diag_diffusion1d_sbp_sat_conv PRIVATE sbplab_core)
