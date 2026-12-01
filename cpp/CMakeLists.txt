# The C++ SDK over the C interface: `cpp/numkong/*.hpp` hold the verbs over the containers of `numkong::types`, so a
# consumer linking `numkong::cpp` gets the static library and dispatches on its compiled kernels. Installed under its
# own `numkong-cpp/` root, which no other target names.
add_library(numkong_cpp INTERFACE)
add_library(numkong::cpp ALIAS numkong_cpp)
set_target_properties(numkong_cpp PROPERTIES EXPORT_NAME cpp)
target_sources(numkong_cpp INTERFACE "$<BUILD_INTERFACE:${numkong_cpp_sources_}>")
target_include_directories(
    numkong_cpp INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/cpp>
                          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/numkong-cpp>
)
target_link_libraries(numkong_cpp INTERFACE numkong::types numkong::static)

# The smoke test of the SDK, against the compiled kernels a `numkong::cpp` consumer links, never the header-only engine.
if (NUMKONG_BUILD_TEST AND NOT (numkong_FAMILIES_left_out_ OR numkong_DTYPES_left_out_))
    add_executable(numkong_test_cpp test.cpp)
    target_link_libraries(numkong_test_cpp PRIVATE numkong::cpp numkong_warnings)
    add_test(NAME numkong_test_cpp COMMAND numkong_test_cpp)
endif ()
