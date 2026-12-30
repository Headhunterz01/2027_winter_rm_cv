find_package(OpenVINO REQUIRED COMPONENTS Runtime)
add_library(infer STATIC infer.cpp)
target_link_libraries(infer PRIVATE openvino::runtime)
