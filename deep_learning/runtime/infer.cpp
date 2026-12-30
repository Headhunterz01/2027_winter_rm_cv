#include <cstdio>
#include <cstring>
#include <openvino/openvino.hpp>
// Keep OpenVINO's libstdc++ ABI inside this translation unit.
struct Runtime {
  ov::Core core;
  ov::CompiledModel model;
  ov::InferRequest request;
  explicit Runtime(const char *path) {
    model = core.compile_model(
        path, "CPU", ov::inference_num_threads(2),
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    request = model.create_infer_request();
  }
};
extern "C" void *load_ir(const char *path) try {
  return new Runtime(path);
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return nullptr;
}
extern "C" void free_ir(void *ptr) { delete static_cast<Runtime *>(ptr); }
extern "C" bool predict(void *ptr, float *input, float *output) try {
  auto &req = static_cast<Runtime *>(ptr)->request;
  req.set_input_tensor(ov::Tensor(ov::element::f32, {1, 3, 640, 640}, input));
  req.infer();
  auto t = req.get_output_tensor();
  if (t.get_shape() != ov::Shape{1, 50, 8400} ||
      t.get_element_type() != ov::element::f32)
    throw std::runtime_error("expected [1,50,8400] f32");
  std::memcpy(output, t.data(), t.get_byte_size());
  return true;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return false;
}
