#include <arv.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
namespace fs = std::filesystem;
int main(int argc, char **argv) try {
  if (argc != 5)
    throw std::runtime_error(
        "camera preview|photo|record OUTPUT_DIR exposure_us gain_db");
  std::string mode = argv[1];
  fs::path dir = argv[2];
  if (mode != "preview" && mode != "photo" && mode != "record")
    throw std::runtime_error("unknown mode");
  double exposure = std::stod(argv[3]), gain = std::stod(argv[4]);
  cv::setNumThreads(2);
  arv_disable_interface("GigEVision");
  GError *error = nullptr;
  auto check = [&]() {
    if (error)
      throw std::runtime_error(error->message);
  };
  auto cam = arv_camera_new(std::getenv("HIK_DEVICE"), &error);
  check();
  std::unique_ptr<ArvCamera, decltype(&g_object_unref)> camera(cam,
                                                               g_object_unref);
  arv_uv_device_set_usb_mode(ARV_UV_DEVICE(arv_camera_get_device(cam)),
                             ARV_UV_USB_MODE_SYNC);
  arv_camera_stop_acquisition(cam, nullptr);
  arv_camera_set_string(cam, "TriggerMode", "Off", &error);
  check();
  arv_camera_set_acquisition_mode(cam, ARV_ACQUISITION_MODE_CONTINUOUS, &error);
  check();
  arv_camera_set_pixel_format_from_string(cam, "BayerRG8", &error);
  check();
  arv_camera_set_exposure_time_auto(cam, ARV_AUTO_OFF, &error);
  check();
  arv_camera_set_gain_auto(cam, ARV_AUTO_OFF, &error);
  check();
  arv_camera_set_exposure_time(cam, exposure, &error);
  check();
  arv_camera_set_gain(cam, gain, &error);
  check();
  double fps = mode == "record" ? 30 : 60;
  arv_camera_set_frame_rate(cam, fps, &error);
  check();
  int x, y, w, h;
  arv_camera_get_region(cam, &x, &y, &w, &h, &error);
  check();
  if (w != 1440 || h != 1080 || x || y)
    throw std::runtime_error("check ROI");
  auto size = arv_camera_get_payload(cam, &error);
  check();
  auto stream = arv_camera_create_stream(cam, nullptr, nullptr, &error);
  check();
  std::unique_ptr<ArvStream, decltype(&g_object_unref)> holder(stream,
                                                               g_object_unref);
  for (int i = 0; i < 8; i++)
    arv_stream_push_buffer(stream, arv_buffer_new_allocate(size));
  bool resume = mode == "preview" && std::getenv("HIK_RESUME") && fs::is_directory(dir);
  if (resume && fs::exists(dir / "last.png"))
    throw std::runtime_error("session already finished");
  if (!resume && !fs::create_directories(dir))
    throw std::runtime_error("output directory exists");
  std::string suffix = resume ? "_" + std::to_string(g_get_real_time()) : "";
  std::ofstream log(dir / ("settings" + suffix + ".txt"));
  log << "MV-CS016-10UC BayerRG8 " << w << "x" << h
      << " fps=" << arv_camera_get_frame_rate(cam, &error);
  check();
  log << " exposure_us=" << arv_camera_get_exposure_time(cam, &error);
  check();
  log << " gain_db=" << arv_camera_get_gain(cam, &error) << std::endl;
  check();
  cv::VideoWriter video;
  std::ofstream stamps;
  int clip = 0, index = 0;
  auto startClip = [&]() {
    ++clip;
    std::string tag = clip == 1 ? "" : "_" + std::to_string(clip);
    if (!video.open((dir / ("video" + tag + ".avi")).string(),
                    cv::VideoWriter::fourcc('M','J','P','G'), fps, {w,h}))
      throw std::runtime_error("writer failed");
    stamps.open(dir / ("frames" + tag + ".csv"));
    stamps << "index,id,device_raw,host_us\n";
    index = 0;
  };
  if (mode != "record") {
    stamps.open(dir / ("frames" + suffix + ".csv"));
    stamps << "index,id,device_raw,host_us\n";
  } else if (std::getenv("HIK_TEST")) startClip();
  gint64 lastSpace = 0;
  arv_camera_start_acquisition(cam, &error);
  check();
  int n = 0, failed = 0;
  cv::Mat bgr;
  bool mirror = mode == "preview";
  bool rotate = false;
  gint64 savedAt = 0;
  constexpr gint64 interval = 8 * G_USEC_PER_SEC;
  gint64 nextShot = 0;
  while (true) {
    auto buf = arv_stream_timeout_pop_buffer(stream, 2000000);
    if (!buf)
      throw std::runtime_error("camera timeout");
    size_t bytes = 0;
    auto data = arv_buffer_get_image_data(buf, &bytes);
    if (arv_buffer_get_status(buf) != ARV_BUFFER_STATUS_SUCCESS || !data ||
        bytes != size_t(w * h)) {
      arv_stream_push_buffer(stream, buf);
      if (++failed > 30)
        break;
      continue;
    }
    auto id = arv_buffer_get_frame_id(buf), ts = arv_buffer_get_timestamp(buf);
    cv::Mat raw(h, w, CV_8UC1, const_cast<void *>(data));
    cv::cvtColor(raw, bgr, cv::COLOR_BayerRGGB2BGR);
    arv_stream_push_buffer(stream, buf);
    if (stamps.is_open()) stamps << index++ << ',' << id << ',' << ts << ',' << g_get_monotonic_time()
           << '\n';
    n++;
    if (mode == "photo") {
      if (n >= 20)
        break;
      continue;
    }
    if (video.isOpened())
      video.write(bgr);
    if (mode == "record" && std::getenv("HIK_TEST")) {
      if (n >= 90)
        break;
      continue;
    }
    cv::Mat view;
    cv::resize(bgr, view, {960, 720});
    if (rotate) cv::rotate(view, view, cv::ROTATE_180);
    if (mirror) cv::flip(view, view, 1);
    auto now = g_get_monotonic_time();
    if (!nextShot) nextShot = now + interval;
    if (mode == "preview")
      cv::putText(view, "Auto: " + std::to_string((nextShot-now+999999)/1000000) + "s",
                  {16,70},cv::FONT_HERSHEY_SIMPLEX,.85,{0,255,180},2);
    if (mode == "record") {
      bool rec = video.isOpened();
      cv::rectangle(view,{0,0,680,50},{0,0,0},-1);
      cv::putText(view, rec ? "REC " + std::to_string(clip) + "   SPACE: Stop & save   Q: Quit"
                            : "READY   SPACE: Start recording   Q: Quit",
                  {16,34},cv::FONT_HERSHEY_SIMPLEX,.8,rec ? cv::Scalar(40,40,255) : cv::Scalar(0,255,180),2);
    } else cv::putText(view, now-savedAt<650000 ? "Saved" : "SPACE: Save   M: Mirror   R: Rotate 180   Q: Quit",
                {16,34},cv::FONT_HERSHEY_SIMPLEX,.75,{0,255,180},2);
    cv::imshow("Hikrobot", view);
    int key = cv::waitKey(1);
    if (key == 'm' || key == 'M') mirror = !mirror;
    if (key == 'r' || key == 'R') rotate = !rotate;
    bool due = mode == "preview" && now >= nextShot;
    if (due) nextShot += ((now-nextShot)/interval+1)*interval;
    if (mode == "record" && key == ' ') {
      if (now-lastSpace > 300000) {
        if (video.isOpened()) {
          video.release();
          stamps.close();
          log << "saved clip=" << clip << " frames=" << index << std::endl;
        } else startClip();
      }
      lastSpace = now;
    } else if ((due || key == ' ') && now-savedAt>500000) {
      auto path = dir / (std::to_string(g_get_real_time()) + ".png");
      if (fs::exists(path) || !cv::imwrite(path.string(), bgr))
        throw std::runtime_error("image write failed");
      savedAt = now;
    }
    if (key == 27 || key == 'q' || key == 'Q' ||
        cv::getWindowProperty("Hikrobot", cv::WND_PROP_VISIBLE) < 1)
      break;
  }
  arv_camera_stop_acquisition(cam, &error);
  check();
  video.release();
  log << "frames=" << n << " bad=" << failed << std::endl;
  if (!n || failed > 30 || !cv::imwrite((dir / "last.png").string(), bgr))
    return 2;
  return 0;
} catch (std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
