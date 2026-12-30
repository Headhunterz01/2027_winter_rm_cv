#include "refine.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include "detector.hpp"
using Engine = auto_aim::Detector;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
int main(int argc, char **argv) try {
  if (argc != 4 && argc != 5)
    throw std::runtime_error(
        "usage: engine CONFIG INPUT NEW_OUTPUT_DIR [CAMERA]");
  cv::setNumThreads(1);
  Engine engine(argv[1]);
  std::unique_ptr<Ranging> range;
  if (argc == 5)
    range = std::make_unique<Ranging>(argv[4]);
  std::ofstream distances;
  fs::path p(argv[2]), dir(argv[3]);
  if (!fs::is_regular_file(p))
    throw std::runtime_error("missing input");
  bool image = cv::haveImageReader(p);
  cv::VideoCapture cap;
  if (!image && !cap.open(p.string(), cv::CAP_FFMPEG))
    throw std::runtime_error("cannot open video");
  double fps = image ? 1 : cap.get(cv::CAP_PROP_FPS);
  if (!(fps > 0))
    throw std::runtime_error("invalid FPS");
  if (!fs::create_directories(dir))
    throw std::runtime_error("output exists");
  std::ofstream log(dir / "frames.csv");
  log.exceptions(std::ios::failbit | std::ios::badbit);
  log << "frame,ms,count,labels\n";
  if (range) {
    distances.exceptions(std::ios::failbit | std::ios::badbit);
    distances.open(dir / "range.csv");
    distances << "frame,index,label,type,width_mm,height_mm,status,range_m,z_m,"
                 "rms_px,u0,v0,u1,v1,u2,v2,u3,v3\n";
    fs::copy_file(argv[4], dir / "camera.yaml");
  }
  double alpha = engine.display_alpha, filtered = 0;
  std::ofstream display;
  if (range && alpha < 1) {
    display.open(dir / "display.csv");
    display << "frame,index,display_m\n";
  }
  int lastFrame = -2;
  std::string lastId;
  cv::Point2f lastCenter;
  cv::VideoWriter out;
  int n = 0, hits = 0;
  const auto start = Clock::now();
  cv::Mat frame;
  while (true) {
    if (image)
      frame = cv::imread(p.string());
    else if (!cap.read(frame))
      break;
    if (frame.empty())
      throw std::runtime_error("empty frame");
    if (range && frame.size() != range->size)
      throw std::runtime_error("camera resolution mismatch");
    if (!image && !out.isOpened() &&
        !out.open((dir / "result.mp4").string(),
                  cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                  frame.size()))
      throw std::runtime_error("writer failed");
    int i = n++;
    auto t = Clock::now();
    auto boxes = engine.detect(frame);
    double ms = elapsed(t) * 1000;
    hits += !boxes.empty();
    log << i << ',' << ms << ',' << boxes.size() << ',';
    // No overlays may be visible to the corner estimator.
    if (range)
      for (auto &a : boxes)
        photometry::refine(frame, a.points, *range, a.type == auto_aim::ArmorType::big);
    int j = 0;
    for (auto &a : boxes) {
      std::vector<cv::Point> poly(a.points.begin(), a.points.end());
      cv::polylines(frame, poly, true, {0, 220, 255}, 2, cv::LINE_AA);
      auto name = auto_aim::COLORS.at(a.color) + "-" +
                  auto_aim::ARMOR_NAMES.at(a.name) +
                  cv::format(" %.2f", a.confidence);
      log << name << "|";
      if (range) {
        bool big = a.type == auto_aim::ArmorType::big;
        auto e = range->solve(a.points, big);
        distances << i << ',' << j++ << ',' << name << ','
                  << (big ? "big" : "small") << ',' << (big ? 230 : 135) << ','
                  << Ranging::height_mm << ',' << e.status << ',';
        if (e.status == "ok") {
          distances << cv::norm(e.t) << ',' << e.t[2] << ',' << e.rms;
          double value = cv::norm(e.t);
          if (alpha < 1) {
            auto center = (a.points[0] + a.points[2]) * .5f;
            auto id = name.substr(0, name.find(' ')) + (big ? "-big" : "-small");
            // Never bridge missing frames, ambiguous detections or large image jumps.
            if (boxes.size() == 1 && lastFrame == i-1 && lastId == id &&
                cv::norm(center-lastCenter) < .65 * cv::norm(a.points[0]-a.points[1]) &&
                std::abs(value-filtered) < .2 * value)
              value = alpha * value + (1-alpha) * filtered;
            filtered = value;
            lastCenter = center;
            lastId = id;
            lastFrame = boxes.size() == 1 ? i : -2;
            display << i << ',' << j-1 << ',' << value << '\n';
          }
          name = cv::format("%.2fm ", value) + name;
        } else {
          distances << ",,";
          if (e.status == "residual")
            distances << e.rms;
          name = "N/A " + name;
        }
        for (auto q : a.points)
          distances << ',' << q.x << ',' << q.y;
        distances << '\n';
      }
      cv::Point pos = poly.front() - cv::Point(0, 6);
      pos.x = std::clamp(
          pos.x, 0,
          std::max(0, frame.cols -
                          cv::getTextSize(name, 0, .52, 2, nullptr).width - 4));
      pos.y = std::max(18, pos.y);
      cv::putText(frame, name, pos, 0, .52, {0, 220, 255}, 2);
    }
    log << '\n';
    cv::putText(frame,
                fs::path(argv[0]).filename().string() +
                    cv::format(" #%d  n=%d", i, int(boxes.size())),
                {12, 32}, 0, .75, {0, 220, 255}, 2);
    if (image) {
      if (!cv::imwrite((dir / "result.png").string(), frame))
        throw std::runtime_error("write failed");
      break;
    }
    out.write(frame);
  }
  out.release();
  if (range)
    distances.close();
  log.close();
  int expected = image ? 1 : cvRound(cap.get(cv::CAP_PROP_FRAME_COUNT));
  if (!n)
    throw std::runtime_error("no decoded frames");
  std::cout << "Frames: " << n << ", detected: " << hits
            << ", FPS: " << n / elapsed(start) << std::endl;
  if (expected > 0 && expected != n) {
    std::cerr << "frame count mismatch\n";
    return 2;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
