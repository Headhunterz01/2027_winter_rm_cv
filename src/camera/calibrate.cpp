#include <filesystem>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

// Q9-400-35: 8 x 8 inner corners, 35 mm pitch.
int main(int argc, char **argv) try {
  if (argc != 3 || fs::exists(argv[2]))
    throw std::runtime_error("usage: calibrate SESSION NEW_CAMERA.yaml");
  cv::setNumThreads(3);
  std::vector<fs::path> files;
  for (auto &entry : fs::directory_iterator(argv[1])) {
    auto path = entry.path();
    auto id = path.stem().string();
    if (path.extension() == ".png" && !id.empty() &&
        id.find_first_not_of("0123456789") == std::string::npos)
      files.push_back(path);
  }
  std::sort(files.begin(), files.end());
  std::vector<cv::Point3f> grid;
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 8; ++x)
      grid.emplace_back(x * 35.f, y * 35.f, 0.f);
  std::vector<std::vector<cv::Point2f>> views;
  cv::Size size(1440, 1080);
  for (auto &path : files) {
    auto gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (gray.size() != size)
      throw std::runtime_error("invalid frame " + path.string());
    std::vector<cv::Point2f> corners;
    if (cv::findChessboardCornersSB(gray, {8, 8}, corners,
            cv::CALIB_CB_ACCURACY | cv::CALIB_CB_EXHAUSTIVE))
      views.push_back(corners);
    else
      std::cerr << "Skipped " << path.filename() << '\n';
  }
  if (views.size() < 10)
    throw std::runtime_error("Need at least 10 valid views");
  std::vector<std::vector<cv::Point3f>> objects(views.size(), grid);
  cv::Mat k, d;
  double rms = cv::calibrateCamera(objects, views, size, k, d, cv::noArray(),
                                   cv::noArray(), cv::CALIB_FIX_K3);
  if (!std::isfinite(rms) || !cv::checkRange(k) || !cv::checkRange(d))
    throw std::runtime_error("invalid calibration");
  cv::FileStorage out(argv[2], cv::FileStorage::WRITE);
  if (!out.isOpened()) throw std::runtime_error("cannot write calibration");
  out << "image_width" << size.width << "image_height" << size.height
      << "camera_matrix" << k << "dist_coeffs" << d << "rms" << rms
      << "views" << int(views.size()) << "board" << "Q9-400-35"
      << "square_mm_assumed" << 35.;
  std::cout << views.size() << "/" << files.size() << " RMS " << rms << " px\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
