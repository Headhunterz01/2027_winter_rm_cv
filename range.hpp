#pragma once
#include <fstream>
#include <opencv2/opencv.hpp>
// Adapted from TongjiSuperPower/sp_vision_25 tasks/auto_aim/solver.cpp
// bd9f5e7, MIT, see traditional_cv/LICENSE. Units: metres.
struct Estimate {
  cv::Vec3d t{};
  double rms = 0;
  std::string status = "geometry";
};
struct Ranging {
  cv::Mat K, D;
  cv::Size size;
  bool summer;
  Ranging(std::string path, std::string mode) : summer(mode == "summer") {
    if (!summer && mode != "tongji")
      throw std::invalid_argument("use summer or tongji");
    cv::FileStorage f(path, cv::FileStorage::READ);
    f["camera_matrix"] >> K;
    f["dist_coeffs"] >> D;
    size = {int(f["image_width"]), int(f["image_height"])};
    if (size.width <= 0 || size.height <= 0 || K.size() != cv::Size(3, 3) ||
        K.type() != CV_64F || D.type() != CV_64F || D.total() != 5 ||
        !cv::checkRange(K) || !cv::checkRange(D) || K.at<double>(0, 0) <= 0 ||
        K.at<double>(1, 1) <= 0 || K.at<double>(2, 2) != 1 ||
        K.at<double>(2, 0) || K.at<double>(2, 1) || K.at<double>(0, 1) ||
        K.at<double>(1, 0) ||
        !cv::Rect(0, 0, size.width, size.height)
             .contains(cv::Point2d(K.at<double>(0, 2), K.at<double>(1, 2))))
      throw std::invalid_argument("bad camera");
  }
  int height(bool big) const { return summer && !big ? 55 : 56; }
  Estimate solve(const std::vector<cv::Point2f> &p, bool big) const {
    Estimate e;
    if (p.size() != 4)
      return e;
    for (auto q : p)
      if (!(q.x > 0 && q.y > 0 && q.x < size.width - 1 &&
            q.y < size.height - 1))
        return e;
    if (!cv::isContourConvex(p) || cv::contourArea(p, true) < 16)
      return e;
    float w = (big ? 230 : 135) * .0005f, h = height(big) * .0005f;
    std::vector<cv::Point3f> obj{
        {0, w, h}, {0, -w, h}, {0, -w, -h}, {0, w, -h}};
    cv::Vec3d r;
    e.status = "ippe";
    if (!cv::solvePnP(obj, p, K, D, r, e.t, false, cv::SOLVEPNP_IPPE) ||
        !std::isfinite(cv::norm(e.t) + cv::norm(r)))
      return e;
    cv::Matx33d R;
    cv::Rodrigues(r, R);
    for (auto a : obj)
      if ((R * cv::Vec3d(a.x, a.y, a.z) + e.t)[2] <= 0)
        return e;
    std::vector<cv::Point2f> reproj;
    cv::projectPoints(obj, r, e.t, K, D, reproj);
    e.rms = cv::norm(p, reproj) / 2;
    e.status = e.rms <= 3 ? "ok" : "residual";
    return e;
  }
};
