#include "refine.hpp"
#include <iostream>
// Independent image formation: XY-plane strips, rendered on a 4x grid.
// Pixel coordinates represent sample centres. No detector or model weights.
int main() {
  Ranging camera("calibration/configs/summer.yaml", "summer");
  cv::setNumThreads(1);
  int n = 0, used = 0;
  double before = 0, after = 0;
  for (double z : {3., 4.5, 6., 8.})
    for (double yaw : {-.48, .16, .58})
      for (double offset : {-2., 2.}) {
        cv::Vec3d r(.12, yaw, .07), t(.06, -.04, z);
        auto project = [&](std::vector<cv::Point3d> object) {
          std::vector<cv::Point2d> points;
          cv::projectPoints(object, r, t, camera.K, camera.D, points);
          return points;
        };
        double w = .0675, h = .0275;
        auto ideal = project({{-w, -h, 0}, {w, -h, 0}, {w, h, 0}, {-w, h, 0}});
        std::vector<cv::Point2f> p(ideal.begin(), ideal.end());
        for (int i = 0; i < 4; i++)
          p[i].y += i < 2 ? -offset : offset;
        cv::Mat grid(4 * 240, 4 * 440, CV_8U, cv::Scalar(12));
        for (double x : {-w, w}) {
          std::vector<cv::Point> contour;
          for (auto q : project({{x - .003, -h, 0},
                                 {x + .003, -h, 0},
                                 {x + .003, h, 0},
                                 {x - .003, h, 0}}))
            contour.emplace_back(cvRound((q.x - 500) * 4 + 1.5),
                                 cvRound((q.y - 420) * 4 + 1.5));
          cv::fillConvexPoly(grid, contour, cv::Scalar(210));
        }
        cv::Mat roi, frame(camera.size, CV_8UC3, cv::Scalar::all(12));
        cv::resize(grid, roi, {440, 240}, 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(roi, roi, {7, 7}, 1.);
        cv::cvtColor(roi, frame(cv::Rect(500, 420, 440, 240)),
                     cv::COLOR_GRAY2BGR);
        auto original = camera.solve(p, false);
        bool changed = photometry::refine(frame, p, camera, false);
        auto result = camera.solve(p, false);
        if (original.status != "ok" || result.status != "ok")
          return 2;
        before += std::abs(cv::norm(original.t) - cv::norm(t));
        after += std::abs(cv::norm(result.t) - cv::norm(t));
        used += changed;
        n++;
        auto copy = p;
        frame.setTo(cv::Scalar::all(50));
        if (photometry::refine(frame, p, camera, false) || p != copy)
          return 3;
      }
  std::cout << "synthetic strips n=" << n << " refined=" << used
            << " raw_MAE_m=" << before / n << " final_MAE_m=" << after / n
            << "\n";
  return used >= 20 && after < before * .5 ? 0 : 1;
}
