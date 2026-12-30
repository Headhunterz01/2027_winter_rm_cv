#include "range.hpp"
int main() {
  int n = 0;
  double worst = 0;
  for (auto file : {"summer", "camera_46", "camera_radial"}) {
    for (auto mode : {"summer", "tongji"}) {
      Ranging solver(std::string("calibration/configs/") + file + ".yaml",
                     mode);
      for (bool big : {false, true})
        for (double z : {1.5, 3., 5., 8.})
          for (double yaw : {-.4, .12, .55}) {
            double w = big ? .115 : .0675,
                   h = (!big && std::string(mode) == "summer") ? .0275 : .028;
            std::vector<cv::Point3d> obj{
                {-w, -h, 0}, {w, -h, 0}, {w, h, 0}, {-w, h, 0}};
            cv::Vec3d t(.048 * z, -.02 * z, z);
            std::vector<cv::Point2d> image;
            cv::projectPoints(obj, cv::Vec3d(.18, yaw, .035), t, solver.K,
                              solver.D, image);
            std::vector<cv::Point2f> pts(image.begin(), image.end());
            auto e = solver.solve(pts, big);
            double err = cv::norm(t - e.t);
            if (e.status != "ok" || !(err < .0001) || e.rms > .001)
              throw std::runtime_error("pose regression");
            worst = std::max(worst, err);
            ++n;
            std::reverse(pts.begin(), pts.end());
            if (solver.solve(pts, big).status == "ok")
              return 2;
            pts[0] = pts[1];
            if (solver.solve(pts, big).status == "ok")
              return 3;
          }
    }
  }
  std::cout << n << " synthetic poses, max translation error (mm) "
            << 1000 * worst << "\n";
}
