#pragma once
#include "range.hpp"

namespace photometry {
using Point = cv::Point2f;
// Search only around this detector's two endpoints. Bright pixels define
// the axis; estimate ends at local half contrast, not at a fixed gray level.
inline bool bar(const cv::Mat &image, Point &a, Point &b) {
  float len = cv::norm(b - a);
  if (!std::isfinite(len) || len < 14 || len > image.rows * .8 || b.y <= a.y)
    return false;
  int pad = std::max(6, cvRound(.31 * len));
  cv::Rect box = cv::boundingRect(std::vector<Point>{a, b});
  box += cv::Size(pad * 2, pad * 2);
  box -= cv::Point(pad, pad);
  box &= cv::Rect({}, image.size());
  if (box.empty())
    return false;
  cv::Mat gray, mask, labels, stats, centers;
  cv::cvtColor(image(box), gray, cv::COLOR_BGR2GRAY);
  Point origin(box.tl()), mid = (a + b) * .5f - origin;
  double peak;
  cv::minMaxLoc(gray, nullptr, &peak);
  double bg = cv::mean(gray)[0];
  if (peak - bg < 65)
    return false;
  cv::threshold(gray, mask, (bg + peak) * .5, 255, cv::THRESH_BINARY);
  int n = cv::connectedComponentsWithStats(mask, labels, stats, centers);
  int best = 0;
  double radius = .18 * len;
  for (int i = 1; i < n; i++) {
    Point c(centers.at<double>(i, 0), centers.at<double>(i, 1));
    double d = cv::norm(c - mid);
    if (d < radius && stats.at<int>(i, cv::CC_STAT_AREA) >= len) {
      best = i;
      radius = d;
    }
  }
  if (!best)
    return false;
  std::vector<cv::Point> pixels;
  cv::findNonZero(labels == best, pixels);
  cv::Vec4f fit;
  cv::fitLine(pixels, fit, cv::DIST_L2, 0, .01, .01);
  Point center(fit[2], fit[3]), axis(fit[0], fit[1]);
  if (axis.y < 0)
    axis = -axis;
  if (axis.dot(b - a) < .96 * len)
    return false;
  double lo = 0, hi = 0, spread = 0;
  for (auto p : pixels) {
    Point v = Point(p) - center;
    double t = v.dot(axis);
    lo = std::min(lo, t);
    hi = std::max(hi, t);
    spread += v.cross(axis) * v.cross(axis);
  }
  if (hi - lo < .70 * len || hi - lo > 1.3 * len ||
      spread / pixels.size() > .014 * len * len)
    return false;
  // Oversample the central profile and interpolate both crossings.
  int half = cvRound(.76 * len * 4);
  cv::Mat map(1, 2 * half + 1, CV_32FC2), line;
  for (int k = -half; k <= half; k++) {
    Point q = center + axis * (.25f * k);
    if (q.x < 0 || q.y < 0 || q.x >= gray.cols - 1 || q.y >= gray.rows - 1)
      return false;
    map.at<Point>(0, k + half) = q;
  }
  cv::remap(gray, line, map, cv::Mat(), cv::INTER_LINEAR);
  auto value = [&](int k) { return float(line.at<uchar>(0, k + half)); };
  std::vector<float> samples;
  for (int k = -int(len); k <= int(len); k++)
    samples.push_back(value(k));
  std::sort(samples.begin(), samples.end());
  float core = samples[samples.size() / 2];
  auto edge = [&](int sign, Point &out) {
    float floor = (value(sign * half) + value(sign * (half - 1)) +
                   value(sign * (half - 2))) /
                  3;
    if (core - floor < 65)
      return false;
    float cut = (core + floor) * .5f;
    for (int k = int(len); k < half; k++) {
      float x = value(k * sign), y = value((k + 1) * sign);
      if (x >= cut && y < cut) {
        out =
            origin + center + axis * (sign * .25f * (k + (x - cut) / (x - y)));
        return true;
      }
    }
    return false;
  };
  Point top, bottom;
  if (!edge(-1, top) || !edge(1, bottom) || cv::norm(top - a) > .22 * len ||
      cv::norm(bottom - b) > .22 * len)
    return false;
  a = top;
  b = bottom;
  return true;
}
inline bool refine(const cv::Mat &frame, std::vector<Point> &points,
                   const Ranging &solver, bool big) {
  auto p = points;
  if (p.size() != 4 || !bar(frame, p[0], p[3]) || !bar(frame, p[1], p[2]))
    return false;
  auto result = solver.solve(p, big);
  if (result.status != "ok" || result.rms > 1.5)
    return false;
  points = p;
  return true;
}
} // namespace photometry
