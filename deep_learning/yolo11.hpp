#pragma once
#include "armor.hpp"
#include <list>
extern "C" void *load_ir(const char *);
extern "C" void free_ir(void *);
extern "C" bool predict(void *, float *, float *);
namespace auto_aim {
class YOLO11 {
public:
  explicit YOLO11(const std::string &);
  std::list<Armor> detect(const cv::Mat &, int);

private:
  std::unique_ptr<void, decltype(&free_ir)> model_{nullptr, free_ir};
  double min_confidence_;
  const int class_num_ = 38;
  const float score_threshold_ = 0.7, nms_threshold_ = 0.3;
  bool check_name(const Armor &) const;
  bool check_type(const Armor &) const;
  cv::Point2f get_center_norm(const cv::Mat &, const cv::Point2f &) const;
  void sort_keypoints(std::vector<cv::Point2f> &);
  std::list<Armor> parse(double, cv::Mat &, const cv::Mat &, int);
};
} // namespace auto_aim
