#ifndef AUTO_AIM__DETECTOR_HPP
#define AUTO_AIM__DETECTOR_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "armor.hpp"
#include "classifier.hpp"

namespace auto_aim {

class Detector {
 public:
  double display_alpha = 1;
  Detector(const std::string& config_path);

  std::list<Armor> detect(const cv::Mat& bgr_img);

 private:
  Classifier classifier_;

  double threshold_;
  double fallback_threshold_;
  std::list<Armor> extract(const cv::Mat& bgr_img, const cv::Mat& binary_img);
  double max_angle_error_;
  double min_lightbar_ratio_, max_lightbar_ratio_;
  double min_lightbar_length_;
  double min_armor_ratio_, max_armor_ratio_;
  double max_side_ratio_;
  double min_confidence_;
  double max_rectangular_error_;

  bool check_geometry(const Lightbar& lightbar) const;
  bool check_geometry(const Armor& armor) const;
  bool check_name(const Armor& armor) const;
  bool check_type(const Armor& armor) const;

  Color get_color(const cv::Mat& bgr_img, const std::vector<cv::Point>& contour) const;
  cv::Mat get_pattern(const cv::Mat& bgr_img, const Armor& armor) const;
  ArmorType get_type(const Armor& armor);
  cv::Point2f get_center_norm(const cv::Mat& bgr_img, const cv::Point2f& center) const;
};
}  // namespace auto_aim
#endif
