#include "yolo11.hpp"
#include <yaml-cpp/yaml.h>
namespace auto_aim {
YOLO11::YOLO11(const std::string &path) {
  auto cfg = YAML::LoadFile(path);
  min_confidence_ = cfg["min_confidence"].as<double>();
  model_.reset(load_ir(cfg["model"].as<std::string>().c_str()));
  if (!model_)
    throw std::runtime_error("IR load failed");
}
std::list<Armor> YOLO11::detect(const cv::Mat &frame, int index) {
  double s = 640. / std::max(frame.rows, frame.cols);
  cv::Mat input = cv::Mat::zeros(640, 640, CV_8UC3);
  cv::Size size(int(frame.cols * s), int(frame.rows * s));
  cv::resize(frame, input(cv::Rect({}, size)), size);
  auto blob = cv::dnn::blobFromImage(input, 1. / 255., {}, {}, true);
  cv::Mat output(50, 8400, CV_32F);
  if (!predict(model_.get(), blob.ptr<float>(), output.ptr<float>()))
    throw std::runtime_error("inference failed");
  return parse(s, output, frame, index);
}
std::list<Armor>
YOLO11::parse(double scale, cv::Mat &output, const cv::Mat &bgr_img,
              int frame_count) { // for each row: xywh + classess
  cv::transpose(output, output);

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;
  for (int r = 0; r < output.rows; r++) {
    auto xywh = output.row(r).colRange(0, 4);
    auto scores = output.row(r).colRange(4, 4 + class_num_);
    auto one_key_points = output.row(r).colRange(4 + class_num_, 50);

    std::vector<cv::Point2f> armor_key_points;

    double score;
    cv::Point max_point;
    cv::minMaxLoc(scores, nullptr, &score, nullptr, &max_point);

    if (score < score_threshold_)
      continue;

    auto x = xywh.at<float>(0);
    auto y = xywh.at<float>(1);
    auto w = xywh.at<float>(2);
    auto h = xywh.at<float>(3);
    auto left = static_cast<int>((x - 0.5 * w) / scale);
    auto top = static_cast<int>((y - 0.5 * h) / scale);
    auto width = static_cast<int>(w / scale);
    auto height = static_cast<int>(h / scale);

    for (int i = 0; i < 4; i++) {
      float x = one_key_points.at<float>(0, i * 2 + 0) / scale;
      float y = one_key_points.at<float>(0, i * 2 + 1) / scale;
      cv::Point2f kp = {x, y};
      armor_key_points.push_back(kp);
    }
    ids.emplace_back(max_point.x);
    confidences.emplace_back(score);
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(armor_key_points);
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_,
                    indices);

  std::list<Armor> armors;
  for (const auto &i : indices) {
    sort_keypoints(armors_key_points[i]);
    armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
  }

  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

    if (!check_type(*it)) {
      it = armors.erase(it);
      continue;
    }

    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  return armors;
}

bool YOLO11::check_name(const Armor &armor) const {
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  return name_ok && confidence_ok;
}

bool YOLO11::check_type(const Armor &armor) const {
  auto name_ok =
      (armor.type == ArmorType::small)
          ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
          : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
             armor.name != ArmorName::outpost);

  return name_ok;
}

cv::Point2f YOLO11::get_center_norm(const cv::Mat &bgr_img,
                                    const cv::Point2f &center) const {
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

void YOLO11::sort_keypoints(std::vector<cv::Point2f> &keypoints) {
  if (keypoints.size() != 4) {
    std::cout << "beyond 4!!" << std::endl;
    return;
  }

  std::sort(
      keypoints.begin(), keypoints.end(),
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.y < b.y; });

  std::vector<cv::Point2f> top_points = {keypoints[0], keypoints[1]};
  std::vector<cv::Point2f> bottom_points = {keypoints[2], keypoints[3]};

  std::sort(
      top_points.begin(), top_points.end(),
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.x < b.x; });

  std::sort(
      bottom_points.begin(), bottom_points.end(),
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.x < b.x; });

  keypoints[0] = top_points[0];    // top-left
  keypoints[1] = top_points[1];    // top-right
  keypoints[2] = bottom_points[1]; // bottom-right
  keypoints[3] = bottom_points[0]; // bottom-left
}

} // namespace auto_aim
