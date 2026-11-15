#include <kiss_icp/pipeline/KissICP.hpp>
#include <tbb/global_control.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Record = std::map<std::string, std::string>;

std::vector<Record> read_csv(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path);
    std::string line, value;
    std::getline(file, line);
    std::stringstream header(line);
    std::vector<std::string> names;
    while (std::getline(header, value, ',')) {
        if (!value.empty() && value.back() == '\r') value.pop_back();
        names.push_back(value);
    }
    std::vector<Record> rows;
    while (std::getline(file, line)) {
        std::stringstream fields(line);
        Record row;
        size_t i = 0;
        while (std::getline(fields, value, ',')) {
            if (!value.empty() && value.back() == '\r') value.pop_back();
            row[names.at(i++)] = value;
        }
        if (i != names.size()) throw std::runtime_error("Invalid CSV row in " + path);
        rows.push_back(row);
    }
    return rows;
}

int main(int argc, char **argv) try {
    if (argc != 16) throw std::runtime_error(
        "Usage: kiss_pointnext points frames predictions count voxel up_x up_y up_z output open_weight min_range max_range max_points threshold min_motion");
    tbb::global_control threads(tbb::global_control::max_allowed_parallelism, 1);
    const auto frames = read_csv(argv[2]), predictions = read_csv(argv[3]);
    const int count = std::stoi(argv[4]);
    if (count < 1 || count > int(frames.size()) || count != int(predictions.size()))
        throw std::invalid_argument("Frame/prediction count mismatch");
    kiss_icp::pipeline::KISSConfig config;
    config.voxel_size = std::stod(argv[5]);
    config.min_range = std::stod(argv[11]);
    config.max_range = std::stod(argv[12]);
    config.max_points_per_voxel = std::stoi(argv[13]);
    config.initial_threshold = std::stod(argv[14]);
    config.min_motion_th = std::stod(argv[15]);
    config.deskew = true;
    config.weak.enabled = true;
    config.weak.up_world = Eigen::Vector3d(std::stod(argv[6]), std::stod(argv[7]), std::stod(argv[8]));
    if (!config.weak.up_world.allFinite() || config.weak.up_world.norm() < 1e-12)
        throw std::invalid_argument("Invalid gravity direction");
    config.weak.up_world.normalize();
    config.weak.omega_translation = .5;
    config.weak.omega_open_translation = std::stod(argv[10]);
    config.weak.omega_rotation = 0.;
    config.weak.dir_exist_min = 0.; // The checkpoint trains the class and direction-bin heads.
    for (double value : {config.voxel_size, config.min_range, config.max_range,
                         config.initial_threshold, config.min_motion_th, config.weak.omega_open_translation})
        if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite parameter");
    if (config.voxel_size <= 0 || config.min_range < 0 || config.max_range <= config.min_range ||
        config.max_points_per_voxel < 1 || config.initial_threshold <= 0 || config.min_motion_th < 0 ||
        config.weak.omega_open_translation < 0 || config.weak.omega_open_translation > 1)
        throw std::invalid_argument("Invalid parameter bounds");
    kiss_icp::pipeline::KissICP odometry(config);
    std::ifstream points(argv[1], std::ios::binary);
    if (!points) throw std::runtime_error("Cannot open point cache");
    if (std::ifstream(argv[9]).good()) throw std::runtime_error("Output already exists");
    std::ofstream output(argv[9]);
    if (!output) throw std::runtime_error("Cannot create trajectory");
    output << std::setprecision(17);
    for (int i = 0; i < count; ++i) {
        const auto &frame = frames[i], &prediction = predictions[i];
        const size_t n = std::stoul(frame.at("kept_points"));
        if (n < 1) throw std::runtime_error("Empty scan");
        std::vector<char> packed(n * 24);
        points.seekg(std::stoll(frame.at("offset_bytes")));
        points.read(packed.data(), packed.size());
        if (!points) throw std::runtime_error("Truncated scan");
        std::vector<Eigen::Vector3d> cloud;
        std::vector<double> times;
        cloud.reserve(n);
        times.reserve(n);
        for (size_t j = 0; j < n; ++j) {
            float xyz[3];
            double time;
            std::memcpy(xyz, packed.data() + j * 24, 12);
            std::memcpy(&time, packed.data() + j * 24 + 16, 8);
            cloud.emplace_back(xyz[0], xyz[1], xyz[2]);
            if (!cloud.back().allFinite() || !std::isfinite(time)) throw std::runtime_error("Nonfinite point");
            times.push_back(time);
        }
        const auto [low, high] = std::minmax_element(times.begin(), times.end());
        const double lo = *low, hi = *high;
        if (hi <= lo) throw std::runtime_error("Invalid point-time span");
        for (auto &time : times) time = (time - lo) / (hi - lo);
        const double stamp = std::stod(frame.at("time_min")) +
            (std::stod(frame.at("time_max")) - std::stod(frame.at("time_min"))) * .5;
        if (std::stoi(frame.at("frame")) != i || std::stoi(prediction.at("frame")) != i ||
            !std::isfinite(stamp) || !std::isfinite(std::stod(prediction.at("timestamp"))) ||
            std::abs(std::stod(prediction.at("timestamp")) - stamp) > 5e-7)
            throw std::runtime_error("Frame/prediction alignment mismatch");
        auto &prior = odometry.weak_prediction;
        prior.class_id = std::stoi(prediction.at("class_id"));
        prior.class_confidence = std::stod(prediction.at("class_confidence"));
        prior.axis_lidar = Eigen::Vector3d(std::stod(prediction.at("axis_lidar_x")),
            std::stod(prediction.at("axis_lidar_y")), std::stod(prediction.at("axis_lidar_z")));
        if (prior.class_id < 0 || prior.class_id > 2 || !std::isfinite(prior.class_confidence) ||
            prior.class_confidence < 0 || prior.class_confidence > 1 || !prior.axis_lidar.allFinite())
            throw std::runtime_error("Invalid PointNeXt prediction");
        odometry.RegisterFrame(cloud, times);
        const auto pose = odometry.poses().back();
        if (!pose.matrix().allFinite()) throw std::runtime_error("Nonfinite pose");
        const auto q = pose.unit_quaternion();
        const auto t = pose.translation();
        output << stamp << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' '
               << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
    }
    std::cout << "Saved " << count << " poses to " << argv[9] << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
