#include "crossroads_export.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "chrono/core/ChMatrix33.h"
#include "chrono_thirdparty/filesystem/path.h"

namespace crossroads {

// Keep in sync with demo_VEH_Crossroads.cpp scene constants.
constexpr double kRoadHalfWidth = 3.5;
constexpr double kRoadArmLength = 25.0;
constexpr double kWallHeight = 3.5;
constexpr double kWallThickness = 0.45;
constexpr double kCarSpawnZ = 0.5;
constexpr double kSensorCarOffsetX = 0.5;
constexpr double kSensorCarOffsetY = 0.0;
constexpr double kSensorCarOffsetZ = 1.35;

namespace {

std::string QuatJson(const chrono::ChQuaternion<>& q) {
    std::ostringstream os;
    os << std::setprecision(10) << "[" << q.e0() << ", " << q.e1() << ", " << q.e2() << ", " << q.e3() << "]";
    return os.str();
}

std::string Vec3Json(const chrono::ChVector3d& v) {
    std::ostringstream os;
    os << std::setprecision(10) << "[" << v.x() << ", " << v.y() << ", " << v.z() << "]";
    return os.str();
}

std::string ColorJson(double r, double g, double b) {
    std::ostringstream os;
    os << std::setprecision(4) << "[" << r << ", " << g << ", " << b << "]";
    return os.str();
}

struct StaticBox {
    std::string id;
    chrono::ChVector3d pos;
    chrono::ChVector3d size;
    double r, g, b;
};

std::vector<StaticBox> BuildStaticBoxes() {
    std::vector<StaticBox> boxes;

    auto add = [&](const std::string& id, chrono::ChVector3d pos, double sx, double sy, double sz, double r, double g,
                   double b) { boxes.push_back({id, pos, {sx, sy, sz}, r, g, b}); };

    const double width = 2.0 * kRoadHalfWidth;
    const double arm = kRoadArmLength;
    const double q = kRoadHalfWidth;

    add("road_w", {-arm * 0.5, 0, -0.01}, arm, width, 0.02, 0.25, 0.25, 0.28);
    add("road_s", {0, -arm * 0.5, -0.005}, width, arm, 0.02, 0.25, 0.25, 0.28);
    add("road_ne", {q * 0.5, q * 0.5, -0.005}, q, q, 0.02, 0.25, 0.25, 0.28);

    const double W = kRoadHalfWidth;
    const double h = kWallHeight;
    const double hz = h * 0.5;
    const double inner = W + kWallThickness * 0.5;
    const double leg = kRoadArmLength - inner;

    add("wall_sw", {-inner - leg * 0.5, -inner - leg * 0.5, hz}, leg, leg, h, 0.55, 0.55, 0.58);

    const double inner_x = W + kWallThickness * 0.5;
    add("wall_south_e", {inner_x, -arm * 0.5, hz}, kWallThickness, arm, h, 0.55, 0.55, 0.58);

    return boxes;
}

}  // namespace

NlosPlacement ComputeNlosPlacement() {
    // Keep in sync with render_nlos_crossroads (relay on south-road east wall west face).
    const double W = kRoadHalfWidth;
    const double h = kWallHeight;
    const double hz = h * 0.5;
    const double west_face_x = W;
    const double relay_offset = 0.02;

    NlosPlacement p;
    p.inner_corner = {west_face_x, 0.0, hz};
    p.relay_center = {west_face_x - relay_offset, -kRoadArmLength * 0.5, hz};
    p.sensor_car_offset = {kSensorCarOffsetX, kSensorCarOffsetY, kSensorCarOffsetZ};
    // Initial west-road spawn: car faces +X, device offset in chassis frame.
    p.sensor_origin = {-kCarSpawnDistanceFromCenter + kSensorCarOffsetX, kSensorCarOffsetY,
                       kCarSpawnZ + kSensorCarOffsetZ};
    p.laser_origin = p.sensor_origin;
    return p;
}

CameraPose ComputeCarMountedCamera(const BodyPose& car,
                                   const chrono::ChVector3d& local_offset,
                                   double look_ahead_m) {
    const chrono::ChMatrix33<> rot(car.rot);
    CameraPose camera;
    camera.origin = car.pos + rot * local_offset;
    camera.target = camera.origin + rot.GetAxisX() * look_ahead_m;
    camera.up = chrono::ChVector3d(0, 0, 1);
    camera.fov_deg = 60.0;
    return camera;
}

BodyPose FlattenCarPoseToTranslation(const BodyPose& measured, const BodyPose& reference) {
    BodyPose out = reference;
    out.pos.x() = measured.pos.x();
    out.size = measured.size;
    return out;
}

double AutoExportCarPosX(double sim_time) {
    return -kCarSpawnDistanceFromCenter + kAutoExportCarSpeed * std::max(0.0, sim_time);
}

BodyPose FlattenBikePoseToTranslation(const BodyPose& measured, const BodyPose& reference) {
    BodyPose out = reference;
    out.pos.y() = measured.pos.y();
    out.size = measured.size;
    return out;
}

double AutoExportBikePosY(double sim_time) {
    return -kBikeSpawnDistanceFromCenter + kAutoExportBikeSpeed * std::max(0.0, sim_time);
}

bool AutoExportCarReachedIntersection(double sim_time) {
    return AutoExportCarPosX(sim_time) >= 0.0;
}

ExportSettings ParseExportSettings(int argc, char* argv[]) {
    ExportSettings s;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--export" && i + 1 < argc) {
            s.output_dir = argv[++i];
            s.enabled = true;
        } else if (arg == "--export-every" && i + 1 < argc) {
            s.every_n_steps = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--export-interval" && i + 1 < argc) {
            const double interval_s = std::max(1e-6, std::stod(argv[++i]));
            s.every_n_steps = std::max(1, static_cast<int>(std::lround(interval_s / kSimulationStepSize)));
        } else if (arg == "--export-max-frames" && i + 1 < argc) {
            s.max_frames = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--auto-drive") {
            s.auto_drive = true;
        } else if (arg == "--auto-bike") {
            s.auto_bike = true;
        }
    }
    return s;
}

MitsubaExportWriter::MitsubaExportWriter(const ExportSettings& settings) : m_settings(settings) {
    if (!m_settings.enabled)
        return;

    const filesystem::path root(m_settings.output_dir);
    filesystem::create_directory(root);
    filesystem::create_directory(root / "frames");

    std::cout << "Mitsuba export enabled: " << m_settings.output_dir << "\n";
    std::cout << "  every " << m_settings.every_n_steps << " steps (~"
              << m_settings.every_n_steps * kSimulationStepSize << " s)";
    if (m_settings.max_frames > 0)
        std::cout << ", max " << m_settings.max_frames << " frames";
    if (m_settings.auto_drive)
        std::cout << ", auto-drive ON";
    if (m_settings.auto_bike)
        std::cout << ", auto-bike ON";
    std::cout << std::endl;
}

void MitsubaExportWriter::WriteStaticScene() {
    if (!m_settings.enabled)
        return;

    const auto boxes = BuildStaticBoxes();
    const filesystem::path path = filesystem::path(m_settings.output_dir) / "static" / "scene.json";
    filesystem::create_directory(path.parent_path());

    std::ofstream os(path.str());
    os << std::setprecision(10);
    os << "{\n";
    os << "  \"coordinate_system\": \"chrono_z_up\",\n";
    os << "  \"road_half_width\": " << kRoadHalfWidth << ",\n";
    os << "  \"road_arm_length\": " << kRoadArmLength << ",\n";
    os << "  \"car_spawn_distance_from_center\": " << kCarSpawnDistanceFromCenter << ",\n";
    os << "  \"bike_spawn_distance_from_center\": " << kBikeSpawnDistanceFromCenter << ",\n";
    os << "  \"static_boxes\": [\n";
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        os << "    {\n";
        os << "      \"id\": \"" << b.id << "\",\n";
        os << "      \"pos\": " << Vec3Json(b.pos) << ",\n";
        os << "      \"size\": " << Vec3Json(b.size) << ",\n";
        os << "      \"color\": " << ColorJson(b.r, b.g, b.b) << "\n";
        os << "    }";
        if (i + 1 < boxes.size())
            os << ",";
        os << "\n";
    }
    os << "  ],\n";
    os << "  \"dynamic_proxies\": {\n";
    os << "    \"car\": { \"size\": [4.63, 1.89, 1.42], \"color\": [0.15, 0.25, 0.55] },\n";
    os << "    \"bike\": { \"size\": [1.50, 0.30, 1.38], \"color\": [0.95, 0.95, 0.95] },\n";
    os << "    \"bike_model\": {\n";
    os << "      \"use_detailed\": true,\n";
    os << "      \"source\": \"synced with demo_VEH_Crossroads.cpp; diffuse reflectance 0.95 (same as former solid_proxy)\",\n";
    os << "      \"parts_count\": 9,\n";
    os << "      \"material\": {\"type\": \"diffuse\", \"reflectance\": [0.95, 0.95, 0.95]},\n";
    os << "      \"parts\": [\n";
    os << "        {\"id\": \"wheel_rear\", \"shape\": \"wheel_disc\", \"offset\": [-0.30, 0.0, 0.0], \"radius\": 0.25, \"width\": 0.10, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"wheel_front\", \"shape\": \"wheel_disc\", \"offset\": [0.70, 0.0, 0.0], \"radius\": 0.25, \"width\": 0.10, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"top_tube\", \"shape\": \"tube\", \"a\": [-0.10, 0.0, 0.58], \"b\": [0.40, 0.0, 0.50], \"thickness\": 0.10, \"section\": 0.04, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"seat_tube\", \"shape\": \"tube\", \"a\": [-0.30, 0.0, 0.0], \"b\": [-0.10, 0.0, 0.58], \"thickness\": 0.10, \"section\": 0.04, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"front_stay\", \"shape\": \"tube\", \"a\": [0.70, 0.0, 0.0], \"b\": [-0.10, 0.0, 0.58], \"thickness\": 0.10, \"section\": 0.04, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"rider_torso\", \"offset\": [0.15, 0.0, 0.72], \"size\": [0.28, 0.20, 0.42], \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"rider_head\", \"shape\": \"sphere\", \"offset\": [0.23, 0.0, 1.03], \"radius\": 0.10, \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"arm_right\", \"offset\": [0.31, 0.12, 0.77], \"size\": [0.24, 0.06, 0.06], \"color\": [0.95, 0.95, 0.95], \"reflective\": false},\n";
    os << "        {\"id\": \"arm_left\", \"offset\": [0.31, -0.12, 0.77], \"size\": [0.24, 0.06, 0.06], \"color\": [0.95, 0.95, 0.95], \"reflective\": false}\n";
    os << "      ]\n";
    os << "    }\n";
    os << "  },\n";
    os << "  \"mitsuba\": {\n";
    os << "    \"variant\": \"cuda_ad_rgb\",\n";
    os << "    \"spp\": 128,\n";
    os << "    \"max_depth\": 8,\n";
    os << "    \"film_width\": 128,\n";
    os << "    \"film_height\": 128,\n";
    os << "    \"temporal_bins\": 256,\n";
    os << "    \"start_opl\": 1.85,\n";
    os << "    \"bin_width_opl\": 0.006,\n";
    os << "    \"fov\": 60.0\n";
    os << "  },\n";
    const auto nlos = ComputeNlosPlacement();
    os << "  \"nlos\": {\n";
    os << "    \"relay_wall_id\": \"wall_south_e\",\n";
    os << "    \"relay_wall_mode\": \"wall\",\n";
    os << "    \"relay_wall_face\": \"-X\",\n";
    os << "    \"sensor_mount\": \"car\",\n";
    os << "    \"sensor_car_offset\": " << Vec3Json(nlos.sensor_car_offset) << ",\n";
    os << "    \"camera_car_offset\": " << Vec3Json(nlos.sensor_car_offset) << ",\n";
    os << "    \"laser_fov\": 0.25,\n";
    os << "    \"scan_type\": \"confocal\",\n";
    os << "    \"film_width\": 128,\n";
    os << "    \"film_height\": 128,\n";
    os << "    \"focus_pixel\": [64, 64],\n";
    os << "    \"filter_bounces\": -1,\n";
    os << "    \"laser_irradiance\": [1200.0, 1200.0, 1200.0],\n";
    os << "    \"confocal_scene_refresh_every\": 32,\n";
    os << "    \"confocal_render_opl_mode\": \"laser_bounce\",\n";
    os << "    \"auto_start_opl\": true,\n";
    os << "    \"auto_start_opl_mode\": \"bike_confocal\",\n";
    os << "    \"account_first_and_last_bounces\": false,\n";
    os << "    \"start_opl\": 1.85,\n";
    os << "    \"bin_width_opl\": 0.006,\n";
    os << "    \"temporal_bins\": 256,\n";
    os << "    \"fixed_temporal_bins\": true,\n";
    os << "    \"lpp_mode\": true,\n";
    os << "    \"fbp_patch_half_y\": 1.2,\n";
    os << "    \"include_bike\": true,\n";
    os << "    \"include_car\": false\n";
    os << "  }\n";
    os << "}\n";

    std::cout << "Wrote " << path.str() << std::endl;
}

void MitsubaExportWriter::WriteFrame(int frame_index,
                                       double time,
                                       const CameraPose& camera,
                                       const BodyPose& car,
                                       const BodyPose& bike) {
    if (!m_settings.enabled)
        return;
    if (ReachedFrameLimit(frame_index))
        return;

    std::ostringstream fname;
    fname << "frame_" << std::setw(6) << std::setfill('0') << frame_index << ".json";
    const filesystem::path path = filesystem::path(m_settings.output_dir) / "frames" / fname.str();

    std::ofstream os(path.str());
    os << std::setprecision(10);
    os << "{\n";
    os << "  \"frame\": " << frame_index << ",\n";
    os << "  \"time\": " << time << ",\n";
    os << "  \"camera\": {\n";
    os << "    \"origin\": " << Vec3Json(camera.origin) << ",\n";
    os << "    \"target\": " << Vec3Json(camera.target) << ",\n";
    os << "    \"up\": " << Vec3Json(camera.up) << ",\n";
    os << "    \"fov\": " << camera.fov_deg << "\n";
    os << "  },\n";
    os << "  \"car\": {\n";
    os << "    \"pos\": " << Vec3Json(car.pos) << ",\n";
    os << "    \"rot\": " << QuatJson(car.rot) << ",\n";
    os << "    \"size\": " << Vec3Json(car.size) << "\n";
    os << "  },\n";
    os << "  \"bike\": {\n";
    os << "    \"pos\": " << Vec3Json(bike.pos) << ",\n";
    os << "    \"rot\": " << QuatJson(bike.rot) << ",\n";
    os << "    \"size\": " << Vec3Json(bike.size) << "\n";
    os << "  }\n";
    os << "}\n";

    std::cout << "Wrote " << path.str() << std::endl;
    ++m_frames_written;
}

bool MitsubaExportWriter::ShouldExportStep(long step_number) const {
    return m_settings.enabled && (step_number % m_settings.every_n_steps == 0);
}

bool MitsubaExportWriter::ReachedFrameLimit(int frame_index) const {
    if (m_settings.max_frames <= 0)
        return false;
    return frame_index >= m_settings.max_frames;
}

}  // namespace crossroads
