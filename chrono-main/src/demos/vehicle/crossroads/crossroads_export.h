// Mitsuba / mitransient export helpers for demo_VEH_Crossroads.
#pragma once

#include <string>

#include "chrono/core/ChVector3.h"
#include "chrono/core/ChQuaternion.h"

namespace crossroads {

// Keep in sync with demo_VEH_Crossroads.cpp scene layout.
constexpr double kCarSpawnDistanceFromCenter = 8.0;   // west-road car spawn (m from intersection center)
constexpr double kBikeSpawnDistanceFromCenter = 8.0;  // south-road bike spawn (m from intersection center)
constexpr double kSimulationStepSize = 0.002;          // demo integrator step (s)
constexpr int kDefaultExportEverySteps = 500;          // 1.0 s between frames at 2 ms/step
constexpr int kDefaultExportMaxFrames = 2;
constexpr double kAutoExportFrameIntervalSec = kDefaultExportEverySteps * kSimulationStepSize;
constexpr double kAutoExportCarDeltaXM = 8.0;          // car +X travel per 1.0 s export frame (m); was 4.0
constexpr double kAutoExportBikeDeltaYM = 1.5;         // bike +Y travel per 1.0 s export frame (m)
constexpr double kAutoExportCarSpeed = kAutoExportCarDeltaXM / kAutoExportFrameIntervalSec;
constexpr double kAutoExportBikeSpeed = kAutoExportBikeDeltaYM / kAutoExportFrameIntervalSec;

struct ExportSettings {
    std::string output_dir;
    int every_n_steps = kDefaultExportEverySteps;
    int max_frames = kDefaultExportMaxFrames;
    bool auto_drive = false;
    bool auto_bike = false;
    bool enabled = false;
};

/// Parse --export, --export-every, --export-interval, --export-max-frames, --auto-drive, --auto-bike from argv.
ExportSettings ParseExportSettings(int argc, char* argv[]);

struct CameraPose {
    chrono::ChVector3d origin;
    chrono::ChVector3d target;
    chrono::ChVector3d up;
    double fov_deg = 60.0;
};

struct BodyPose {
    chrono::ChVector3d pos;
    chrono::ChQuaternion<> rot;
    chrono::ChVector3d size;  // full box dimensions (x, y, z)
};

/// NLOS device placement (must stay in sync with render_nlos_crossroads).
struct NlosPlacement {
    chrono::ChVector3d inner_corner;
    chrono::ChVector3d relay_center;
    chrono::ChVector3d sensor_origin;  // initial spawn pose when sensor_mount == "car"
    chrono::ChVector3d laser_origin;
    chrono::ChVector3d sensor_car_offset;
};

/// Compute default NLOS sensor / laser / relay-wall geometry from scene constants.
NlosPlacement ComputeNlosPlacement();

/// Export camera rigidly mounted on the car chassis (not the Irrlicht chase camera).
CameraPose ComputeCarMountedCamera(const BodyPose& car,
                                   const chrono::ChVector3d& local_offset,
                                   double look_ahead_m = 30.0);

/// Auto-export: keep frame-0 height/heading, take only measured X (flat +X translation).
BodyPose FlattenCarPoseToTranslation(const BodyPose& measured, const BodyPose& reference);

/// Kinematic +X for auto-export car (kAutoExportCarDeltaXM per 1.0 s frame interval).
double AutoExportCarPosX(double sim_time);

/// Auto-export: keep frame-0 X/Z/heading, take only measured Y (flat +Y translation).
BodyPose FlattenBikePoseToTranslation(const BodyPose& measured, const BodyPose& reference);

/// Kinematic +Y for auto-export bike (1.5 m per 1.0 s frame interval).
double AutoExportBikePosY(double sim_time);

/// True when auto-export car has reached the intersection center line (x >= 0).
bool AutoExportCarReachedIntersection(double sim_time);

class MitsubaExportWriter {
  public:
    explicit MitsubaExportWriter(const ExportSettings& settings);

    bool IsEnabled() const { return m_settings.enabled; }

    /// Write static/scene.json once (roads, walls, crosswalks, render defaults).
    void WriteStaticScene();

    /// Write frames/NNNNNN.json with camera + dynamic body poses.
    void WriteFrame(int frame_index,
                    double time,
                    const CameraPose& camera,
                    const BodyPose& car,
                    const BodyPose& bike);

    bool ShouldExportStep(long step_number) const;
    bool ReachedFrameLimit(int frame_index) const;

  private:
    ExportSettings m_settings;
    int m_frames_written = 0;
};

}  // namespace crossroads
