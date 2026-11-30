// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Crossroads intersection demo (minimal NLOS layout):
//   - car (west) + bicycle (south) + solid SW corner wall
//   - south-road east-side wall (bike's right, west face toward the car)
//   - no traffic lights or crosswalks
//
// Vehicle reference frame: Z up, X forward, Y left.
// Controls:
//   Car:      W/S throttle/brake, A/D steer
//   Bicycle:  Arrow keys (Up/Down/Left/Right)
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "chrono/core/ChDataPath.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChBody.h"
#include "chrono/assets/ChVisualShapeBox.h"
#include "chrono/assets/ChVisualShapeCylinder.h"
#include "chrono/assets/ChVisualShapeSphere.h"

#include "chrono_vehicle/ChWorldFrame.h"
#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/driver/ChInteractiveDriver.h"
#include "chrono_vehicle/terrain/RigidTerrain.h"

#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/utils/ChVehicleUtilsJSON.h"
#include "chrono_vehicle/wheeled_vehicle/vehicle/WheeledVehicle.h"

#include "chrono_thirdparty/filesystem/path.h"

#include "crossroads_export.h"

#ifdef CHRONO_IRRLICHT
    #include "chrono_vehicle/wheeled_vehicle/ChWheeledVehicleVisualSystemIrrlicht.h"
using namespace irr;
using namespace irr::core;
using namespace irr::scene;
using namespace irr::video;
#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif
#endif

using namespace chrono;
using namespace chrono::vehicle;

// -----------------------------------------------------------------------------

static const double kRoadHalfWidth = 3.5;
static const double kRoadArmLength = 25.0;  // west/south arm length from intersection center (m)
static const double kWallHeight = 3.5;
static const double kWallThickness = 0.45;

// -----------------------------------------------------------------------------

#ifdef CHRONO_IRRLICHT
/// Track held keys. Irrlicht events can be missed when GUI sub-widgets have focus,
/// so we also poll the OS keyboard state each frame on Windows.
struct KeyStateTracker : public irr::IEventReceiver {
    bool w = false;
    bool s = false;
    bool a = false;
    bool d = false;
    bool up = false;
    bool down = false;
    bool left = false;
    bool right = false;

    void PollHeldKeys() {
#ifdef _WIN32
        auto key_down = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
        w = key_down('W');
        s = key_down('S');
        a = key_down('A');
        d = key_down('D');
        up = key_down(VK_UP) || key_down('I');
        down = key_down(VK_DOWN) || key_down('K');
        left = key_down(VK_LEFT) || key_down('J');
        right = key_down(VK_RIGHT) || key_down('L');
#endif
    }

    bool OnEvent(const irr::SEvent& event) override {
        if (event.EventType != irr::EET_KEY_INPUT_EVENT)
            return false;
        const bool pressed = event.KeyInput.PressedDown;
        switch (event.KeyInput.Key) {
            case irr::KEY_KEY_W:
                w = pressed;
                break;
            case irr::KEY_KEY_S:
                s = pressed;
                break;
            case irr::KEY_KEY_A:
                a = pressed;
                break;
            case irr::KEY_KEY_D:
                d = pressed;
                break;
            case irr::KEY_UP:
                up = pressed;
                break;
            case irr::KEY_DOWN:
                this->down = pressed;
                break;
            case irr::KEY_LEFT:
                left = pressed;
                break;
            case irr::KEY_RIGHT:
                right = pressed;
                break;
            case irr::KEY_KEY_I:
                up = pressed;
                break;
            case irr::KEY_KEY_K:
                this->down = pressed;
                break;
            case irr::KEY_KEY_J:
                left = pressed;
                break;
            case irr::KEY_KEY_L:
                right = pressed;
                break;
            default:
                return false;
        }
        return false;  // do not consume; allow Chrono vehicle driver events too
    }
};
#endif

/// Keyboard-controlled bicycle (Arrow keys).
class InteractiveBicycle {
  public:
    InteractiveBicycle(ChSystemSMC* sys, const ChCoordsys<>& init)
        : m_wheel_radius(0.35), m_rear_offset(-0.30), m_wheelbase(1.00), m_speed(0), m_heading(0) {
        ChMatrix33<> rot(init.rot);
        m_pos = init.pos;
        ChVector3d fwd = rot.GetAxisX();
        m_heading = std::atan2(fwd.y(), fwd.x());

        m_frame = chrono_types::make_shared<ChBody>();
        m_frame->SetFixed(true);
        m_frame->SetMass(1.0);
        m_frame->SetInertiaXX(ChVector3d(1, 1, 1));
        sys->AddBody(m_frame);

        BuildVisuals();
        ApplyPose();
    }

    void Synchronize(double /*time*/) {}

    void SetAutoForward(bool enabled) { m_auto_forward = enabled; }

    void Advance(double dt
#ifdef CHRONO_IRRLICHT
                 ,
                 const KeyStateTracker* keys
#else
                 ,
                 const void* keys
#endif
    ) {
        // Auto export: 1.5 m north (+Y) per 1.0 s export interval at constant speed.
        const double max_speed = m_auto_forward ? crossroads::kAutoExportBikeSpeed : 7.0;
        const double accel = m_auto_forward ? 1.0e6 : 5.0;
        const double brake = 8.0;
        const double coast = m_auto_forward ? 1.5 : 2.5;
        const double steer_rate = 2.2;

        if (keys) {
#ifdef CHRONO_IRRLICHT
            const bool forward = m_auto_forward || keys->up;
            const bool reverse = !m_auto_forward && keys->down;
            if (forward)
                m_speed = std::min(max_speed, m_speed + accel * dt);
            else if (reverse)
                m_speed = std::max(-max_speed * 0.35, m_speed - brake * dt);
            else if (std::abs(m_speed) > 0.01)
                m_speed *= std::max(0.0, 1.0 - coast * dt);

            if (std::abs(m_speed) > 0.05 && !m_auto_forward) {
                double steer_sign = (m_speed >= 0) ? 1.0 : -1.0;
                if (keys->left)
                    m_heading += steer_sign * steer_rate * dt;
                if (keys->right)
                    m_heading -= steer_sign * steer_rate * dt;
            }
#endif
        } else if (m_auto_forward) {
            m_speed = max_speed;
        }

        ChVector3d fwd(std::cos(m_heading), std::sin(m_heading), 0);
        m_pos += fwd * m_speed * dt;
        ApplyPose();
    }

    ChVector3d GetPos() const { return m_frame->GetPos(); }
    ChQuaternion<> GetRot() const { return m_frame->GetRot(); }

  private:
    void BuildVisuals() {
        // Chrono-only bike + rider. Local: X fwd, Y left, Z up. Wheels // east wall.
        auto add_box = [this](const ChVector3d& size, const ChVector3d& offset, const ChColor& col) {
            auto shape = chrono_types::make_shared<ChVisualShapeBox>(size.x(), size.y(), size.z());
            shape->SetColor(col);
            m_frame->AddVisualShape(shape, ChFrame<>(offset));
        };
        auto add_wheel = [this](double radius, double width, const ChVector3d& offset, const ChColor& col) {
            auto shape = chrono_types::make_shared<ChVisualShapeCylinder>(radius, width);
            shape->SetColor(col);
            m_frame->AddVisualShape(shape, ChFrame<>(offset, QuatFromAngleX(CH_PI_2)));
        };
        auto add_sphere = [this](double radius, const ChVector3d& offset, const ChColor& col) {
            auto shape = chrono_types::make_shared<ChVisualShapeSphere>(radius);
            shape->SetColor(col);
            m_frame->AddVisualShape(shape, ChFrame<>(offset));
        };
        auto add_tube = [this](const ChVector3d& a, const ChVector3d& b, double thickness_y, double section,
                               const ChColor& col) {
            ChVector3d d = b - a;
            double len = d.Length();
            if (len < 1e-9)
                return;
            d /= len;
            const double alpha = std::atan2(d.z(), d.x());
            auto shape = chrono_types::make_shared<ChVisualShapeBox>(len, thickness_y, section);
            shape->SetColor(col);
            m_frame->AddVisualShape(shape, ChFrame<>(0.5 * (a + b), QuatFromAngleY(-alpha)));
        };

        // Same appearance as former solid_proxy cube: diffuse-looking RGB (0.95, 0.95, 0.95).
        // Chrono Irrlicht only stores display color (no Mitsuba BSDF here).
        const ChColor mat(0.95f, 0.95f, 0.95f);
        const double r_wheel = 0.35;
        const double w_tire = 0.25;
        const double th = 0.10;
        const double sec = 0.04;

        const ChVector3d rear(-0.30, 0.0, 0.0);
        const ChVector3d front(0.70, 0.0, 0.0);
        // Seat junction = top of seat tube / rear of top tube (rider sits here)
        const ChVector3d seat(-0.10, 0.0, 0.58);
        const ChVector3d head_tube(0.40, 0.0, 0.50);  // front end of top tube

        add_wheel(r_wheel, w_tire, rear, mat);
        add_wheel(r_wheel, w_tire, front, mat);

        add_tube(seat, head_tube, th, sec, mat);  // top tube
        add_tube(rear, seat, th, sec, mat);       // seat tube (inclined rear→seat)
        add_tube(front, seat, th, sec, mat);      // inclined stay: front wheel → seat

        // Rider sits on top tube (lowered so torso meets the tube)
        const ChVector3d sit = 0.5 * (seat + head_tube);  // mid top tube
        add_box(ChVector3d(0.28, 0.20, 0.42), sit + ChVector3d(0.0, 0.0, 0.18), mat);  // torso
        add_sphere(0.10, sit + ChVector3d(0.08, 0.0, 0.49), mat);                      // head
        add_box(ChVector3d(0.24, 0.06, 0.06), sit + ChVector3d(0.16, 0.12, 0.23), mat);  // arm R
        add_box(ChVector3d(0.24, 0.06, 0.06), sit + ChVector3d(0.16, -0.12, 0.23), mat); // arm L
    }

    void ApplyPose() {
        ChQuaternion<> rot = QuatFromAngleZ(m_heading);
        m_frame->SetPos(m_pos + ChVector3d(0, 0, m_wheel_radius));
        m_frame->SetRot(rot);
    }

    ChVector3d m_pos;
    double m_heading;
    double m_speed;
    bool m_auto_forward = false;
    double m_wheel_radius;
    double m_rear_offset;
    double m_wheelbase;
    std::shared_ptr<ChBody> m_frame;
};

// -----------------------------------------------------------------------------

static std::shared_ptr<ChBody> AddFixedWall(ChSystemSMC* sys,
                                            const ChVector3d& pos,
                                            double sx,
                                            double sy,
                                            double sz,
                                            const ChColor& color) {
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetFriction(0.5f);
    mat->SetRestitution(0.0f);
    mat->SetYoungModulus(2e8f);

    auto wall = chrono_types::make_shared<ChBodyEasyBox>(sx, sy, sz, 1000.0, true, true, mat);
    wall->SetFixed(true);
    wall->SetPos(pos);
    wall->GetVisualShape(0)->SetColor(color);
    sys->AddBody(wall);
    return wall;
}

/// East-side wall along the south (bike) approach, on the bike's right (+X).
/// Runs parallel to bike travel (+Y); west face points toward the west-road car.
static void AddSouthRoadEastSideWall(ChSystemSMC* sys) {
    const ChColor wall_color(0.55f, 0.55f, 0.58f);
    const double W = kRoadHalfWidth;
    const double h = kWallHeight;
    const double hz = h * 0.5;
    const double inner_x = W + kWallThickness * 0.5;

    AddFixedWall(sys, ChVector3d(inner_x, -kRoadArmLength * 0.5, hz), kWallThickness, kRoadArmLength, h,
                 wall_color);
}

/// Solid SW corner block between the west (car) and south (bike) approaches.
static void AddSouthwestCornerWall(ChSystemSMC* sys) {
    const ChColor wall_color(0.55f, 0.55f, 0.58f);
    const double W = kRoadHalfWidth;
    const double h = kWallHeight;
    const double hz = h * 0.5;
    const double inner = W + kWallThickness * 0.5;
    const double leg = kRoadArmLength - inner;

    // One filled block replacing the former L-shaped south + west legs.
    AddFixedWall(sys, ChVector3d(-inner - leg * 0.5, -inner - leg * 0.5, hz), leg, leg, h, wall_color);
}

/// Visual-only marker for the mitransient relay patch on the south-road east wall.
static void AddNlosRelayWallMarker(ChSystemSMC* sys) {
    const crossroads::NlosPlacement nlos = crossroads::ComputeNlosPlacement();

    auto relay_body = chrono_types::make_shared<ChBody>();
    relay_body->SetFixed(true);
    relay_body->SetPos(nlos.relay_center);
    relay_body->EnableCollision(false);
    auto relay_shape = chrono_types::make_shared<ChVisualShapeBox>(0.02, kRoadArmLength, kWallHeight);
    relay_shape->SetColor(ChColor(0.82f, 0.82f, 0.86f));
    relay_body->AddVisualShape(relay_shape);
    sys->AddBody(relay_body);

    std::cout << "  relay wall face: " << nlos.inner_corner << "  relay center: " << nlos.relay_center << "\n";
}

/// Visual-only NLOS capture meter (black cube) and laser (red sphere) on the west-road car roof.
static void AddNlosDeviceMarkersOnCar(WheeledVehicle& car) {
    const crossroads::NlosPlacement nlos = crossroads::ComputeNlosPlacement();

    const double cube_size = 0.35;
    const double sphere_radius = 0.15;
    const ChColor sensor_color(0.05f, 0.05f, 0.05f);
    const ChColor laser_color(0.92f, 0.08f, 0.08f);
    const ChVector3d sensor_local = nlos.sensor_car_offset;

    auto chassis = car.GetChassisBody();
    auto sensor_shape = chrono_types::make_shared<ChVisualShapeBox>(cube_size, cube_size, cube_size);
    sensor_shape->SetColor(sensor_color);
    chassis->AddVisualShape(sensor_shape, ChFrame<>(sensor_local, QUNIT));

    const ChVector3d laser_local = sensor_local + ChVector3d(0, 0, cube_size * 0.5 + sphere_radius + 0.05);
    auto laser_shape = chrono_types::make_shared<ChVisualShapeSphere>(sphere_radius);
    laser_shape->SetColor(laser_color);
    chassis->AddVisualShape(laser_shape, ChFrame<>(laser_local, QUNIT));

    std::cout << "NLOS sensor (black cube) on car roof, local offset: " << sensor_local << "\n";
    std::cout << "NLOS laser   (red sphere) on car roof, local offset: " << laser_local << "\n";
    std::cout << "  initial world sensor: " << nlos.sensor_origin << "\n";
}

#ifdef CHRONO_IRRLICHT
static void PollKeyboardDriver(ChInteractiveDriver* driver, KeyStateTracker* keys) {
    if (!driver || !keys)
        return;

    keys->PollHeldKeys();

    if (keys->w) {
        driver->IncreaseThrottle();
        driver->IncreaseThrottle();
        driver->IncreaseThrottle();
    } else if (keys->s) {
        driver->DecreaseThrottle();
        driver->DecreaseThrottle();
    } else {
        driver->ReleasePedals();
    }

    if (keys->a)
        driver->SteeringLeft();
    else if (keys->d)
        driver->SteeringRight();
    else
        driver->SteeringCenter();
}

/// Gentle auto-drive: low initial throttle, ramp faster than the bicycle model.
static void AdvanceAutoDrive(ChInteractiveDriver* driver, double& throttle, double dt) {
    if (!driver)
        return;

    // Hold full throttle; export car X uses kinematic kAutoExportCarSpeed profile.
    const double initial_throttle = 1.0;
    const double max_throttle = 1.0;
    const double ramp_rate = 0.0;

    if (throttle <= 0.0)
        throttle = initial_throttle;
    else
        throttle = std::min(max_throttle, throttle + ramp_rate * dt);

    driver->SetInputMode(ChInteractiveDriver::InputMode::LOCK);
    driver->SetSteering(0.0);
    driver->SetBraking(0.0);
    driver->SetThrottle(throttle);
}
#endif

static RigidTerrain CreateCrossroadsTerrain(ChSystem* sys) {
    RigidTerrain terrain(sys);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetFriction(0.9f);
    mat->SetRestitution(0.01f);
    mat->SetYoungModulus(2e7f);

    const double width = 2.0 * kRoadHalfWidth;
    const double arm = kRoadArmLength;

    // L-shaped SW roads + NE intersection quadrant (fills the visible NE corner gap).
    auto west = terrain.AddPatch(mat, ChCoordsys<>(ChVector3d(-arm * 0.5, 0, 0), QUNIT), arm, width);
    west->SetColor(ChColor(0.25f, 0.25f, 0.28f));
    west->SetTexture(GetVehicleDataFile("terrain/textures/tile4.jpg"), arm, width);

    auto south = terrain.AddPatch(mat, ChCoordsys<>(ChVector3d(0, -arm * 0.5, 0), QUNIT), width, arm);
    south->SetColor(ChColor(0.25f, 0.25f, 0.28f));
    south->SetTexture(GetVehicleDataFile("terrain/textures/tile4.jpg"), width, arm);

    const double q = kRoadHalfWidth;
    auto ne = terrain.AddPatch(mat, ChCoordsys<>(ChVector3d(q * 0.5, q * 0.5, 0), QUNIT), q, q);
    ne->SetColor(ChColor(0.25f, 0.25f, 0.28f));
    ne->SetTexture(GetVehicleDataFile("terrain/textures/tile4.jpg"), q, q);

    terrain.Initialize();
    return terrain;
}

static void InitializeAudi(WheeledVehicle& car) {
    car.SetChassisVisualizationType(VisualizationType::MESH);
    car.SetSuspensionVisualizationType(VisualizationType::PRIMITIVES);
    car.SetSteeringVisualizationType(VisualizationType::PRIMITIVES);
    car.SetWheelVisualizationType(VisualizationType::MESH);

    auto engine = ReadEngineJSON(GetVehicleDataFile("audi/json/audi_EngineSimpleMap.json"));
    auto transmission = ReadTransmissionJSON(GetVehicleDataFile("audi/json/audi_AutomaticTransmissionSimpleMap.json"));
    auto powertrain = chrono_types::make_shared<ChPowertrainAssembly>(engine, transmission);
    car.InitializePowertrain(powertrain);

    for (auto& axle : car.GetAxles()) {
        for (auto& wheel : axle->GetWheels()) {
            auto tire = ReadTireJSON(GetVehicleDataFile("audi/json/audi_TMeasyTire.json"));
            car.InitializeTire(tire, wheel, VisualizationType::MESH);
        }
    }

    // Chassis MTL uses map_d = Chassis1_Opacity.jpg (glass UV islands darkened for transparency).
    // Irrlicht enables EMT_TRANSPARENT_ALPHA_CHANNEL when an opacity texture is present.
}

// -----------------------------------------------------------------------------

namespace {

void EnsureChronoDataPaths() {
    auto probe = filesystem::path(GetVehicleDataFile("audi/json/audi_Vehicle.json"));
    if (probe.is_file())
        return;

    if (const char* env = std::getenv("CHRONO_DATA_PATH")) {
        std::string root(env);
        if (!root.empty() && root.back() != '/' && root.back() != '\\')
            root += '/';
        SetChronoDataPath(root);
        SetVehicleDataPath(root + "vehicle/");
    }
}

}  // namespace

// -----------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    EnsureChronoDataPaths();

    std::cout << "Copyright (c) projectchrono.org\nChrono version: " << CHRONO_VERSION << std::endl;
    std::cout << "Crossroads demo: car (west) + bicycle (south) + SW corner + south-road east wall.\n";

#ifndef CHRONO_IRRLICHT
    std::cerr << "This demo requires Irrlicht. Rebuild with CH_ENABLE_MODULE_IRRLICHT=ON.\n";
    return 1;
#else
    crossroads::ExportSettings export_settings = crossroads::ParseExportSettings(argc, argv);
    crossroads::MitsubaExportWriter mitsuba_export(export_settings);

    const double step = crossroads::kSimulationStepSize;
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(-9.81 * ChWorldFrame::Vertical());
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);

    RigidTerrain terrain = CreateCrossroadsTerrain(&sys);

    WheeledVehicle car(&sys, GetVehicleDataFile("audi/json/audi_Vehicle.json"), false, false);
    car.Initialize(ChCoordsys<>(ChVector3d(-crossroads::kCarSpawnDistanceFromCenter, 0, 0.5), QUNIT));
    InitializeAudi(car);
    if (export_settings.auto_drive) {
        car.GetChassisBody()->SetPosDt(
            ChVector3d(crossroads::kAutoExportCarSpeed, 0, 0));
    }

    // Heading π/2 + 5°: bike/rider plane at ~5° to south relay wall (YZ), not parallel.
    InteractiveBicycle bike(
        &sys, ChCoordsys<>(ChVector3d(0, -crossroads::kBikeSpawnDistanceFromCenter, 0),
                           QuatFromAngleZ(CH_PI_2 + CH_DEG_TO_RAD * 5.0)));
    if (export_settings.auto_bike)
        bike.SetAutoForward(true);

    AddSouthRoadEastSideWall(&sys);
    AddSouthwestCornerWall(&sys);
    AddNlosRelayWallMarker(&sys);
    AddNlosDeviceMarkersOnCar(car);

    if (mitsuba_export.IsEnabled())
        mitsuba_export.WriteStaticScene();

    // Interactive driver: poll keyboard every step so holding W works
    auto car_driver = chrono_types::make_shared<ChInteractiveDriver>(static_cast<ChVehicle&>(car));
    car_driver->SetSteeringDelta(0.04);
    car_driver->SetThrottleDelta(0.04);
    car_driver->SetBrakingDelta(0.04);
    car_driver->SetStepsize(step);
    car_driver->SetGains(12.0, 12.0, 12.0, 12.0);
    car_driver->Initialize();

    auto vis = chrono_types::make_shared<ChWheeledVehicleVisualSystemIrrlicht>();
    vis->SetWindowTitle("Crossroads: Car + Bicycle");
    vis->SetWindowSize(1280, 800);
    vis->SetChaseCamera(ChVector3d(0, 0, 1.75), 14.0, 0.5);
    vis->AttachVehicle(&car);
    vis->AttachDriver(car_driver.get());

    // Register BEFORE Initialize so we receive arrow keys before the chase camera steals them.
    KeyStateTracker key_tracker;
    vis->AddUserEventReceiver(&key_tracker);

    vis->Initialize();
    vis->AddLightDirectional();
    vis->AddSkyBox();
    vis->AddLogo();

    std::cout << "Car:      HOLD W=forward, S=brake, A/D=steer\n";
    std::cout << "Bicycle:  HOLD Arrow keys OR I/J/K/L\n";
    std::cout << "Click the 3D view (not the side panel). Esc to exit.\n";
    if (mitsuba_export.IsEnabled()) {
        const double export_interval_s = export_settings.every_n_steps * step;
        std::cout << "Export:   writing frames to " << export_settings.output_dir << "\n";
        std::cout << "          every " << export_settings.every_n_steps << " steps (~"
                  << export_interval_s << " s)\n";
        std::cout << "          Render scripts: D:\\chrono\\workspace\\chrono-main\\src\\demos\\vehicle\\crossroads\\\n";
        std::cout << "          LOS:  python D:\\chrono\\workspace\\chrono-main\\src\\demos\\vehicle\\crossroads\\render_transient_crossroads.py --input "
                  << export_settings.output_dir << " --variant cuda_ad_rgb\n";
        std::cout << "          NLOS: python D:\\chrono\\workspace\\chrono-main\\src\\demos\\vehicle\\crossroads\\render_nlos_crossroads.py --input "
                  << export_settings.output_dir << " --variant cuda_ad_rgb\n";
        std::cout << "          Or run: D:\\chrono\\workspace\\chrono-main\\src\\demos\\vehicle\\crossroads\\run_auto_export_10.ps1\n";
        if (export_settings.auto_drive)
            std::cout << "          auto-drive ON (car creeps forward, gentle ramp)\n";
        if (export_settings.auto_bike)
            std::cout << "          auto-bike ON (bicycle forward toward intersection, slow)\n";
        if (export_settings.max_frames > 0)
            std::cout << "          will stop after " << export_settings.max_frames << " frames\n";
    }

    car.EnableRealtime(!mitsuba_export.IsEnabled());

    long step_number = 0;
    int export_frame = 0;
    double auto_drive_throttle = 0.0;
    crossroads::BodyPose car_export_reference{};
    bool have_car_export_reference = false;
    crossroads::BodyPose bike_export_reference{};
    bool have_bike_export_reference = false;
    bool export_complete_logged = false;

    while (vis->Run()) {
        double time = sys.GetChTime();

#ifdef CHRONO_IRRLICHT
        if (export_settings.auto_drive) {
            AdvanceAutoDrive(car_driver.get(), auto_drive_throttle, step);
        } else {
            car_driver->SetInputMode(ChInteractiveDriver::InputMode::KEYBOARD);
            PollKeyboardDriver(car_driver.get(), &key_tracker);
        }
#endif

        vis->BeginScene();

        car_driver->Synchronize(time);
        terrain.Synchronize(time);

        car_driver->Advance(step);
        terrain.Advance(step);

        DriverInputs car_inputs = car_driver->GetInputs();

        car.Synchronize(time, car_inputs, terrain);
        bike.Synchronize(time);

        car.Advance(step);
        bike.Advance(step, &key_tracker);

        sys.DoStepDynamics(step);

        vis->Synchronize(time, car_inputs);
        vis->Render();
        vis->Advance(step);
        vis->EndScene();

        if (mitsuba_export.ShouldExportStep(step_number)) {
            if (!mitsuba_export.ReachedFrameLimit(export_frame)) {
                auto chassis = car.GetChassisBody();
                crossroads::BodyPose measured_car;
                measured_car.pos = chassis->GetPos();
                measured_car.rot = chassis->GetRot();
                measured_car.size = ChVector3d(4.63, 1.89, 1.42);
                if (export_settings.auto_drive)
                    measured_car.pos.x() = crossroads::AutoExportCarPosX(time);

                crossroads::BodyPose car_pose;
                if (export_settings.auto_drive) {
                    if (!have_car_export_reference) {
                        car_export_reference = measured_car;
                        have_car_export_reference = true;
                    }
                    car_pose = crossroads::FlattenCarPoseToTranslation(measured_car, car_export_reference);
                } else {
                    car_pose = measured_car;
                }

                const crossroads::NlosPlacement nlos = crossroads::ComputeNlosPlacement();
                crossroads::CameraPose camera =
                    crossroads::ComputeCarMountedCamera(car_pose, nlos.sensor_car_offset);

                crossroads::BodyPose measured_bike;
                measured_bike.pos = bike.GetPos();
                measured_bike.rot = bike.GetRot();
                measured_bike.size = ChVector3d(1.50, 0.30, 1.38);
                if (export_settings.auto_bike) {
                    measured_bike.pos.x() = 0.0;
                    measured_bike.pos.y() = crossroads::AutoExportBikePosY(time);
                }

                crossroads::BodyPose bike_pose;
                if (export_settings.auto_bike) {
                    if (!have_bike_export_reference) {
                        bike_export_reference = measured_bike;
                        bike_export_reference.pos.x() = 0.0;
                        have_bike_export_reference = true;
                    }
                    bike_pose = crossroads::FlattenBikePoseToTranslation(measured_bike, bike_export_reference);
                } else {
                    bike_pose = measured_bike;
                }

                mitsuba_export.WriteFrame(export_frame, time, camera, car_pose, bike_pose);
                ++export_frame;
            }
        }

        ++step_number;

        if (mitsuba_export.IsEnabled() && export_settings.max_frames > 0 &&
            export_frame >= export_settings.max_frames && !export_complete_logged) {
            std::cout << "Export complete: " << export_frame << " frames in "
                      << export_settings.output_dir << std::endl;
            export_complete_logged = true;
        }

        if (export_settings.auto_drive && crossroads::AutoExportCarReachedIntersection(time)) {
            std::cout << "Car reached intersection (x=0, t=" << time << " s). Closing.\n";
            vis->Quit();
        }
    }

    return 0;
#endif
}
