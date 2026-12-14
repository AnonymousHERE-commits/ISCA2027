/*
 * splicev::PedestrianScript -- deterministic, distance-triggered pedestrian motion.
 *
 * Attach to an <actor> (skinned, animated) or to a <model> (e.g. a labelled mannequin).
 * The pedestrian stands at <start> until the ego's front-bumper gap to start.x falls to
 * <trigger_gap> (or until <start_delay> seconds when no gap is given), then walks the straight
 * segment start -> end at <speed> and stops at <end>.  This is exactly the rule of
 * splicev_hil.scenarios.truth.PedestrianMotion, so the evaluator can reconstruct every position.
 *
 * Actors: the plugin sets the actor's trajectory pose (world = origin * trajectory, the
 * gz::sim::Actor convention) and advances the animation time with the distance walked, as
 * the upstream FollowActor system does; the actor's SDF pose provides the root height.
 * Models: a static (visual-only) mannequin is moved through its Pose component; a dynamic
 * model receives a world-pose command every step.
 *
 * Ground truth: each step (rate-limited) the pedestrian's ground position is published as a
 * gz.msgs.Pose_V on <truth_topic> (name = entity name, header stamp = simulation time).
 *
 * Parameters
 *   <ego_model>          name of the ego model (default "ego")
 *   <ego_front_offset>   ego origin -> front bumper along +x (m, default 2.25)
 *   <trigger_gap>        optional gap (m) that starts the walk
 *   <start_delay>        start time (s) when no trigger gap is given (default 0)
 *   <speed>              walking speed (m/s)
 *   <start>, <end>       "x y" ground positions (m)
 *   <height_offset>      optional world z of the root (default: actor origin z, model 0)
 *   <animation_x_vel>    animation seconds per metre walked (default 4.58837 for walk.dae)
 *   <truth_topic>        ground-truth topic (default /splicev/truth/pedestrians)
 *   <truth_rate>         publication rate in Hz of simulation time (default 100)
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

#include <gz/common/Console.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Vector2.hh>
#include <gz/msgs/pose_v.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Actor.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/components/Static.hh>
#include <gz/transport/Node.hh>

namespace splicev
{
class PedestrianScript : public gz::sim::System,
                         public gz::sim::ISystemConfigure,
                         public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity &_entity,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 gz::sim::EntityComponentManager &_ecm,
                 gz::sim::EventManager &) override
  {
    this->entity = _entity;
    auto nameComp = _ecm.Component<gz::sim::components::Name>(_entity);
    this->name = nameComp ? nameComp->Data() : std::string("pedestrian");

    this->egoName = _sdf->Get<std::string>("ego_model", "ego").first;
    this->egoFront = _sdf->Get<double>("ego_front_offset", 2.25).first;
    this->hasTrigger = _sdf->HasElement("trigger_gap");
    this->triggerGap = _sdf->Get<double>("trigger_gap", 0.0).first;
    this->startDelay = _sdf->Get<double>("start_delay", 0.0).first;
    this->speed = _sdf->Get<double>("speed", 1.4).first;
    this->start = _sdf->Get<gz::math::Vector2d>("start", gz::math::Vector2d::Zero).first;
    this->end = _sdf->Get<gz::math::Vector2d>("end", this->start).first;
    this->hasHeight = _sdf->HasElement("height_offset");
    this->heightOffset = _sdf->Get<double>("height_offset", 0.0).first;
    this->animXVel = _sdf->Get<double>("animation_x_vel", 4.58837).first;
    this->truthTopic = _sdf->Get<std::string>("truth_topic", "/splicev/truth/pedestrians").first;
    const double rate = _sdf->Get<double>("truth_rate", 100.0).first;
    this->truthPeriod = rate > 0.0 ? 1.0 / rate : 0.01;

    const gz::math::Vector2d d = this->end - this->start;
    this->pathLength = d.Length();
    this->yaw = this->pathLength > 1e-9 ? std::atan2(d.Y(), d.X()) : 0.0;

    auto actorComp = _ecm.Component<gz::sim::components::Actor>(_entity);
    this->isActor = actorComp != nullptr;
    if (this->isActor)
    {
      auto poseComp = _ecm.Component<gz::sim::components::Pose>(_entity);
      this->origin = poseComp ? poseComp->Data() : gz::math::Pose3d::Zero;
      // Animation: the first animation of the actor, driven by this plugin's time.
      std::string animation = _sdf->Get<std::string>("animation", "").first;
      if (animation.empty() && actorComp->Data().AnimationCount() > 0)
        animation = actorComp->Data().AnimationByIndex(0)->Name();
      if (!animation.empty())
      {
        auto animName = _ecm.Component<gz::sim::components::AnimationName>(_entity);
        if (animName == nullptr)
          _ecm.CreateComponent(_entity, gz::sim::components::AnimationName(animation));
        else
          *animName = gz::sim::components::AnimationName(animation);
        _ecm.SetChanged(_entity, gz::sim::components::AnimationName::typeId,
                        gz::sim::ComponentState::OneTimeChange);
      }
      if (_ecm.Component<gz::sim::components::AnimationTime>(_entity) == nullptr)
        _ecm.CreateComponent(_entity, gz::sim::components::AnimationTime());
      // A trajectory pose overrides any SDF script trajectory.
      const gz::math::Pose3d traj = this->origin.Inverse() * this->WorldPose(this->start);
      if (_ecm.Component<gz::sim::components::TrajectoryPose>(_entity) == nullptr)
        _ecm.CreateComponent(_entity, gz::sim::components::TrajectoryPose(traj));
    }

    this->pub = this->node.Advertise<gz::msgs::Pose_V>(this->truthTopic);
    gzmsg << "[splicev::PedestrianScript] " << this->name << (this->isActor ? " (actor)" : " (model)")
          << " start " << this->start << " end " << this->end << " speed " << this->speed
          << (this->hasTrigger ? " trigger_gap " + std::to_string(this->triggerGap) : " start_delay "
              + std::to_string(this->startDelay)) << std::endl;
  }

  void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused)
      return;
    const double t = std::chrono::duration<double>(_info.simTime).count();

    if (!this->started && this->speed > 0.0)
    {
      bool fire = false;
      if (this->hasTrigger)
      {
        if (this->ego == gz::sim::kNullEntity)
          this->ego = _ecm.EntityByComponents(gz::sim::components::Name(this->egoName),
                                              gz::sim::components::Model());
        if (this->ego != gz::sim::kNullEntity)
        {
          const gz::math::Pose3d egoPose = gz::sim::worldPose(this->ego, _ecm);
          const double gap = this->start.X() - (egoPose.Pos().X() + this->egoFront);
          fire = gap <= this->triggerGap;
        }
      }
      else
      {
        fire = t >= this->startDelay;
      }
      if (fire)
      {
        this->started = true;
        this->tStart = t;
        gzmsg << "[splicev::PedestrianScript] " << this->name << " starts at t = " << t << " s" << std::endl;
      }
    }

    const double walked = this->started ? std::min(this->pathLength, this->speed * (t - this->tStart)) : 0.0;
    const double a = this->pathLength > 1e-9 ? walked / this->pathLength : 0.0;
    const gz::math::Vector2d p = this->start + (this->end - this->start) * a;
    const gz::math::Pose3d world = this->WorldPose(p);

    if (this->isActor)
    {
      auto trajComp = _ecm.Component<gz::sim::components::TrajectoryPose>(this->entity);
      if (trajComp != nullptr)
      {
        *trajComp = gz::sim::components::TrajectoryPose(this->origin.Inverse() * world);
        _ecm.SetChanged(this->entity, gz::sim::components::TrajectoryPose::typeId,
                        gz::sim::ComponentState::OneTimeChange);
      }
      auto animTime = _ecm.Component<gz::sim::components::AnimationTime>(this->entity);
      if (animTime != nullptr && walked > this->lastWalked)
      {
        const auto inc = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>((walked - this->lastWalked) * this->animXVel));
        *animTime = gz::sim::components::AnimationTime(animTime->Data() + inc);
        _ecm.SetChanged(this->entity, gz::sim::components::AnimationTime::typeId,
                        gz::sim::ComponentState::OneTimeChange);
      }
    }
    else if (walked != this->lastWalked || !this->placed)
    {
      // A static, visual-only mannequin has no physics free group, so a world-pose command
      // may be ignored by the physics engine; its Pose component (relative to the world for
      // a top-level model) is what rendering and the bounding-box cameras read.
      auto staticComp = _ecm.Component<gz::sim::components::Static>(this->entity);
      auto poseComp = _ecm.Component<gz::sim::components::Pose>(this->entity);
      if (staticComp != nullptr && staticComp->Data() && poseComp != nullptr)
      {
        *poseComp = gz::sim::components::Pose(world);
        _ecm.SetChanged(this->entity, gz::sim::components::Pose::typeId,
                        gz::sim::ComponentState::OneTimeChange);
      }
      else
      {
        gz::sim::Model(this->entity).SetWorldPoseCmd(_ecm, world);
      }
      this->placed = true;
    }
    this->lastWalked = walked;

    if (t - this->lastTruth >= this->truthPeriod - 1e-9)
    {
      this->lastTruth = t;
      gz::msgs::Pose_V msg;
      const int64_t sec = static_cast<int64_t>(std::floor(t));
      const int32_t nsec = static_cast<int32_t>(std::llround((t - std::floor(t)) * 1e9) % 1000000000LL);
      msg.mutable_header()->mutable_stamp()->set_sec(sec);
      msg.mutable_header()->mutable_stamp()->set_nsec(nsec);
      auto *pose = msg.add_pose();
      pose->set_name(this->name);
      // ros_gz_bridge maps each Pose to a TransformStamped from the pose's own header:
      // stamp -> header.stamp, data "frame_id" -> header.frame_id,
      // data "child_frame_id" -> child_frame_id (the instance name the recorder keys on).
      auto *hdr = pose->mutable_header();
      hdr->mutable_stamp()->set_sec(sec);
      hdr->mutable_stamp()->set_nsec(nsec);
      auto *frame = hdr->add_data();
      frame->set_key("frame_id");
      frame->add_value("world");
      auto *child = hdr->add_data();
      child->set_key("child_frame_id");
      child->add_value(this->name);
      gz::msgs::Set(pose, gz::math::Pose3d(p.X(), p.Y(), 0.0, 0.0, 0.0, this->yaw));
      this->pub.Publish(msg);
    }
  }

private:
  gz::math::Pose3d WorldPose(const gz::math::Vector2d &_p) const
  {
    double z = 0.0;
    if (this->hasHeight)
      z = this->heightOffset;
    else if (this->isActor)
      z = this->origin.Pos().Z();
    return gz::math::Pose3d(_p.X(), _p.Y(), z, 0.0, 0.0, this->yaw);
  }

  gz::sim::Entity entity{gz::sim::kNullEntity};
  gz::sim::Entity ego{gz::sim::kNullEntity};
  std::string name;
  std::string egoName{"ego"};
  std::string truthTopic;
  bool isActor{false};
  bool hasTrigger{false};
  bool hasHeight{false};
  bool started{false};
  bool placed{false};
  double egoFront{2.25};
  double triggerGap{0.0};
  double startDelay{0.0};
  double speed{1.4};
  double heightOffset{0.0};
  double animXVel{4.58837};
  double pathLength{0.0};
  double yaw{0.0};
  double tStart{0.0};
  double lastWalked{0.0};
  double lastTruth{-1e9};
  double truthPeriod{0.01};
  gz::math::Vector2d start;
  gz::math::Vector2d end;
  gz::math::Pose3d origin;
  gz::transport::Node node;
  gz::transport::Node::Publisher pub;
};
}  // namespace splicev

GZ_ADD_PLUGIN(splicev::PedestrianScript, gz::sim::System,
              splicev::PedestrianScript::ISystemConfigure,
              splicev::PedestrianScript::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(splicev::PedestrianScript, "splicev::PedestrianScript")
