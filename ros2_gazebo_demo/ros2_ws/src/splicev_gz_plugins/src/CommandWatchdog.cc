/*
 * splicev::CommandWatchdog -- the ego's command path inside the simulation server.
 *
 * The controller publishes gz.msgs.Twist on <input_topic>.  This system forwards a shaped
 * command to the Ackermann steering system on <output_topic>:
 *
 *  - speed changes are limited to <max_accel> / <max_decel> (m/s^2), the declared braking
 *    model of the experiment;
 *  - if no command has arrived for <timeout> seconds of *simulation* time (controller dead,
 *    bridge stalled, process crashed), the target speed becomes 0 and the vehicle stops at
 *    <timeout_decel>; this runs inside gz-sim, so it outlives every ROS process;
 *  - the yaw rate is scaled with the shaped speed so the steering angle (curvature) of the
 *    last command is kept while decelerating.
 *
 * Before the first command the vehicle holds still (motion is opt-in).  A status line
 * ("state=OK|TIMEOUT|NO_COMMAND v_out=... v_cmd=... age=...") is published on <status_topic>.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include <gz/common/Console.hh>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/msgs/twist.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/transport/Node.hh>

namespace splicev
{
class CommandWatchdog : public gz::sim::System,
                        public gz::sim::ISystemConfigure,
                        public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity &,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 gz::sim::EntityComponentManager &,
                 gz::sim::EventManager &) override
  {
    this->inputTopic = _sdf->Get<std::string>("input_topic", "/ego/cmd_vel").first;
    this->outputTopic = _sdf->Get<std::string>("output_topic", "/model/ego/cmd_vel_safe").first;
    this->statusTopic = _sdf->Get<std::string>("status_topic", "/ego/watchdog").first;
    this->timeout = _sdf->Get<double>("timeout", 0.25).first;
    this->maxDecel = _sdf->Get<double>("max_decel", 8.0).first;
    this->maxAccel = _sdf->Get<double>("max_accel", 2.5).first;
    this->timeoutDecel = _sdf->Get<double>("timeout_decel", 4.0).first;
    this->maxSpeed = _sdf->Get<double>("max_speed", 20.0).first;
    const double rate = _sdf->Get<double>("publish_rate", 100.0).first;
    this->period = rate > 0.0 ? 1.0 / rate : 0.01;

    this->pubCmd = this->node.Advertise<gz::msgs::Twist>(this->outputTopic);
    this->pubStatus = this->node.Advertise<gz::msgs::StringMsg>(this->statusTopic);
    if (!this->node.Subscribe(this->inputTopic, &CommandWatchdog::OnCommand, this))
      gzerr << "[splicev::CommandWatchdog] cannot subscribe to " << this->inputTopic << std::endl;
    gzmsg << "[splicev::CommandWatchdog] " << this->inputTopic << " -> " << this->outputTopic
          << " timeout " << this->timeout << " s, decel " << this->maxDecel << " m/s^2" << std::endl;
  }

  void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &) override
  {
    if (_info.paused)
      return;
    const double t = std::chrono::duration<double>(_info.simTime).count();
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      if (this->fresh)
      {
        this->fresh = false;
        this->haveCommand = true;
        this->lastRx = t;
        this->cmdV = this->latestV;
        this->cmdW = this->latestW;
      }
    }
    const double dt = this->lastStep < 0.0 ? 0.0 : std::max(0.0, t - this->lastStep);
    this->lastStep = t;

    std::string state = "OK";
    double target = std::clamp(this->cmdV, -this->maxSpeed, this->maxSpeed);
    double decel = this->maxDecel;
    if (!this->haveCommand)
    {
      state = "NO_COMMAND";
      target = 0.0;
    }
    else if (t - this->lastRx > this->timeout)
    {
      state = "TIMEOUT";
      target = 0.0;
      decel = this->timeoutDecel;
    }
    const double dv = target - this->vOut;
    const double limit = (dv < 0.0 ? decel : this->maxAccel) * dt;
    this->vOut += std::clamp(dv, -limit, limit);

    double w = 0.0;
    if (state == "OK" && std::abs(this->cmdV) > 1e-3)
      w = this->cmdW * (this->vOut / this->cmdV);

    if (t - this->lastPub >= this->period - 1e-9)
    {
      this->lastPub = t;
      gz::msgs::Twist out;
      out.mutable_linear()->set_x(this->vOut);
      out.mutable_angular()->set_z(w);
      this->pubCmd.Publish(out);
      if (state != this->lastState || t - this->lastStatus >= 0.1)
      {
        this->lastStatus = t;
        this->lastState = state;
        std::ostringstream s;
        s << "state=" << state << " t=" << t << " v_out=" << this->vOut << " v_cmd=" << this->cmdV
          << " age=" << (this->haveCommand ? t - this->lastRx : -1.0);
        gz::msgs::StringMsg msg;
        msg.set_data(s.str());
        this->pubStatus.Publish(msg);
      }
    }
  }

private:
  void OnCommand(const gz::msgs::Twist &_msg)
  {
    std::lock_guard<std::mutex> lock(this->mutex);
    this->latestV = _msg.linear().x();
    this->latestW = _msg.angular().z();
    this->fresh = true;
  }

  gz::transport::Node node;
  gz::transport::Node::Publisher pubCmd;
  gz::transport::Node::Publisher pubStatus;
  std::string inputTopic;
  std::string outputTopic;
  std::string statusTopic;
  std::mutex mutex;
  bool fresh{false};
  bool haveCommand{false};
  double latestV{0.0};
  double latestW{0.0};
  double cmdV{0.0};
  double cmdW{0.0};
  double vOut{0.0};
  double lastRx{0.0};
  double lastStep{-1.0};
  double lastPub{-1e9};
  double lastStatus{-1e9};
  std::string lastState;
  double timeout{0.25};
  double maxDecel{8.0};
  double maxAccel{2.5};
  double timeoutDecel{4.0};
  double maxSpeed{20.0};
  double period{0.01};
};
}  // namespace splicev

GZ_ADD_PLUGIN(splicev::CommandWatchdog, gz::sim::System,
              splicev::CommandWatchdog::ISystemConfigure,
              splicev::CommandWatchdog::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(splicev::CommandWatchdog, "splicev::CommandWatchdog")
