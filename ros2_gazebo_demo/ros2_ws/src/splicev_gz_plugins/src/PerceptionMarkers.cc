/*
 * splicev::PerceptionMarkers -- draws the perception state into the Ogre2 3-D scene.
 *
 * The ROS controller publishes its view of the world as tf2_msgs/TFMessage, bridged to
 * gz.msgs.Pose_V on <input_topic>.  Each entry's name encodes what to draw:
 *
 *   "confirmed|<track>|<label>"   a confirmed, relevant hazard (red column)
 *   "tracked|<track>|<label>"     a tracked detection that is not a hazard (amber column)
 *   "candidate|<track>|<label>"   an unconfirmed detection (green column)
 *   "corridor|<i>"                vertices of the ego corridor polygon (line strip)
 *
 * The label is not drawn: Ogre2 has no TEXT markers (gz-rendering rejects marker type 7).
 *
 * Positions are ground points in the world frame (z ignored).  Markers are sent to the GUI's
 * marker service ("/marker", one-way requests).  Each track has one column whose colour follows
 * its state, and the column of a track that is no longer in the message is deleted at once.
 * (Keying a column by state as well, and leaving vanished ones to their lifetime, left the old
 * column standing where the pedestrian had been: marker lifetimes count simulation time, which
 * in a lockstep run passes several times slower than the wall clock.)  The lifetime remains a
 * fallback for a controller that stops publishing.  The GUI configuration must load the
 * MarkerManager plugin.
 */
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/math/Color.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
#include <gz/msgs/marker.pb.h>
#include <gz/msgs/pose_v.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/transport/Node.hh>

namespace splicev
{
class PerceptionMarkers : public gz::sim::System,
                          public gz::sim::ISystemConfigure
{
public:
  void Configure(const gz::sim::Entity &,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 gz::sim::EntityComponentManager &,
                 gz::sim::EventManager &) override
  {
    this->inputTopic = _sdf->Get<std::string>("input_topic", "/splicev/hazards_gz").first;
    this->ns = _sdf->Get<std::string>("namespace", "splicev").first;
    this->lifetime = _sdf->Get<double>("lifetime", 0.4).first;
    this->service = _sdf->Get<std::string>("marker_service", "/marker").first;
    if (!this->node.Subscribe(this->inputTopic, &PerceptionMarkers::OnPoses, this))
      gzerr << "[splicev::PerceptionMarkers] cannot subscribe to " << this->inputTopic << std::endl;
    gzmsg << "[splicev::PerceptionMarkers] " << this->inputTopic << " -> " << this->service << std::endl;
  }

private:
  /// Name of a pose: ros_gz_bridge puts a TransformStamped's child_frame_id into the pose
  /// header data ("child_frame_id"); a gz-native publisher may use Pose.name instead.
  static std::string PoseName(const gz::msgs::Pose &_p)
  {
    for (int i = 0; i < _p.header().data_size(); ++i)
    {
      const auto &kv = _p.header().data(i);
      if (kv.key() == "child_frame_id" && kv.value_size() > 0)
        return kv.value(0);
    }
    return _p.name();
  }

  static std::vector<std::string> Split(const std::string &_s)
  {
    std::vector<std::string> out;
    std::stringstream ss(_s);
    std::string item;
    while (std::getline(ss, item, '|'))
      out.push_back(item);
    return out;
  }

  void Style(gz::msgs::Marker &_m, const gz::math::Color &_c) const
  {
    gz::msgs::Set(_m.mutable_material()->mutable_ambient(), _c);
    gz::msgs::Set(_m.mutable_material()->mutable_diffuse(), _c);
    gz::msgs::Set(_m.mutable_material()->mutable_emissive(), gz::math::Color(_c.R() * 0.6f, _c.G() * 0.6f,
                                                                              _c.B() * 0.6f, _c.A()));
    const int64_t ns = static_cast<int64_t>(this->lifetime * 1e9);
    _m.mutable_lifetime()->set_sec(ns / 1000000000LL);
    _m.mutable_lifetime()->set_nsec(static_cast<int32_t>(ns % 1000000000LL));
  }

  void OnPoses(const gz::msgs::Pose_V &_msg)
  {
    std::lock_guard<std::mutex> lock(this->mutex);
    std::vector<gz::math::Vector3d> corridor;
    std::set<uint64_t> now;
    for (int i = 0; i < _msg.pose_size(); ++i)
    {
      const auto &p = _msg.pose(i);
      const auto parts = Split(PoseName(p));
      if (parts.empty())
        continue;
      const std::string &kind = parts[0];
      const double x = p.position().x();
      const double y = p.position().y();
      if (kind == "corridor")
      {
        corridor.emplace_back(x, y, 0.05);
        continue;
      }
      gz::math::Color color(0.1f, 0.85f, 0.2f, 0.45f);
      if (kind == "confirmed")
        color = gz::math::Color(0.95f, 0.1f, 0.1f, 0.55f);
      else if (kind == "tracked")
        color = gz::math::Color(0.95f, 0.7f, 0.1f, 0.5f);
      const std::string track = parts.size() > 1 ? parts[1] : std::to_string(i);
      const uint64_t id = std::hash<std::string>{}(track) & 0x7fffffffULL;   // one column per track
      now.insert(id);

      gz::msgs::Marker column;
      column.set_ns(this->ns);
      column.set_id(id);
      column.set_action(gz::msgs::Marker::ADD_MODIFY);
      column.set_type(gz::msgs::Marker::CYLINDER);
      column.set_visibility(gz::msgs::Marker::GUI);
      gz::msgs::Set(column.mutable_pose(), gz::math::Pose3d(x, y, 0.9, 0, 0, 0));
      gz::msgs::Set(column.mutable_scale(), gz::math::Vector3d(0.7, 0.7, 1.8));
      this->Style(column, color);
      this->node.Request(this->service, column);
    }
    for (const uint64_t id : this->drawn)
    {
      if (now.count(id) != 0)
        continue;
      gz::msgs::Marker gone;           // the track ended: remove its column now
      gone.set_ns(this->ns);
      gone.set_id(id);
      gone.set_action(gz::msgs::Marker::DELETE_MARKER);
      this->node.Request(this->service, gone);
    }
    this->drawn = std::move(now);
    if (corridor.size() >= 2)
    {
      gz::msgs::Marker strip;
      strip.set_ns(this->ns + "_corridor");
      strip.set_id(1);
      strip.set_action(gz::msgs::Marker::ADD_MODIFY);
      strip.set_type(gz::msgs::Marker::LINE_STRIP);
      strip.set_visibility(gz::msgs::Marker::GUI);
      for (const auto &v : corridor)
        gz::msgs::Set(strip.add_point(), v);
      gz::msgs::Set(strip.add_point(), corridor.front());
      this->Style(strip, gz::math::Color(0.2f, 0.6f, 1.0f, 1.0f));
      this->node.Request(this->service, strip);
    }
  }

  gz::transport::Node node;
  std::mutex mutex;
  std::string inputTopic;
  std::string ns{"splicev"};
  std::string service{"/marker"};
  double lifetime{0.4};
  std::set<uint64_t> drawn;            // columns on screen after the last message
};
}  // namespace splicev

GZ_ADD_PLUGIN(splicev::PerceptionMarkers, gz::sim::System,
              splicev::PerceptionMarkers::ISystemConfigure)
GZ_ADD_PLUGIN_ALIAS(splicev::PerceptionMarkers, "splicev::PerceptionMarkers")
