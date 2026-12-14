uint32 track_id
uint16 class_id
float32 score
float32 s_m             # gap from the front bumper along the ego heading
float32 l_m             # lateral offset from the ego centreline (left positive)
float32 v_lat           # lateral speed (m/s)
bool in_corridor
bool predicted_entry
bool confirmed
bool relevant
float32 age_s
geometry_msgs/Point position   # ground point now (extrapolated to the stamp), world frame
bool censored                  # feet hidden (bonnet or a nearer object): ranged from the head
bool coasting                  # predicted outside the camera's view, kept on its motion
