# Health of the perception path as seen by the perception node.
uint8 OK = 0
uint8 DEGRADED = 1   # observations arrive, but drops or ages exceed the declared limits
uint8 STALE = 2      # no valid observation within max_result_age_s
uint8 FAULT = 3      # consecutive faults (timeouts, disconnections, backend errors)
std_msgs/Header header
uint8 state
float64 last_observation_age_s
uint32 offered
uint32 completed
uint32 dropped
uint32 faults
float64 coverage_recent
string backend_kind
string model_version
string detail
