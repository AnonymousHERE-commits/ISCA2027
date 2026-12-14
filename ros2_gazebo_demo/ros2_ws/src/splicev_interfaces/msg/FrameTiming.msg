# One resolved camera frame (every offered frame resolves exactly once).
# header.stamp = capture time on the simulation clock; header.frame_id = camera frame.
std_msgs/Header header
uint16 camera_id
uint64 frame_id
uint8 status                       # splicev_hil.results.Status (0 = OK)
string status_name
string backend_kind                # MOCK | ORACLE | SOFTWARE | HARDWARE | REPLAY
string model_version               # Dpub | DFP32 | Db | M | H | native-int8 | mock | oracle | replay
uint16 n_detections
float64 host_callback_result_ms    # NaN when not available (host clock)
float64 device_service_ms          # NaN when not available (board clock: paper boundary)
float64 board_response_ms          # NaN when not available (board clock)
float64 sim_age_ms                 # simulation time at publication minus capture stamp
string error
