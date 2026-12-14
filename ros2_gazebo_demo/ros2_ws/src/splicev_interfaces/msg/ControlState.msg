std_msgs/Header header
float64 v
float64 v_cmd
float64 a_cmd
string mode            # CRUISE | BRAKE | STOPPED | MRM
string reason
int32 hazard_id        # -1 when none
float64 hazard_gap_m   # NaN when none
float64 obs_age_s      # NaN before the first observation
