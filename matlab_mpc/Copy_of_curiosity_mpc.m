function curiosity_mpc()
    % ROS 2 setup
    node = ros2node("/curiosity_matlab_mpc");
    odomSub = ros2subscriber(node, '/odom', 'nav_msgs/Odometry');
    imuSub  = ros2subscriber(node, '/imu/data', 'sensor_msgs/Imu');
    cmdPub  = ros2publisher(node, '/curiosity/cmd', 'std_msgs/Float64MultiArray');
    cmdMsg  = ros2message(cmdPub);

    % Rover and MPC parameters
    dt_mpc    = 0.10;
    N         = 12;
    wheel_r   = 0.24;
    track_w   = 1.16;
    wheelbase = 1.10;

    steer_lim   = 0.55;
    v_lim       = 1.2;
    d_steer_lim = 0.20;
    d_v_lim     = 0.35;
    tilt_warn   = deg2rad(22);

    goal = [3.0, 10.0]; % Smoke-test goal; change to [15.0, -5.0] for full run

    Q_pos = 8.0;
    Q_yaw = 2.0;
    R_v   = 0.2;
    R_d   = 0.5;
    R_dv  = 1.0;
    R_dd  = 2.0;

    u0 = [0.4 * ones(1, N), zeros(1, N)];
    lb = [zeros(1, N), -steer_lim * ones(1, N)];
    ub = [v_lim * ones(1, N), steer_lim * ones(1, N)];

    opts = optimoptions('fmincon', ...
        'Algorithm', 'sqp', 'Display', 'off', ...
        'MaxIterations', 40, 'StepTolerance', 1e-4);

    prev_v     = 0.0;
    prev_delta = 0.0;
    rate       = rateControl(1 / dt_mpc);
    disp('curiosity_mpc running. Ctrl+C to Stop');

    while true
        odomMsg = odomSub.LatestMessage;
        imuMsg  = imuSub.LatestMessage;

        if isempty(odomMsg)
            waitfor(rate);
            continue;
        end

        x = double(odomMsg.pose.pose.position.x);
        y = double(odomMsg.pose.pose.position.y);
        q = odomMsg.pose.pose.orientation;
        yaw = quat_to_yaw(q.w, q.x, q.y, q.z);

        roll_deg   = 0.0;
        pitch_deg  = 0.0;
        tilt_scale = 1.0;
        if ~isempty(imuMsg)
            qi = imuMsg.orientation;
            [roll, pitch, ~] = quat_to_rpy(qi.w, qi.x, qi.y, qi.z);
            roll_deg  = rad2deg(roll);
            pitch_deg = rad2deg(pitch);
            max_tilt  = max(abs(roll), abs(pitch));
            if max_tilt > tilt_warn
                tilt_scale = max(0.2, 1.0 - (max_tilt - tilt_warn) / deg2rad(20));
            end
        end

        dist_goal = hypot(goal(1) - x, goal(2) - y);
        if dist_goal < 0.25
            publish_cmd(cmdPub, cmdMsg, zeros(1, 10));
            waitfor(rate);
            continue;
        end
        ub_step = ub;
        ub_step(1:N) = v_lim * tilt_scale;
        cost_fn = @(u) mpc_cost(u, [x, y, yaw], goal, dt_mpc, N, wheelbase, ...
            prev_v, prev_delta, Q_pos, Q_yaw, R_v, R_d, R_dv, R_dd);
        nonlcon = @(u) rate_constraints(u, prev_v, prev_delta, d_v_lim, d_steer_lim, N);

        u_opt = fmincon(cost_fn, u0, [], [], [], [], lb, ub_step, nonlcon, opts);

        u0        = u_opt;
        v_cmd     = u_opt(1);
        delta_cmd = u_opt(N + 1);
        prev_v    = v_cmd;
        prev_delta = delta_cmd;
        steer_FL = delta_cmd;
        steer_FR = delta_cmd;
        steer_BL = -0.5 * delta_cmd;
        steer_BR = -0.5 * delta_cmd;

        yaw_rate = (v_cmd / max(wheelbase, 0.3)) * tan(delta_cmd);
        v_L = v_cmd - 0.5 * track_w * yaw_rate;
        v_R = v_cmd + 0.5 * track_w * yaw_rate;

        w_L = v_L / wheel_r;
        w_R = v_R / wheel_r;
        cmd_vec = [steer_FL, steer_FR, steer_BL, steer_BR, w_L, w_R, w_L, w_R, w_L, w_R];
        cmd_vec(5:10) = max(-15.0, min(15.0, cmd_vec(5:10)));

        publish_cmd(cmdPub, cmdMsg, cmd_vec);
        waitfor(rate);
    end
end

function J = mpc_cost(u, state, goal, dt, N, L, v_prev, d_prev, ...
    Q_pos, Q_yaw, R_v, R_d, R_dv, R_dd)

    v_seq = u(1:N);
    d_seq = u(N + 1:2 * N);

    px  = state(1);
    py  = state(2);
    yaw = state(3);

    J      = 0.0;
    v_last = v_prev;
    d_last = d_prev;

    for k = 1:N
        v = v_seq(k);
        d = d_seq(k);

        px  = px + dt * v * cos(yaw);
        py  = py + dt * v * sin(yaw);
        yaw = wrap_pi(yaw + dt * (v / L) * tan(d));

        err_pos  = [goal(1) - px, goal(2) - py];
        goal_yaw = atan2(goal(2) - py, goal(1) - px);
        err_yaw  = wrap_pi(goal_yaw - yaw);

        J = J + Q_pos * sum(err_pos .^ 2) + Q_yaw * (err_yaw ^ 2);
        J = J + R_v * (v ^ 2) + R_d * (d ^ 2);
        J = J + R_dv * ((v - v_last) ^ 2) + R_dd * ((d - d_last) ^ 2);

        v_last = v;
        d_last = d;
    end
end

function [c, ceq] = rate_constraints(u, v_prev, d_prev, dv_lim, dd_lim, N)
    v_seq = u(1:N);
    d_seq = u(N + 1:2 * N);

    dv  = abs(diff([v_prev, v_seq])) - dv_lim;
    dd  = abs(diff([d_prev, d_seq])) - dd_lim;
    c   = [dv(:); dd(:)];
    ceq = [];
end

function publish_cmd(pub, msg, vec)
    msg.data = double(vec(:));
    send(pub, msg);
end

function yaw = quat_to_yaw(w, x, y, z)
    siny_cosp = 2.0 * (w * z + x * y);
    cosy_sinp = 1.0 - 2.0 * (y * y + z * z);
    yaw = atan2(siny_cosp, cosy_sinp);
end

function [roll, pitch, yaw] = quat_to_rpy(w, x, y, z)
    sinr_cosp = 2.0 * (w * x + y * z);
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    roll = atan2(sinr_cosp, cosr_cosp);

    sinp = 2.0 * (w * y - z * x);
    if abs(sinp) >= 1
        pitch = sign(sinp) * (pi / 2);
    else
        pitch = asin(sinp);
    end
    yaw = quat_to_yaw(w, x, y, z);
end

function a = wrap_pi(a)
    a = atan2(sin(a), cos(a));
end
