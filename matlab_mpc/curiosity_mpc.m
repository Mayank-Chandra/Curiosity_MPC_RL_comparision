function curiosity_mpc()
    % ROS 2 setup
    node = ros2node("/curiosity_matlab_mpc");
    % Best-effort subscribers also match reliable publishers
    odomSub = ros2subscriber(node, '/odom', 'nav_msgs/Odometry', 'Reliability', 'besteffort');
    imuSub  = ros2subscriber(node, '/imu/data', 'sensor_msgs/Imu', 'Reliability', 'besteffort');
    cmdPub  = ros2publisher(node, '/curiosity/cmd', 'std_msgs/Float64MultiArray');
    cmdMsg  = ros2message(cmdPub);

    % Rover and MPC parameters
    dt_mpc     = 0.10;
    N          = 12;
    wheel_r    = 0.24;
    track_w    = 1.16;
    wheelbase  = 1.10;
    rear_ratio = -0.5;    % rear steer = rear_ratio * front steer

    steer_lim   = 0.55;
    v_lim       = 1.2;
    d_steer_lim = 0.20;
    d_v_lim     = 0.35;
    tilt_warn   = deg2rad(22);

    % Square lap reference anchored at the bottom-left spawn pose:
    % traverses all 4 edges (all 4 corners) CCW (or CW if ccw=false) and returns to start.
    lap.half_size    = 20.0;    % Half of the side length (m) -> side = 24.0 m
    lap.corner_blend = 1.2;     % Heading blend distance (m) before each corner
    lap.n_laps       = 1.0;
    lap.ds_ref       = 0.10;    % Arc spacing (m) per step (1.0 m/s at dt 0.1)
    lap.ccw          = true;    % true = left turns (CCW), false = right turns (CW)

    Q_pos = 8.0;
    Q_yaw = 2.5;
    R_v   = 0.2;
    R_d   = 0.5;
    R_dv  = 1.0;
    R_dd  = 2.0;

    u0 = [0.4 * ones(1, N), zeros(1, N)];
    lb = [zeros(1, N), -steer_lim * ones(1, N)];
    ub = [v_lim * ones(1, N), steer_lim * ones(1, N)];

    % Rate limits as linear constraints (smooth, unlike abs() in nonlcon)
    D = eye(N) - diag(ones(N - 1, 1), -1);
    A = [blkdiag(D, D); -blkdiag(D, D)];

    opts = optimoptions('fmincon', ...
        'Algorithm', 'sqp', 'Display', 'off', ...
        'MaxIterations', 40, 'StepTolerance', 1e-4);

    prev_v     = 0.0;
    prev_delta = 0.0;
    rate       = rateControl(1 / dt_mpc);

    % Lap progress state (initialized on first valid odometry message)
    lap_initialized = false;
    prev_s          = 0.0;
    lap_progress    = 0.0;   % In laps: 0.0 -> lap.n_laps
    loop_count      = 0;

    % Benchmark CSV + MAT logger setup
    log_dir = fullfile(pwd, 'benchmarks', 'logs');
    if ~exist(log_dir, 'dir')
        mkdir(log_dir);
    end
    run_stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    csv_path  = fullfile(log_dir, sprintf('mpc_square_%s.csv', run_stamp));
    mat_path  = fullfile(log_dir, sprintf('mpc_square_%s.mat', run_stamp));

    log_headers = { ...
        't_sec', 'x', 'y', 'yaw', 'roll_deg', 'pitch_deg', ...
        'dist_goal', 'v_cmd', 'delta_cmd', 'tilt_scale', 'solve_ms', 'exitflag'};

    % A Map is a handle object, so the cleanup function sees values added later
    store = containers.Map('KeyType', 'char', 'ValueType', 'any');
    store('rows')   = zeros(0, numel(log_headers));
    store('lap')    = lap;
    t_start = tic;
    cleanup = onCleanup(@() shutdown_mpc( ...
        cmdPub, cmdMsg, csv_path, mat_path, log_headers, store, dt_mpc));

    disp('curiosity_mpc (square lap, bottom-left start) running. Ctrl+C to Stop');

    while true
        odomMsg = odomSub.LatestMessage;
        imuMsg  = imuSub.LatestMessage;
        loop_count = loop_count + 1;

        if isempty(odomMsg)
            if mod(loop_count, 20) == 0
                fprintf('[WAIT] No message on /odom yet. Check the topic name and that the sim is unpaused.\n');
            end
            waitfor(rate);
            continue;
        end

        x = double(odomMsg.pose.pose.position.x);
        y = double(odomMsg.pose.pose.position.y);
        q = odomMsg.pose.pose.orientation;
        yaw = quat_to_yaw(q.w, q.x, q.y, q.z);

        if ~lap_initialized
            lap = build_square_lap(lap, [x, y], yaw);
            store('lap') = lap;
            prev_s = 0.0;
            lap_initialized = true;
        end

        % Progress along the path, handling the wrap at the start/finish point
        s_proj = project_onto_square(x, y, lap);
        ds = mod(s_proj - prev_s + 0.5 * lap.perimeter, lap.perimeter) - 0.5 * lap.perimeter;
        ds = max(-1.5, min(1.5, ds));    % Guard against odometry jumps
        lap_progress = lap_progress + ds / lap.perimeter;
        prev_s = s_proj;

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

        % Remaining lap arc length in meters (stored in dist_goal for CSV parity)
        rem_laps = max(0.0, lap.n_laps - lap_progress);
        rem_arc  = rem_laps * lap.perimeter;

        if lap_progress >= lap.n_laps
            publish_cmd(cmdPub, cmdMsg, zeros(1, 10));
            fprintf('Square lap complete (progress=%.3f / %.2f, rem_arc=%.2f m), %d rows logged\n', ...
                lap_progress, lap.n_laps, rem_arc, size(store('rows'), 1));
            break;
        end

        % Build N-step receding horizon reference along the square
        ref_horiz = zeros(N, 3);
        for k = 1:N
            [rx, ry, ryaw] = sample_square_lap(s_proj + k * lap.ds_ref, lap);
            ref_horiz(k, :) = [rx, ry, ryaw];
        end

        % Receding Horizon MPC
        % Speed cap ramps down at the rate limit, so the problem stays feasible
        ub_step = ub;
        ub_step(1:N) = max(v_lim * tilt_scale, prev_v - (1:N) * d_v_lim);

        e1 = [1; zeros(N - 1, 1)];
        step_lim  = [d_v_lim * ones(N, 1); d_steer_lim * ones(N, 1)];
        prev_term = [prev_v * e1; prev_delta * e1];
        b = [step_lim + prev_term; step_lim - prev_term];

        cost_fn = @(u) mpc_lap_cost(u, [x, y, yaw], ref_horiz, dt_mpc, N, wheelbase, ...
            rear_ratio, prev_v, prev_delta, Q_pos, Q_yaw, R_v, R_d, R_dv, R_dd);

        t_solve = tic;
        [u_opt, ~, exitflag, output] = fmincon( ...
            cost_fn, u0, A, b, [], [], lb, ub_step, [], opts);
        solve_ms = toc(t_solve) * 1e3;

        if solve_ms > dt_mpc * 1e3
            fprintf('[WARN] MPC solve overrun: %.1f ms > %.1f ms\n', solve_ms, dt_mpc * 1e3);
        end

        if exitflag < 0 && output.constrviolation > 1e-3
            fprintf('[WARN] MPC infeasible (exitflag %d), stopping\n', exitflag);
            v_cmd     = 0.0;
            delta_cmd = 0.0;
            u0        = zeros(1, 2 * N);
        else
            v_cmd     = u_opt(1);
            delta_cmd = u_opt(N + 1);
            % Shift the solution one step for the next warm start
            u0 = [u_opt(2:N), u_opt(N), u_opt(N + 2:end), u_opt(end)];
        end
        prev_v     = v_cmd;
        prev_delta = delta_cmd;

        store('rows') = [store('rows'); ...
            toc(t_start), x, y, yaw, roll_deg, pitch_deg, ...
            rem_arc, v_cmd, delta_cmd, tilt_scale, solve_ms, double(exitflag)];

        steer_F = delta_cmd;
        steer_B = rear_ratio * delta_cmd;

        [beta, yaw_rate] = kinematics(v_cmd, delta_cmd, wheelbase, rear_ratio);
        v_x = v_cmd * cos(beta);
        v_L = v_x - 0.5 * track_w * yaw_rate;
        v_R = v_x + 0.5 * track_w * yaw_rate;

        w_L = v_L / wheel_r;
        w_R = v_R / wheel_r;
        cmd_vec = [steer_F, steer_F, steer_B, steer_B, w_L, w_R, w_L, w_R, w_L, w_R];
        cmd_vec(5:10) = max(-15.0, min(15.0, cmd_vec(5:10)));

        publish_cmd(cmdPub, cmdMsg, cmd_vec);
        if mod(loop_count, 10) == 0
            fprintf('[RUN] x=%.2f y=%.2f prog=%.3f v=%.2f steer=%.2f w_L=%.2f w_R=%.2f\n', ...
                x, y, lap_progress, v_cmd, delta_cmd, cmd_vec(5), cmd_vec(6));
        end
        waitfor(rate);
    end
end

function lap = build_square_lap(lap, p0, yaw0)
    side = 2.0 * lap.half_size;
    % Bottom-left corner start -> along edge 1 -> corner 2 -> edge 2 -> corner 3 -> edge 3 -> corner 4 -> edge 4 -> back to start
    local = [
        0.0,  0.0;
        side, 0.0;
        side, side;
        0.0,  side;
        0.0,  0.0
    ];
    if ~lap.ccw
        local(:, 2) = -local(:, 2);    % Mirror for right turns (CW)
    end
    R = [cos(yaw0), -sin(yaw0); sin(yaw0), cos(yaw0)];
    lap.pts = p0 + local * R';
    lap.center = mean(lap.pts(1:4, :), 1);
    seg = diff(lap.pts, 1, 1);
    lap.seg_lens  = hypot(seg(:, 1), seg(:, 2));
    lap.seg_yaws  = atan2(seg(:, 2), seg(:, 1));
    lap.seg_cum   = [0; cumsum(lap.seg_lens)];
    lap.perimeter = lap.seg_cum(end);
end

function s_best = project_onto_square(x, y, lap)
    dist_best = inf;
    s_best = 0.0;
    for i = 1:numel(lap.seg_lens)
        a  = lap.pts(i, :);
        ab = lap.pts(i + 1, :) - a;
        denom = sum(ab .^ 2);
        if denom < 1e-12
            t = 0.0;
        else
            t = max(0.0, min(1.0, dot([x, y] - a, ab) / denom));
        end
        d  = norm([x, y] - (a + t * ab));
        if d < dist_best
            dist_best = d;
            s_best = lap.seg_cum(i) + t * lap.seg_lens(i);
        end
    end
end

function [rx, ry, ryaw] = sample_square_lap(s, lap)
    n_seg = numel(lap.seg_lens);
    s = mod(s, lap.perimeter);
    i = find(s <= lap.seg_cum(2:end) + 1e-9, 1);
    if isempty(i)
        i = n_seg;
    end
    t = (s - lap.seg_cum(i)) / max(lap.seg_lens(i), 1e-9);
    t = max(0.0, min(1.0, t));
    pos = lap.pts(i, :) + t * (lap.pts(i + 1, :) - lap.pts(i, :));
    rx = pos(1);
    ry = pos(2);

    % Blend the heading toward the next edge near corners
    ryaw = lap.seg_yaws(i);
    rem_seg = (1.0 - t) * lap.seg_lens(i);
    if rem_seg < lap.corner_blend
        yaw_next = lap.seg_yaws(mod(i, n_seg) + 1);
        alpha = 1.0 - rem_seg / lap.corner_blend;
        ryaw = wrap_pi(ryaw + alpha * wrap_pi(yaw_next - ryaw));
    end
end

function [beta, yaw_rate] = kinematics(v, d_front, L, rear_ratio)
    % Bicycle model with front and rear steering, reference point mid-wheelbase
    d_rear   = rear_ratio * d_front;
    beta     = atan(0.5 * (tan(d_front) + tan(d_rear)));
    yaw_rate = v * cos(beta) * (tan(d_front) - tan(d_rear)) / L;
end

function J = mpc_lap_cost(u, state, ref_horiz, dt, N, L, rear_ratio, v_prev, d_prev, ...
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

        [beta, yaw_rate] = kinematics(v, d, L, rear_ratio);
        px  = px + dt * v * cos(yaw + beta);
        py  = py + dt * v * sin(yaw + beta);
        yaw = wrap_pi(yaw + dt * yaw_rate);

        err_pos = [ref_horiz(k, 1) - px, ref_horiz(k, 2) - py];
        err_yaw = wrap_pi(ref_horiz(k, 3) - yaw);

        J = J + Q_pos * sum(err_pos .^ 2) + Q_yaw * (err_yaw ^ 2);
        J = J + R_v * (v ^ 2) + R_d * (d ^ 2);
        J = J + R_dv * ((v - v_last) ^ 2) + R_dd * ((d - d_last) ^ 2);

        v_last = v;
        d_last = d;
    end
end

function publish_cmd(pub, msg, vec)
    msg.data = double(vec(:));
    send(pub, msg);
end

function yaw = quat_to_yaw(w, x, y, z)
    siny_cosp = 2.0 * (w * z + x * y);
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    yaw = atan2(siny_cosp, cosy_cosp);
end

function [roll, pitch, yaw] = quat_to_rpy(w, x, y, z)
    sinr_cosp = 2.0 * (w * x + y * z);
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    roll = atan2(sinr_cosp, cosr_cosp);

    sinp = 2.0 * (w * y - z * x);
    pitch = asin(max(-1.0, min(1.0, sinp)));
    yaw = quat_to_yaw(w, x, y, z);
end

function a = wrap_pi(a)
    a = atan2(sin(a), cos(a));
end

function shutdown_mpc(pub, msg, csv_path, mat_path, headers, store, dt_mpc)
    % Save before touching ROS: the publisher may already be deleted here
    data = store('rows');
    lap = store('lap');
    if isempty(data)
        fprintf('[LOG] No rows to save\n');
        stop_rover(pub, msg);
        return;
    end
    tbl = array2table(data, 'VariableNames', headers);
    writetable(tbl, csv_path);

    summary = struct( ...
        'lap_center', lap.center, ...
        'lap_half_size', lap.half_size, ...
        'lap_perimeter', lap.perimeter, ...
        'lap_n_laps', lap.n_laps, ...
        'dt_mpc', dt_mpc, ...
        'samples', size(data, 1), ...
        'duration_sec', data(end, 1), ...
        'final_rem_arc_m', data(end, 7), ...
        'peak_abs_roll_deg', max(abs(data(:, 5))), ...
        'peak_abs_pitch_deg', max(abs(data(:, 6))), ...
        'mean_solve_ms', mean(data(:, 11)), ...
        'p95_solve_ms', prctile(data(:, 11), 95), ...
        'overrun_rate', mean(data(:, 11) > dt_mpc * 1000.0));

    save(mat_path, 'tbl', 'data', 'headers', 'summary', 'lap');
    fprintf('[LOG] Saved %d rows -> %s\n', size(data, 1), csv_path);
    fprintf('[LOG] final_rem_arc=%.3f m | peak_roll=%.2f deg | peak_pitch=%.2f deg | solve_ms mean/p95=%.1f/%.1f\n', ...
        summary.final_rem_arc_m, summary.peak_abs_roll_deg, summary.peak_abs_pitch_deg, ...
        summary.mean_solve_ms, summary.p95_solve_ms);
    stop_rover(pub, msg);
end

function stop_rover(pub, msg)
    try
        publish_cmd(pub, msg, zeros(1, 10));
    catch err
        fprintf('[WARN] Could not send stop command in cleanup: %s\n', err.message);
    end
end