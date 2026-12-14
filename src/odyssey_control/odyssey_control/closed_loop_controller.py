"""Closed-loop go-to-goal controller.

Subscribes to nav_msgs/Odometry (topic set by the `odom_topic` parameter),
publishes geometry_msgs/Twist on `cmd_vel`, and drives the robot to an (x, y)
goal in the odometry frame using a simple proportional controller.

Goals can be given as parameters at startup or sent at runtime on the `goal`
topic (geometry_msgs/Point, z is ignored).

Logging
-------
INFO   startup parameters, goal start, turn/drive mode changes, progress once
       per `progress_log_period` seconds, goal summary (reached / preempted /
       aborted), odometry lost/recovered.
WARN   stall (no progress toward goal), odometry jumps, odometry loss.
DEBUG  one line per control cycle with pose, errors, command and measured
       velocity. Enable with:  --ros-args --log-level closed_loop_controller:=debug
CSV    if `csv_log_path` is set, one row per control cycle while a goal is
       active, for plotting/offline analysis.
"""

import csv
import math
import os

import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry


def yaw_from_quaternion(q):
    """Extract yaw (rotation about Z) from a geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(a):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, limit):
    return max(-limit, min(limit, v))


class GoalRun:
    """Book-keeping for one goal, used for logging and the end-of-goal summary."""

    def __init__(self, goal):
        self.goal = goal
        self.started = False        # becomes True on the first cycle with valid odometry
        self.start_time = None
        self.start_pose = None      # (x, y, yaw)
        self.path_length = 0.0      # metres actually travelled (sum of odometry steps)
        self.last_xy = None
        self.mode = None            # 'TURN' or 'DRIVE'
        self.cycles = 0
        self.saturated_cycles = 0   # cycles where a command hit its max limit
        self.best_dist = math.inf   # closest approach so far, for stall detection
        self.best_dist_time = None


class ClosedLoopController(Node):
    # Frames attached to the robot itself. Odometry whose parent frame is one of
    # these describes one part of the robot relative to another, not the robot's
    # pose in the world, so its position and heading will not change as it moves.
    ROBOT_FRAMES = {'base_link', 'base_footprint', 'body', 'base', 'trunk'}

    def __init__(self):
        super().__init__('closed_loop_controller')

        # ---- Parameters ----
        # odom/local is body-relative (base_footprint -> body) and never tracks motion,
        # so it cannot be used here. ground_truth reports pose in the 'world' frame.
        self.declare_parameter('odom_topic', 'odom/ground_truth')
        self.declare_parameter('cmd_vel_topic', 'cmd_vel')
        self.declare_parameter('control_rate_hz', 20.0)
        self.declare_parameter('goal_x', float('nan'))         # NaN = no goal at start
        self.declare_parameter('goal_y', float('nan'))
        self.declare_parameter('k_linear', 0.5)
        self.declare_parameter('k_angular', 1.5)
        self.declare_parameter('max_linear', 0.5)              # m/s
        self.declare_parameter('max_angular', 1.0)             # rad/s
        self.declare_parameter('goal_tolerance', 0.05)         # m
        self.declare_parameter('heading_tolerance', 0.3)       # rad; turn in place above this
        self.declare_parameter('odom_timeout', 0.5)            # s; stop if odom goes stale
        # Logging
        self.declare_parameter('progress_log_period', 1.0)     # s between INFO progress lines
        self.declare_parameter('stall_timeout', 5.0)           # s without 1 cm of progress -> WARN
        self.declare_parameter('odom_jump_threshold', 0.5)     # m between odom msgs -> WARN
        self.declare_parameter('csv_log_path', '')             # '' = CSV logging off

        p = lambda name: self.get_parameter(name).value
        odom_topic = p('odom_topic')
        cmd_vel_topic = p('cmd_vel_topic')
        self.k_lin = p('k_linear')
        self.k_ang = p('k_angular')
        self.max_lin = p('max_linear')
        self.max_ang = p('max_angular')
        self.goal_tol = p('goal_tolerance')
        self.heading_tol = p('heading_tolerance')
        self.odom_timeout = p('odom_timeout')
        self.progress_period = p('progress_log_period')
        self.stall_timeout = p('stall_timeout')
        self.jump_threshold = p('odom_jump_threshold')

        # ---- State from odometry ----
        self.x = self.y = self.yaw = 0.0
        self.v_meas = self.w_meas = 0.0
        self.last_odom_time = None
        self.odom_frame = ''
        self.odom_stale = False          # for logging lost/recovered transitions once
        self.odom_lost_since = None

        # ---- Goal state ----
        self.run = None                  # current GoalRun, or None when idle
        self.last_cmd = Twist()
        self.last_progress_log = None
        gx, gy = p('goal_x'), p('goal_y')
        if not (math.isnan(gx) or math.isnan(gy)):
            self.run = GoalRun((gx, gy))

        # ---- CSV log ----
        self.csv_file = self.csv = None
        csv_path = p('csv_log_path')
        if csv_path:
            csv_path = os.path.expanduser(csv_path)
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            self.csv_file = open(csv_path, 'w', newline='', buffering=1)  # line-buffered
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow([
                't', 'goal_x', 'goal_y', 'x', 'y', 'yaw', 'dist_to_goal', 'heading_err',
                'mode', 'cmd_linear_x', 'cmd_angular_z', 'meas_linear_x', 'meas_angular_z',
                'path_length'])

        # ---- ROS interfaces ----
        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        # Sensor-data QoS (best effort) matches both reliable and best-effort publishers.
        self.create_subscription(Odometry, odom_topic, self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(Point, 'goal', self.goal_cb, 10)
        self.create_timer(1.0 / p('control_rate_hz'), self.control_loop)

        log = self.get_logger()
        log.info(f'Listening to odometry on "{odom_topic}", publishing Twist on '
                 f'"{cmd_vel_topic}" at {p("control_rate_hz"):.0f} Hz.')
        log.info(f'Gains: k_linear={self.k_lin} k_angular={self.k_ang} | '
                 f'limits: max_linear={self.max_lin} m/s max_angular={self.max_ang} rad/s | '
                 f'tolerances: goal={self.goal_tol} m heading={self.heading_tol} rad | '
                 f'odom_timeout={self.odom_timeout} s')
        log.info(f'CSV log: {csv_path or "off"} | initial goal: '
                 f'{self.fmt_xy(self.run.goal) if self.run else "none"}')

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def fmt_xy(xy):
        return f'({xy[0]:.2f}, {xy[1]:.2f})'

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ callbacks
    def odom_cb(self, msg: Odometry):
        pose = msg.pose.pose
        x, y = pose.position.x, pose.position.y

        if self.last_odom_time is None:
            self.odom_frame = msg.header.frame_id
            self.get_logger().info(
                f'First odometry received ({msg.header.frame_id} -> {msg.child_frame_id}): '
                f'x={x:.2f} y={y:.2f} yaw={yaw_from_quaternion(pose.orientation):.2f}')
            self.check_odom_frame(msg)
        else:
            step = math.hypot(x - self.x, y - self.y)
            if step > self.jump_threshold:
                # Teleport, odometry reset or estimator glitch: the controller will
                # suddenly see a very different error.
                self.get_logger().warn(
                    f'Odometry jumped {step:.2f} m in one message: '
                    f'{self.fmt_xy((self.x, self.y))} -> {self.fmt_xy((x, y))}')
            elif self.run is not None and self.run.started:
                self.run.path_length += step

        self.x, self.y = x, y
        self.yaw = yaw_from_quaternion(pose.orientation)
        # Twist in nav_msgs/Odometry is in the child (body) frame, same as cmd_vel.
        self.v_meas = msg.twist.twist.linear.x
        self.w_meas = msg.twist.twist.angular.z
        self.last_odom_time = self.get_clock().now()

    def check_odom_frame(self, msg: Odometry):
        parent = msg.header.frame_id.lstrip('/')
        if parent in self.ROBOT_FRAMES:
            self.get_logger().error(
                f'Odometry on "{self.get_parameter("odom_topic").value}" is expressed in '
                f'robot frame "{parent}" (child "{msg.child_frame_id}"). It will not track '
                f'the robot\'s position or heading, so the controller cannot converge. '
                f'Use a topic in a world-fixed frame (e.g. odom, map, world).')

    def goal_cb(self, msg: Point):
        if self.run is not None:
            self.finish_run('PREEMPTED', f'new goal {self.fmt_xy((msg.x, msg.y))} received')
        self.get_logger().info(f'New goal received: {self.fmt_xy((msg.x, msg.y))}')
        self.run = GoalRun((msg.x, msg.y))

    # ------------------------------------------------------------------ odometry health
    def odometry_ok(self):
        """Return True if odometry is fresh. Logs lost/recovered transitions once."""
        if self.last_odom_time is None:
            self.get_logger().warn('Waiting for odometry...', throttle_duration_sec=2.0)
            return False
        age = (self.get_clock().now() - self.last_odom_time).nanoseconds * 1e-9
        if age > self.odom_timeout:
            if not self.odom_stale:
                self.odom_stale = True
                self.odom_lost_since = self.now_s() - age
                self.get_logger().warn(
                    f'Odometry LOST (last message {age:.2f} s ago); sending zero velocity.')
            return False
        if self.odom_stale:
            self.odom_stale = False
            self.get_logger().info(
                f'Odometry RECOVERED after {self.now_s() - self.odom_lost_since:.2f} s.')
        return True

    # ------------------------------------------------------------------ control
    def control_loop(self):
        if self.run is None:
            return  # idle: don't spam cmd_vel

        if not self.odometry_ok():
            self.publish(Twist())
            return

        run = self.run
        now = self.now_s()
        dx = run.goal[0] - self.x
        dy = run.goal[1] - self.y
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx)
        heading_err = wrap_angle(bearing - self.yaw)

        if not run.started:
            run.started = True
            run.start_time = now
            run.start_pose = (self.x, self.y, self.yaw)
            run.best_dist, run.best_dist_time = dist, now
            self.last_progress_log = now
            self.get_logger().info(
                f'Goal STARTED: goal={self.fmt_xy(run.goal)} [{self.odom_frame}] '
                f'start={self.fmt_xy((self.x, self.y))} yaw={self.yaw:+.2f} rad | '
                f'distance={dist:.3f} m bearing={bearing:+.2f} rad '
                f'heading_err={heading_err:+.2f} rad ({math.degrees(heading_err):+.0f} deg)')

        if dist < self.goal_tol:
            self.publish(Twist())  # zero velocity
            self.finish_run('REACHED')
            return

        # Turn in place when badly misaligned, otherwise drive and steer together.
        cmd = Twist()
        mode = 'TURN' if abs(heading_err) > self.heading_tol else 'DRIVE'
        v_raw = 0.0 if mode == 'TURN' else self.k_lin * dist
        w_raw = self.k_ang * heading_err
        cmd.linear.x = clamp(v_raw, self.max_lin)
        cmd.angular.z = clamp(w_raw, self.max_ang)
        sat_v, sat_w = abs(v_raw) > self.max_lin, abs(w_raw) > self.max_ang

        if mode != run.mode:
            if run.mode is not None:
                self.get_logger().info(
                    f'Mode {run.mode} -> {mode}: heading_err={heading_err:+.2f} rad '
                    f'(threshold {self.heading_tol}), dist={dist:.3f} m')
            run.mode = mode

        self.publish(cmd)
        run.cycles += 1
        run.saturated_cycles += int(sat_v or sat_w)

        # Per-cycle detail (enable with --log-level closed_loop_controller:=debug).
        self.get_logger().debug(
            f'[{mode}] pos={self.fmt_xy((self.x, self.y))} yaw={self.yaw:+.3f} | '
            f'dist={dist:.3f} herr={heading_err:+.3f} | '
            f'cmd v={cmd.linear.x:+.3f}{"(SAT)" if sat_v else ""} '
            f'w={cmd.angular.z:+.3f}{"(SAT)" if sat_w else ""} | '
            f'meas v={self.v_meas:+.3f} w={self.w_meas:+.3f} | path={run.path_length:.3f}')

        # Periodic progress summary.
        if now - self.last_progress_log >= self.progress_period:
            self.last_progress_log = now
            self.get_logger().info(
                f'[{mode}] t={now - run.start_time:5.1f}s pos={self.fmt_xy((self.x, self.y))} '
                f'yaw={self.yaw:+.2f} | to_goal={dist:.3f} m herr={heading_err:+.2f} rad | '
                f'cmd v={cmd.linear.x:+.2f} w={cmd.angular.z:+.2f} | '
                f'meas v={self.v_meas:+.2f} w={self.w_meas:+.2f} | '
                f'travelled={run.path_length:.2f} m')

        # Stall detection: commanding motion but not getting closer.
        if dist < run.best_dist - 0.01:
            run.best_dist, run.best_dist_time = dist, now
        elif now - run.best_dist_time > self.stall_timeout:
            self.get_logger().warn(
                f'No progress for {now - run.best_dist_time:.1f} s: still {dist:.3f} m from '
                f'goal (best {run.best_dist:.3f} m) while commanding '
                f'v={cmd.linear.x:+.2f} w={cmd.angular.z:+.2f}. Check odometry topic/frame, '
                f'other publishers on cmd_vel, or a velocity deadband on the robot.',
                throttle_duration_sec=self.stall_timeout)

        self.write_csv(now, dist, heading_err, mode, cmd)

    def publish(self, cmd: Twist):
        self.cmd_pub.publish(cmd)
        self.last_cmd = cmd

    def write_csv(self, now, dist, heading_err, mode, cmd):
        if self.csv is None:
            return
        r = self.run
        self.csv.writerow([
            f'{now:.3f}', r.goal[0], r.goal[1], f'{self.x:.4f}', f'{self.y:.4f}',
            f'{self.yaw:.4f}', f'{dist:.4f}', f'{heading_err:.4f}', mode,
            f'{cmd.linear.x:.4f}', f'{cmd.angular.z:.4f}', f'{self.v_meas:.4f}',
            f'{self.w_meas:.4f}', f'{r.path_length:.4f}'])

    def finish_run(self, outcome, reason=''):
        """Log an end-of-goal summary and clear the active goal."""
        run, self.run = self.run, None
        if run is None:
            return
        log = self.get_logger().info if outcome == 'REACHED' else self.get_logger().warn
        if not run.started:
            log(f'Goal {outcome} before it started (no odometry yet): goal={self.fmt_xy(run.goal)}'
                + (f' - {reason}' if reason else ''))
            return
        elapsed = self.now_s() - run.start_time
        ex, ey = run.goal[0] - self.x, run.goal[1] - self.y
        sx, sy, syaw = run.start_pose
        displacement = math.hypot(self.x - sx, self.y - sy)
        avg_speed = run.path_length / elapsed if elapsed > 0 else 0.0
        sat_pct = 100.0 * run.saturated_cycles / run.cycles if run.cycles else 0.0
        log(f'Goal {outcome}' + (f' ({reason})' if reason else '') + ': '
            f'goal={self.fmt_xy(run.goal)} final={self.fmt_xy((self.x, self.y))} '
            f'yaw={self.yaw:+.2f} rad | error={math.hypot(ex, ey):.3f} m '
            f'(dx={ex:+.3f}, dy={ey:+.3f}) | travelled={run.path_length:.3f} m '
            f'displacement={displacement:.3f} m from start {self.fmt_xy((sx, sy))} | '
            f'heading change={wrap_angle(self.yaw - syaw):+.2f} rad | time={elapsed:.1f} s '
            f'avg_speed={avg_speed:.2f} m/s | cycles={run.cycles} saturated={sat_pct:.0f}%')

    def shutdown(self):
        """Stop the robot and close out any active goal."""
        if self.run is not None:
            self.finish_run('ABORTED', 'node shutting down')
        self.cmd_pub.publish(Twist())
        self.get_logger().info('Shutdown: zero velocity sent on cmd_vel.')
        if self.csv_file is not None:
            self.csv_file.close()


def main(args=None):
    # Handle Ctrl+C ourselves so the context is still valid when we publish the final stop.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = ClosedLoopController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()  # make sure the robot isn't left moving
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
