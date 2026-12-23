"""LidarReal: sample j looks j * 360 / n degrees clockwise from the nose, given the forward LakiBeam's mount."""

import math

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

# The NeoRacer's /scan: 1440 rays from -180 degrees, 0.25 degrees apart, from a
# LakiBeam that faces forward. Angles grow counterclockwise, so the car's right
# is raw -90.
N = 1440
ANGLE_MIN = -math.pi
INC = 2 * math.pi / N


@pytest.fixture
def lidar(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "94")  # away from a running car
    rclpy.init()
    import lidar_real

    yield lidar_real.LidarReal()
    rclpy.try_shutdown()


def scan(ranges):
    from sensor_msgs.msg import LaserScan

    msg = LaserScan(angle_min=ANGLE_MIN, angle_increment=INC, range_min=0.05, range_max=100.0)
    msg.ranges = [float(r) for r in ranges]
    return msg


def raw_index(raw_deg):
    """The ray at raw angle `raw_deg`, read in (-180, 180] like LidarReal."""
    raw = math.radians(180.0 - (180.0 - raw_deg) % 360.0)
    return round((raw - ANGLE_MIN) / INC) % N


def feed(lidar, ranges):
    lidar._LidarReal__scan_callback(scan(ranges))
    return lidar.get_samples_async()


def mount(lidar, yaw_deg, parent="base_link", child="laser"):
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.rotation.z = math.sin(math.radians(yaw_deg) / 2)
    t.transform.rotation.w = math.cos(math.radians(yaw_deg) / 2)
    lidar._LidarReal__tf_callback(TFMessage(transforms=[t]))


def test_keeps_the_old_order_to_one_bin_on_a_forward_mount(lidar):
    # The library used to reverse the scan and roll it a half turn, which put
    # sample j on ray 719 - j. With the LakiBeam facing forward and the shipped
    # yaw of 0, sample 0 takes the ray at raw 0, ray 720, and sample j takes
    # ray 720 - j: the old order, one bin on.
    ranges = np.arange(N) / 100.0  # ray i reads i cm
    samples = feed(lidar, ranges)
    assert len(samples) == N
    assert np.allclose(samples, [(720 - j) % N for j in range(N)])


def test_the_car_s_right_is_a_quarter_turn_in(lidar):
    # Angles grow counterclockwise: an object off the car's right sits at raw -90.
    ranges = np.full(N, 5.0)
    ranges[raw_index(-90.0)] = 1.0
    samples = feed(lidar, ranges)
    assert samples[N // 4] == pytest.approx(100.0)
    assert samples[3 * N // 4] == pytest.approx(500.0)


def test_a_calibrated_yaw_turns_the_samples(lidar):
    # Turned 3.6 degrees to the right of forward, the lidar sees the nose at raw +3.6.
    mount(lidar, -3.6)
    ranges = np.full(N, 5.0)
    ranges[raw_index(3.6)] = 1.0
    assert feed(lidar, ranges)[0] == pytest.approx(100.0)


def test_other_transforms_are_ignored(lidar):
    # A half-turn transform between other frames leaves the forward default.
    mount(lidar, 180.0, parent="odom", child="base_link")
    ranges = np.full(N, 5.0)
    ranges[raw_index(0.0)] = 1.0
    assert feed(lidar, ranges)[0] == pytest.approx(100.0)


def test_no_return_reads_zero(lidar):
    ranges = np.full(N, 2.0)
    ranges[raw_index(0.0)] = float("inf")
    ranges[raw_index(-90.0)] = float("nan")
    samples = feed(lidar, ranges)
    assert samples[0] == 0 and samples[N // 4] == 0
    assert np.isfinite(samples).all()


def test_an_empty_scan_keeps_the_last_samples(lidar):
    # The LakiBeam sends 1440 ranges every frame, so an empty scan is a fault:
    # the reader keeps the last scan instead of dividing by zero.
    feed(lidar, np.full(N, 2.0))
    samples = feed(lidar, [])
    assert len(samples) == N
    assert samples == pytest.approx(np.full(N, 200.0))


def test_an_empty_first_scan_gives_no_samples(lidar):
    # With no scan yet, an empty frame leaves the reader empty, so go() keeps
    # waiting for the first scan.
    assert len(feed(lidar, [])) == 0
