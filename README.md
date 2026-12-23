# racecar-neo-library
Library for RACECAR Neo physical and simulated autonomous racecar platforms

## rc.nav on the NeoRacer

`rc.nav` drives the car to points on the loaded map through the NeoRacer
driver's navigator (Nav2). It needs the 0.9.3 driver, Nav2 running and a map
loaded on the car; `racecar nav` and the Planner (`http://<car>:8090`) send
goals to the same navigator. On an older driver `rc.nav` reports `"off"` and
the program's hold on the car is not enforced.

## Tests

`python3 -m pytest tests` runs the tests. Tests of the real (ROS 2) modules
run where `rclpy` is installed and are skipped elsewhere. The navigator cases
in `tests/test_nav.py` also need the driver package `neoracer_ros2_driver` on
the import path and are skipped without it.
