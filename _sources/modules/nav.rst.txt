Nav
===============================================

.. code-block:: python

   rc.nav

``rc.nav`` sends the car to points on the loaded map with the car's
navigator, as ``racecar nav`` and the Planner (``http://<car>:8090``) do. A
goal holds the driving, not the program: ``update()`` keeps running, and
``rc.drive`` calls are ignored until the goal ends. A second goal while one
runs is refused. In RacecarSim the status is always ``"off"``.

Each call stands on parts you built earlier in the course:

- the pose on the map: ``rc.slam.get_pose()`` and your localization.
- path planning: compare ``get_path()`` with the path your planner finds.
- path following: what your controller did with ``rc.drive``.
- obstacles: what your lidar code saw before the planner did.

.. code-block:: python

   def update():
       if rc.controller.was_pressed(rc.controller.Button.A):
           rc.nav.go_to(2.0, 1.0)          # map meters, any heading
       if rc.controller.was_pressed(rc.controller.Button.B):
           rc.nav.cancel()
       if rc.nav.get_status() == rc.nav.ARRIVED:
           print("Made it")

The NeoRacer's FlySky handset has no A or B button, so on the NeoRacer the
example above never sends a goal. The handset's mode switch reads as RB while
it is down and as LB while it is up. This program sends the goal when the
switch goes down and cancels it when the switch goes up. Ctrl-C ends the
program and cancels its goal too.

.. code-block:: python

   def update():
       if rc.controller.was_pressed(rc.controller.Button.RB):
           rc.nav.go_to(2.0, 1.0)          # map meters, any heading
       if rc.controller.was_pressed(rc.controller.Button.LB):
           rc.nav.cancel()
       if rc.nav.get_status() == rc.nav.ARRIVED:
           print("Made it")

Send goals from ``update()``, not from ``start()``. The library reads the
navigator's state only after ``start()`` returns, so a goal sent from
``start()`` prints "Load a map first." and does not start.

The program holds the car from ``create_racecar()`` until it exits, and a
notebook until its kernel is shut down. While something else drives (an app,
a Planner mission), ``rc.drive`` and ``rc.nav`` do nothing and the terminal
says who drives, once.

On the NeoRacer, ``rc.nav`` needs the 0.9.3 driver, Nav2 running and a map
loaded on the car. ``racecar map load NAME`` starts localization on a saved
map, and Nav2 with it; the map viewer at ``http://<car>:8088`` loads a map
too. ``racecar nav status`` says whether Nav2 runs. ``racecar nav`` and the
Planner (``http://<car>:8090``) send goals to the same navigator, one source
at a time. Without a map every call reports ``"off"`` or prints "Load a map
first." once. On an older driver ``rc.nav`` reports ``"off"`` and the
program's hold on the car is not enforced.

On the NeoRacer the library refreshes the hold once per frame, after
``update()``. An ``update()`` that takes over one second ends a running goal,
and another source may take the car meanwhile.

.. automodule:: nav
   :members:
