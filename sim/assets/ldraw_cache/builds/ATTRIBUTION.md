# Attribution — reconstructed LDraw reference models

The meshes in this directory are part-by-part reconstructions generated offline by
`tools/build_reference_models.py` from community LDraw reconstructions of the
official FIRST LEGO models. They are **model data for simulation use** inside this
simulator — they are not official LDraw files or official model data, and neither
FIRST nor LEGO endorses them.

## Sources

* **BIOGLOW mission models + Advanced Driving Base geometry dictionary** —
  community reconstructions by the FLL Sim project, repacked by
  <https://github.com/mrubens/fll-practice> @ commit
  `1bd23a5ccf3ae62c38030c755d6456e2d918bdcb` (`models/*.mpd`, `models/LDConfig.ldr`).
  Geometry © LDraw contributors, licensed
  <https://creativecommons.org/licenses/by/4.0/> and
  <https://creativecommons.org/licenses/by/2.0/> (see `models/ATTRIBUTION.md` in
  that repository for the per-part author list).
* **Robot root placement** —
  <https://github.com/martijas/fll-sim> @ commit
  `e8504e052d3757e4892622f60bdd63a3eeb6590b`
  (`apps/desktop/resources/robots/advanced-driving-base.ldr`), the original source
  of these mission model reconstructions, which adds the wheels, sensors and 28T
  gear instances missing from the MPD. `!FLLSIM PORT` comment markers and
  `fllsim-mount.dat` placeholders are non-physical and are skipped.
* **LDraw part geometry** — LDraw.org part library as bundled inside the sources
  above; license: <https://www.ldraw.org/article/218.html> (LDraw License / CCAL).

## Conversion notes / limitations

* Type-1 references are resolved recursively; BFC CERTIFY CW/CCW winding,
  INVERTNEXT flags and negative-determinant (mirrored) matrices are honoured; LDraw
  colour code 16/24 inheritance is resolved per instance. Colours and alpha come from
  `LDConfig.ldr`.
* Geometry is baked into each simulator body-local frame (metres); per-mission offsets,
  rotations and body assignments follow the poses in `missions/bioglow.py`. The hub
  (`45601c01.dat`) uses the corrected white-top placement from
  `advanced-driving-base.mpd` rather than the older `.ldr` line.
* The two 88 mm wheels share one canonical mesh recentered on its axle; the physics
  track width is unchanged.
* These are visual meshes only (massless, non-colliding). They are not official CAD
  and are not endorsed by FIRST or LEGO. Simulation contact, joints and scoring
  still run on the simulator's own approximated mission proxies and axes, and the
  distance/colour/force/gyro sensors remain the simulator's virtual sensor models —
  the meshes do not reproduce real-world contact or sensing behaviour.

## Contributing authors

Part geometry is © LDraw contributors, licensed CC BY 4.0 / CC BY 2.0. The following authors are credited via `0 Author:` lines in the DAT files actually instantiated by this build:

* [PTadmin]
* Alex Taylor [anathema]
* Andreas Weissenburg [grubaluk]
* Andy Westrate [westrate]
* Bernd Broich [bbroich]
* Chris Böhnke [KnightOfTarenta]
* Chris Dee [cwdee]
* Damien Roux [Darats]
* Donald Sutter [technog]
* Evert-Jan Boer [ejboer]
* FLL Sim
* FLL Sim (scripted from the official building instructions)
* Franklin W. Cain [fwcain]
* Gerald Lasser [GeraldLasser]
* Greg Teft [gregteft]
* Guy Vivan [guyvivan]
* Ishino Keiichiro
* J.C. Tchang [tchang]
* James Jessiman
* Jeff Boen [onyx]
* Jens Brühl [jb70]
* Joerg Sommerer [Brickaneer]
* Johann Eisner [technicbasics]
* John Riley [jriley]
* John Van Zwieten [jvan]
* Jonathan P. Brown
* Lars C. Hassing [larschassing]
* Lutz Uhlmann [El-Lutzo]
* Magnus Forsberg [MagFors]
* Marc Klein [marckl]
* Mark Kennedy [mkennedy]
* Massimo Maso [Sirio]
* Max Martin Richter [MMR1988]
* Max Murtazin [SwampKryakwa]
* Merlijn Wissink [legolijntje]
* Michael Heidemann [mikeheide]
* Mikkel Bech Jensen [gaia]
* N. W. Perry [Plastikean]
* Niels Karsdorp [nielsk]
* Nils Schmidt [BlackBrick89]
* Orion Pobursky [OrionP]
* Owen Burgoyne [C3POwen]
* Paul Easter [pneaster]
* Philippe Hurbain [Philo]
* Ralf Kochanowski [rkoch]
* Remco Braak [remco1974]
* Rene Rechthaler [Blechtaler]
* Rolf Osterthun [Rolf]
* Ross Crawford [rosco]
* Santeri Piippo [arezey]
* Steffen [Steffen]
* Steve Bliss [sbliss]
* Takeshi Takahashi [RainbowDolphin]
* Thomas Burger [grapeape]
* Tim Gould [timgould]
* Tim Lampmann [L4mpi]
* Tore Eriksson [Tore_Eriksson]
* Ulrich Röder [UR]
* Vincent Messenet [Cheenzo]
* William Howard [WilliamH]
* Willy Tschager [Holly-Wood]
