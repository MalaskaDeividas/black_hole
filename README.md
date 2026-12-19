# Black Hole

![Demo: camera swinging around the black hole while sinking toward the disk plane](docs/demo.gif)

*Six seconds of the simulation, about one hour of simulated time:*

- *the orange disk orbits and shears (inner gas laps the outer gas);*
- *gravity bends the disk's far side over and under the shadow, and bends the curvature grid;*
- *real background stars are lensed around the photon ring.*

*Full-resolution video: [docs/demo.mp4](docs/demo.mp4).*

A real-time, physically based simulation of what a black hole and its accretion
disk look like. Every pixel's light comes from general relativity, thermodynamics,
or colour science, computed in SI units on the GPU.

The scene is Sagittarius A\* (8.54 × 10³⁶ kg, about 4.3 million solar masses). It
has:

- a flowing thin accretion disk from 2.2 to 5.2 r_s;
- two solar-mass stars orbiting at 4 × 10¹¹ m;
- your curvature grid;
- 9,096 real background stars.

## Build and run

Requires MSYS2 MinGW64 with GLEW, GLFW and GLM:

```
pacman -S mingw-w64-x86_64-glew mingw-w64-x86_64-glfw mingw-w64-x86_64-glm
g++ -O2 black_hole.cpp -o black_hole.exe -lglew32 -lglfw3 -lopengl32
./black_hole.exe
```

Run it from the project folder so it finds `data/bsc5.dat`. In VS Code,
`Ctrl+Shift+B` builds it.

## Controls

| Input                    | Action                                                                  |
| ------------------------ | ----------------------------------------------------------------------- |
| Left mouse drag / scroll | Orbit / zoom                                                            |
| `G` / hold right mouse | Toggle gravity (star motion)                                            |
| `F`                    | Toggle disk flow (turbulence carried by the orbiting gas)               |
| `D`                    | Toggle gravitational redshift and Doppler shift                         |
| `V`                    | Toggle the curvature grid                                               |
| `B`                    | Toggle background stars                                                 |
| `L`                    | Toggle the stars' own light, to see only the disk light falling on them |
| `[` / `]`            | Exposure −/+ half a stop                                               |
| `,` / `.`            | Background sky boost −/+ 1 stop                                        |
| `-` / `=`            | Slow down / speed up time (default: 10 simulated minutes per second)    |
| `P`                    | Pause time                                                              |
| `R`                    | Cycle render resolution (0.5× – 2×)                                  |
| `0`                    | Original camera: 5 r_s, in the disk plane                               |
| `1` / `2` / `3`    | Above the disk / edge-on / looking down                                 |
| `H` / `Esc`          | Help / quit                                                             |

## The physics

### 1. Light paths: Schwarzschild geodesics

Each pixel sends a photon backwards from the camera along a null geodesic of the
Schwarzschild metric (r_s = 2GM/c²). The integration uses spherical coordinates
(r, θ, φ), the affine parameter λ and the conserved energy E = (1 − r_s/r) dt/dλ:

    r''  = −(r_s / 2r²) · E²/f  +  (r_s / 2r²f) · r'²  +  r f (θ'² + sin²θ φ'²)
    θ''  = −2 r'θ'/r + sinθ cosθ φ'²
    φ''  = −2 r'φ'/r − 2 cotθ θ'φ'                       (f = 1 − r_s/r)

These are integrated with 4th-order Runge–Kutta. A ray stops when:

- it is inside the photon sphere (1.5 r_s) and falling, so it can never escape:
  this is the shadow;
- it hits the disk or a star;
- it escapes. It is then followed out to 2000 r_s to find the exact direction
  it came from in the sky.

The camera is a static observer, and pixel directions are taken in its local
orthonormal frame.

### 2. Disk: temperature, colour and flow

- **Temperature.** The Novikov–Thorne thin-disk temperature (Page & Thorne 1974):

  F(r) = Ṁ/(4πr) · (−dΩ/dr)/(E − ΩL)² · ∫ (E − ΩL) dL/dr dr,    T = (F/σ)^¼
- **Why it is orange-red.** The accretion rate is set to Sgr A\*'s measured range:
  Ṁ = 2.5 × 10⁻⁸ of Eddington ≈ 4 × 10⁻⁹ M☉/yr. At that rate the disk peaks at
  **3,450 K** at 4.8 r_s, so it glows orange-red. At high accretion rates the
  same physics gives a blue-white disk of about 150,000 K.
- **Flow.** The gas moves on circular geodesics with Ω = √(GM/r³). That means an
  orbital period of 33 min at the inner edge (3 r_s) and 74 min at the outer edge.
- **Turbulence.** Density fluctuations form at random, live about two local
  orbits, and are carried by this exact differential rotation. Inner gas
  overtakes outer gas, so each clump is sheared into a trailing spiral arc. The
  local heating scales with density, so T ∝ (1 + δ)^¼.
- **Plunging region.** No stable orbits exist inside 3 r_s. Gas between 2.2 and
  3 r_s plunges in without emitting, so it renders as transparent.

### 3. The disk as a light source

At startup the disk's light is traced along bent geodesics to 6,144 points
around the hole, in 2,048 directions each (about 0.3 s on the GPU). Each point
stores the flux vector F = ∫ L(n) n dΩ, in absolute XYZ. The disk is symmetric
about its axis, so these vectors can be rotated to any position. They light:

- **The stars:** diffuse reflection with albedo 0.5. Press `L` to switch off the
  stars' own glow and see the crescent "phases" the disk lights on them.
- **The curvature grid:** albedo 0.6.

A Sun-like star is much brighter than the disk light it receives at 31 r_s,
so with `L` on the reflected light is a ~1 % effect. That is physically correct.

### 4. Curvature grid (bent by gravity)

Your 25 × 25 grid (10¹⁰ m spacing) is shaped as Flamm's paraboloid,
y = 2√(r_s(ρ − r_s)): the embedding diagram of the equatorial plane's curved
space. It sits below the disk. It is traced inside the ray tracer, so gravity
bends it like everything else. A lensed copy of it appears between the disk's
arch and the shadow.

It is a diagram, not a physical object. It has a faint glow of its own so it
stays readable, and is otherwise lit by the disk.

### 5. Background stars

The background is the Yale Bright Star Catalog (5th ed.): 9,096 stars with
J2000 positions, V magnitudes and B−V colours.

- **Brightness:** illuminance from magnitude, m = −14.18 − 2.5 log₁₀(E/lux).
- **Colour:** temperature from B−V (Ballesteros 2012), then a blackbody colour.
- **Lensing:** the texture lookup uses each pixel's lensed footprint on the sky.
  Magnified stars brighten and demagnified ones dim, because lensing conserves
  surface brightness. Near the hole you see arcs and Einstein rings.
- **Sky boost:** real stars are about 10⁸ times fainter than the disk, so a real
  exposure would show black sky. The sky boost (`,` `.`) brightens only the
  background layer, like a long-exposure composite. Relative star brightnesses
  stay real.

### 6. Stars (your objects)

Blackbody photospheres at 5772 K (yellow) and 3500 K (red), with Eddington limb
darkening. They move on Newtonian orbits integrated with velocity Verlet: speed
0.126 c, period 18.5 h.

### 7. Frequency shifts and colour

The redshift factor g = (p·u_camera)/(p·u_emitter) is calculated exactly:

| Source | Redshift factor                                 |
| ------ | ----------------------------------------------- |
| Disk   | g = √(1 − 3GM/rc²) / (√f_cam − Ω L_z / c) |
| Star   | g = √(f_star/f_cam) / (γ (1 − β·n))        |

A blackbody at T is observed as a blackbody at g·T. The Planck spectrum is
integrated against the CIE 1931 colour matching functions to give absolute XYZ
(Y = luminance in cd/m²), which is converted to sRGB.

The only non-physical steps are the camera exposure, a hue-preserving highlight
roll-off, the sky boost, and the grid's faint self-glow.

## Verification

`black_hole.exe --selftest`:

| Check                                   | Result               | Expected                         |
| --------------------------------------- | -------------------- | -------------------------------- |
| Critical impact parameter (shadow edge) | 2.59808 r_s          | 3√3/2 r_s                       |
| Light bending at b = 100 r_s            | 0.020300 rad         | 0.020295 rad (2nd-order formula) |
| Blackbody 5772 K luminance              | 1.845 × 10⁹ cd/m² | 1.846 × 10⁹ cd/m²             |
| Blackbody 6504 K chromaticity           | (0.3134, 0.3237)     | Planckian locus                  |
| Sun's B−V → temperature               | 5778 K               | 5772 K                           |
| Disk T far out                          | within 1 %           | Newtonian limit                  |

On the GPU, the shadow radius seen from 15 r_s measures 106–107 px at 720p,
against a predicted 105.8 px.

## Changes from the original `geodesic.comp`

The original shader had three errors. Together they made the shadow 28 % too
small and the light bending only a third of the real value:

1. **The radial equation was missing a factor f:** `r(θ'² + sin²θ φ'²)` should be
   `r f (θ'² + sin²θ φ'²)` (Γ^r_θθ = −r f).
2. **The photon energy E in `initRay` was too small by √f.**
3. **`rk4Step` was a single Euler step**, not RK4.

All shaders are now embedded in `black_hole.cpp`. `geodesic.comp`, `grid.vert`
and `grid.frag` are kept for reference only.

## Limitations

- **The hole does not spin.** Real holes spin (Kerr metric), which flattens and
  shifts the shadow.
- **The disk is an idealised thin disk** (geometrically thin, optically thick,
  pure blackbody). The real Sgr A\* is fed at this low rate through a hot,
  puffy, radiatively inefficient flow, which is not a thin disk.
- **The turbulence is a statistical model.** Where clumps form is random. How
  they move is exact Keplerian flow. Full magnetohydrodynamics is far beyond
  real time.
- **Light travel time is ignored.** Each image shows every part of the disk at
  the same moment.
- **Disk lighting is based on the steady disk,** without the turbulence. Light
  reflected off the stars and grid gets no frequency shift.
- **Star motion is Newtonian** (about 1–2 % error at 31 r_s), and the stars do
  not bend light.
- **The background is Earth's night sky.** From the Galactic Centre the real sky
  would be dominated by the dense central star cluster.

## Offline rendering

```
black_hole.exe --shot out.ppm [--size 1920x1080] [--dist 15] [--incl 10] [--az 0]
               [--ev 0] [--skyboost 27] [--simtime 3000] [--noshifts] [--noflow]
               [--nogrid] [--nosky] [--nostaremit] [--nodisk]
```

| Option        | Meaning                                       |
| ------------- | --------------------------------------------- |
| `--dist`    | Camera distance in r_s                        |
| `--incl`    | Degrees above the disk                        |
| `--simtime` | Simulated seconds to advance before rendering |

### Recording a demo

`--record` renders a camera fly-around as numbered frames. The camera swings 90°
around the hole while sinking from 12° above the disk to 3°, and the disk flow
and star orbits run at the normal time scale. The demo above was made with:

```
mkdir frames
black_hole.exe --record frames --frames 120 --fps 20 --simtime 3000 --size 1280x720 --scale 1.5
ffmpeg -framerate 20 -i frames/frame_%04d.ppm -c:v libx264 -pix_fmt yuv420p -crf 18 docs/demo.mp4
ffmpeg -framerate 20 -i frames/frame_%04d.ppm -vf "scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3" -loop 0 docs/demo.gif
```

## Data

`data/bsc5.dat`: Yale Bright Star Catalogue, 5th Revised Ed. (Hoffleit & Warren
1991), from the Harvard–Smithsonian CfA catalog server.

Original Inspiration and source code: [github.com/kavan010/black_hole](https://github.com/kavan010/black_hole)
