// ============================================================================
//  Black hole – physically based light simulation
//
//  Every pixel's light is computed from physics, in SI units:
//
//    * Light paths: null geodesics of the Schwarzschild metric, integrated
//      with RK4 in spherical coordinates (r, θ, φ) using the conserved photon
//      energy E and the metric's Christoffel symbols (geodesic.comp's
//      approach, with its errors corrected – see README.md).
//    * Disk: Novikov–Thorne / Page–Thorne thin-disk temperature T(r) for the
//      chosen accretion rate. The gas flows on circular Keplerian geodesics;
//      turbulent density fluctuations are advected and sheared by that exact
//      differential rotation.
//    * Disk light as a light source: its light is traced along bent geodesics
//      to every point around the hole (pre-computed on the GPU) and lights the
//      stars and the curvature grid.
//    * Stars: blackbody photospheres with Eddington limb darkening, moving
//      under Newtonian gravity.
//    * Background: the Yale Bright Star Catalog (9,110 real stars: positions,
//      magnitudes and colours), lensed by the hole.
//    * Frequency shifts: exact redshift factor g = (p·u_obs)/(p·u_emitter)
//      (gravitational redshift + relativistic Doppler). A blackbody at T is
//      observed as a blackbody at g·T.
//    * Colour: Planck spectrum × CIE 1931 colour matching functions ->
//      absolute XYZ (Y = luminance, cd/m²) -> sRGB.
//
//  Build (MSYS2 MinGW64):
//    g++ -O2 black_hole.cpp -o black_hole.exe -lglew32 -lglfw3 -lopengl32
// ============================================================================

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <vector>
#include <iostream>
#define _USE_MATH_DEFINES
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <string>
#include <algorithm>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using glm::vec2;
using glm::vec3;
using glm::vec4;
using glm::dvec3;
using glm::mat3;

// ============================================================================
//  Physical constants (SI, CODATA 2018)
// ============================================================================
const double c          = 299792458.0;        // speed of light, m/s
const double G          = 6.67430e-11;        // gravitational constant
const double H_PLANCK   = 6.62607015e-34;     // Planck constant, J s
const double K_BOLTZ    = 1.380649e-23;       // Boltzmann constant, J/K
const double SIGMA_SB   = 5.670374419e-8;     // Stefan–Boltzmann, W m^-2 K^-4
const double M_PROTON   = 1.67262192369e-27;  // kg
const double SIGMA_T    = 6.6524587321e-29;   // Thomson cross-section, m^2
const double M_SUN      = 1.98892e30;         // kg
const double LM_PER_W   = 683.0;              // luminous efficacy at 555 nm

// ============================================================================
//  Physics (CPU side)
// ============================================================================
namespace physics {

// CIE 1931 2° colour matching functions – analytic multi-lobe fit from
// Wyman, Sloan & Shirley, "Simple Analytic Approximations to the CIE XYZ
// Color Matching Functions", JCGT 2013.
static double lobe(double x, double mu, double s1, double s2) {
    double t = (x - mu) / (x < mu ? s1 : s2);
    return std::exp(-0.5 * t * t);
}
static dvec3 cieCMF(double nm) {
    double X = 1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7)
             - 0.065 * lobe(nm, 501.1, 20.4, 26.2);
    double Y = 0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1);
    double Z = 1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8);
    return dvec3(X, Y, Z);
}

// Planck spectral radiance B_λ(T) in W m^-2 sr^-1 m^-1.
static double planck(double lambda, double T) {
    double x = H_PLANCK * c / (lambda * K_BOLTZ * T);
    if (x > 700.0) return 0.0;
    return 2.0 * H_PLANCK * c * c / std::pow(lambda, 5) / std::expm1(x);
}

// Absolute tristimulus values of a blackbody; Y is luminance in cd/m².
static dvec3 blackbodyXYZ(double T) {
    dvec3 s(0.0);
    for (int nm = 360; nm <= 830; nm++)
        s += cieCMF(nm) * planck(nm * 1e-9, T);
    return s * 1e-9 * LM_PER_W;   // dλ = 1 nm
}

// Stellar effective temperature from the B-V colour index (Ballesteros 2012).
static double temperatureFromBV(double bv) {
    return 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62));
}

// Schwarzschild geodesic right-hand side, identical to the GPU version.
// q = (r, θ, φ), dq = d/dλ of q, E = f dt/dλ (conserved), rs in metres.
static void geodesicRHS(double rs, const double q[3], const double dq[3], double E, double out[3]) {
    double r = q[0], th = q[1];
    double f = 1.0 - rs / r;
    double dtdl = E / f;
    double s = std::sin(th), ct = std::cos(th);
    out[0] = -(rs / (2.0 * r * r)) * f * dtdl * dtdl
             + (rs / (2.0 * r * r * f)) * dq[0] * dq[0]
             + r * f * (dq[1] * dq[1] + s * s * dq[2] * dq[2]);
    out[1] = -2.0 * dq[0] * dq[1] / r + s * ct * dq[2] * dq[2];
    out[2] = -2.0 * dq[0] * dq[2] / r - 2.0 * ct / s * dq[1] * dq[2];
}

static void rk4(double rs, double q[3], double dq[3], double E, double h) {
    double a1[3], a2[3], a3[3], a4[3], q2[3], d2[3], q3[3], d3[3], q4[3], d4[3];
    geodesicRHS(rs, q, dq, E, a1);
    for (int i = 0; i < 3; i++) { q2[i] = q[i] + 0.5 * h * dq[i]; d2[i] = dq[i] + 0.5 * h * a1[i]; }
    geodesicRHS(rs, q2, d2, E, a2);
    for (int i = 0; i < 3; i++) { q3[i] = q[i] + 0.5 * h * d2[i]; d3[i] = dq[i] + 0.5 * h * a2[i]; }
    geodesicRHS(rs, q3, d3, E, a3);
    for (int i = 0; i < 3; i++) { q4[i] = q[i] + h * d3[i]; d4[i] = dq[i] + h * a3[i]; }
    geodesicRHS(rs, q4, d4, E, a4);
    for (int i = 0; i < 3; i++) {
        q[i]  += h / 6.0 * (dq[i] + 2.0 * d2[i] + 2.0 * d3[i] + d4[i]);
        dq[i] += h / 6.0 * (a1[i] + 2.0 * a2[i] + 2.0 * a3[i] + a4[i]);
    }
}

// Photon fired inward by a static observer at r0 with impact parameter b.
// Returns true if captured; otherwise deflection = bending angle (radians).
static bool tracePhoton(double rs, double r0, double b, double& deflection) {
    double f0 = 1.0 - rs / r0;
    double sinA = b * std::sqrt(f0) / r0;             // local launch angle
    double q[3]  = { r0, M_PI / 2.0, 0.0 };
    double dq[3] = { -std::sqrt(f0) * std::sqrt(1.0 - sinA * sinA), 0.0, sinA / r0 };
    double E = std::sqrt(f0);
    for (int i = 0; i < 1000000; i++) {
        if (q[0] < 1.5 * rs && dq[0] < 0.0) return true;
        if (q[0] > r0 && dq[0] > 0.0) {
            deflection = q[2] - (M_PI - 2.0 * std::asin(b / r0));
            return false;
        }
        rk4(rs, q, dq, E, 0.005 * q[0]);
    }
    return true;
}

} // namespace physics

// ============================================================================
//  Black hole + accretion disk
// ============================================================================
struct BlackHole {
    double massKg = 8.54e36;        // Sagittarius A* (your value, ~4.3 million M_sun)
    double diskR1 = 2.2;            // disk inner radius in rs (your value)
    double diskR2 = 5.2;            // disk outer radius in rs (your value)
    // Accretion rate as a fraction of Eddington. 2.5e-8 Eddington ≈ 4e-9 M_sun/yr,
    // inside the range measured for Sgr A* (~1e-9 – 1e-7 M_sun/yr). At this
    // rate the thin disk peaks at ~3,500 K, which is why it glows orange-red.
    double eddingtonRatio = 2.5e-8;

    double GM() const { return G * massKg; }
    double rs() const { return 2.0 * G * massKg / (c * c); }
    double rIsco() const { return 3.0 * rs(); }                       // innermost stable orbit
    double efficiency() const { return 1.0 - std::sqrt(8.0 / 9.0); }  // 1 - E_isco = 5.72 %
    double eddingtonLuminosity() const { return 4.0 * M_PI * G * massKg * M_PROTON * c / SIGMA_T; }
    double mdot() const { return eddingtonRatio * eddingtonLuminosity() / (efficiency() * c * c); }
    double orbitalPeriod(double r) const { return 2.0 * M_PI * std::sqrt(r * r * r / GM()); }
};

// Novikov–Thorne thin-disk temperature, using the Page & Thorne (1974) flux
//   F(r) = Mdot/(4π r) · (-dΩ/dr) / (E - ΩL)² · ∫_{r_in}^{r} (E - ΩL) dL/dr dr
// with the Schwarzschild circular-orbit E(r), L(r), Ω(r). Zero torque at r_in.
struct DiskProfile {
    bool valid = false;
    double rIn = 0.0, rOut = 0.0;     // emitting region (m)
    double Tpeak = 0.0, rPeak = 0.0;
    std::vector<float> T;             // samples uniform in r from rIn to rOut

    void build(const BlackHole& bh, int samples) {
        double rs = bh.rs(), GM = bh.GM(), mdot = bh.mdot();
        rIn  = std::max(bh.rIsco(), bh.diskR1 * rs);   // no stable orbits inside r_isco
        rOut = bh.diskR2 * rs;
        T.assign(samples, 0.0f);
        Tpeak = rPeak = 0.0;
        valid = rOut > rIn;
        if (!valid) return;

        auto E    = [&](double r) { return (1.0 - rs / r) / std::sqrt(1.0 - 1.5 * rs / r); };
        auto Om   = [&](double r) { return std::sqrt(GM / (r * r * r)); };
        auto L    = [&](double r) { return std::sqrt(GM * r) / std::sqrt(1.0 - 1.5 * rs / r); };
        auto dLdr = [&](double r) {
            return std::sqrt(GM) / (2.0 * std::sqrt(r)) * (1.0 - 3.0 * rs / r) / std::pow(1.0 - 1.5 * rs / r, 1.5);
        };
        auto EmOL = [&](double r) { return E(r) - Om(r) * L(r) / (c * c); };

        const int sub = 64;
        int n = (samples - 1) * sub + 1;
        double dr = (rOut - rIn) / (n - 1);
        double cum = 0.0, prev = EmOL(rIn) * dLdr(rIn);
        for (int i = 0; i < n; i++) {
            double r = rIn + i * dr;
            if (i > 0) {
                double cur = EmOL(r) * dLdr(r);
                cum += 0.5 * (prev + cur) * dr;
                prev = cur;
            }
            double e = EmOL(r);
            double F = mdot / (4.0 * M_PI * r) * (1.5 * Om(r) / r) / (e * e) * cum;   // -dΩ/dr = 1.5 Ω/r
            double temp = std::pow(std::max(F, 0.0) / SIGMA_SB, 0.25);
            if (temp > Tpeak) { Tpeak = temp; rPeak = r; }
            if (i % sub == 0) T[i / sub] = float(temp);
        }
    }
};

// ln(X, Y, Z) of a blackbody versus ln(T), for interpolation on the GPU.
struct PlanckTable {
    double lnTmin = std::log(300.0), lnTmax = std::log(3.0e6);
    int n = 1024;
    std::vector<float> lnXYZ;
    void build() {
        lnXYZ.clear();
        for (int i = 0; i < n; i++) {
            double T = std::exp(lnTmin + (lnTmax - lnTmin) * i / (n - 1));
            dvec3 v = physics::blackbodyXYZ(T);
            for (int k = 0; k < 3; k++) lnXYZ.push_back(float(std::log(std::max(v[k], 1e-300))));
        }
    }
};

// ============================================================================
//  Background sky: Yale Bright Star Catalog (5th ed.) -> equirectangular map
//  of absolute radiance (XYZ, Y in cd/m²) in equatorial J2000 coordinates.
// ============================================================================
struct SkyMap {
    int W = 4096, H = 2048;
    std::vector<float> xyz;      // W*H*3
    int stars = 0;

    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        xyz.assign(size_t(W) * H * 3, 0.0f);
        stars = 0;
        auto blank = [](const std::string& s) { return s.find_first_not_of(' ') == std::string::npos; };
        std::string line;
        std::vector<dvec3> chromaCache(200, dvec3(-1.0));   // by temperature bucket
        while (std::getline(f, line)) {
            if (line.size() < 114) continue;
            std::string ra = line.substr(75, 8), de = line.substr(83, 7);
            std::string vmag = line.substr(102, 5), bvs = line.substr(109, 5);
            if (blank(ra) || blank(de) || blank(vmag)) continue;
            double raH = std::atof(ra.substr(0, 2).c_str()) + std::atof(ra.substr(2, 2).c_str()) / 60.0
                       + std::atof(ra.substr(4, 4).c_str()) / 3600.0;
            double deD = std::atof(de.substr(1, 2).c_str()) + std::atof(de.substr(3, 2).c_str()) / 60.0
                       + std::atof(de.substr(5, 2).c_str()) / 3600.0;
            if (de[0] == '-') deD = -deD;
            double V  = std::atof(vmag.c_str());
            double BV = blank(bvs) ? 0.6 : std::atof(bvs.c_str());

            // Colour: blackbody chromaticity at the star's effective temperature.
            double T = glm::clamp(physics::temperatureFromBV(BV), 1500.0, 40000.0);
            int bucket = int(glm::clamp((std::log(T) - std::log(1500.0)) / (std::log(40000.0) - std::log(1500.0)) * 199.0, 0.0, 199.0));
            if (chromaCache[bucket].x < 0.0) {
                dvec3 v = physics::blackbodyXYZ(T);
                chromaCache[bucket] = v / v.y;
            }
            // Illuminance at Earth: m = -14.18 - 2.5 log10(E / lux).
            double Ev = std::pow(10.0, -0.4 * (V + 14.18));
            dvec3 XYZ = chromaCache[bucket] * Ev;

            // Splat into the map (bilinear), dividing by texel solid angle -> radiance.
            double u = raH / 24.0;
            double v = (deD + 90.0) / 180.0;
            double fx = u * W - 0.5, fy = v * H - 0.5;
            int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
            double tx = fx - x0, ty = fy - y0;
            for (int j = 0; j < 2; j++) {
                int y = glm::clamp(y0 + j, 0, H - 1);
                double lat = ((y + 0.5) / H - 0.5) * M_PI;
                double texelOmega = (2.0 * M_PI / W) * (M_PI / H) * std::max(std::cos(lat), 1e-4);
                for (int i = 0; i < 2; i++) {
                    int x = ((x0 + i) % W + W) % W;
                    double w = (i ? tx : 1.0 - tx) * (j ? ty : 1.0 - ty);
                    float* p = &xyz[(size_t(y) * W + x) * 3];
                    for (int k = 0; k < 3; k++) p[k] += float(w * XYZ[k] / texelOmega);
                }
            }
            stars++;
        }
        return stars > 0;
    }
};

// ============================================================================
//  Stars (your two objects) with Newtonian gravity
// ============================================================================
struct Body {
    std::string name;
    dvec3 pos, vel;        // m, m/s
    double mass;           // kg
    double radius;         // m
    double temperature;    // photosphere, K
    bool alive = true;
};

static std::vector<Body> makeBodies(const BlackHole& bh) {
    // Your objects: two solar-mass stars at 4e11 m with radius 4e10 m.
    std::vector<Body> b = {
        { "yellow star", dvec3(4e11, 0.0, 0.0), dvec3(0.0), M_SUN, 4e10, 5772.0 },
        { "red star",    dvec3(0.0, 0.0, 4e11), dvec3(0.0), M_SUN, 4e10, 3500.0 },
    };
    // Start on circular orbits, co-rotating with the disk (angular momentum +y).
    for (auto& s : b) {
        double r = glm::length(s.pos);
        s.vel = std::sqrt(bh.GM() / r) * glm::normalize(glm::cross(dvec3(0, 1, 0), s.pos));
    }
    return b;
}

static void computeAccelerations(const std::vector<Body>& b, const BlackHole& bh, std::vector<dvec3>& acc) {
    for (size_t i = 0; i < b.size(); i++) {
        acc[i] = dvec3(0.0);
        if (!b[i].alive) continue;
        double r = glm::length(b[i].pos);
        acc[i] = -bh.GM() * b[i].pos / (r * r * r);
        for (size_t j = 0; j < b.size(); j++) {
            if (i == j || !b[j].alive) continue;
            dvec3 d = b[j].pos - b[i].pos;
            double dist = glm::length(d);
            if (dist > 0.0) acc[i] += G * b[j].mass * d / (dist * dist * dist);
        }
    }
}

// Velocity Verlet, sub-stepped to at most 30 s of simulated time per step.
static void stepBodies(std::vector<Body>& b, const BlackHole& bh, double dt) {
    if (dt <= 0.0) return;
    int n = std::min(20000, std::max(1, int(std::ceil(dt / 30.0))));
    double h = dt / n;
    std::vector<dvec3> acc(b.size());
    computeAccelerations(b, bh, acc);
    for (int s = 0; s < n; s++) {
        for (size_t i = 0; i < b.size(); i++) {
            if (!b[i].alive) continue;
            b[i].vel += 0.5 * h * acc[i];
            b[i].pos += h * b[i].vel;
        }
        computeAccelerations(b, bh, acc);
        for (size_t i = 0; i < b.size(); i++) {
            if (!b[i].alive) continue;
            b[i].vel += 0.5 * h * acc[i];
            if (glm::length(b[i].pos) < bh.rs()) {
                b[i].alive = false;
                std::cout << "[INFO] " << b[i].name << " crossed the event horizon\n";
            }
        }
    }
}

// ============================================================================
//  Shaders
// ============================================================================

static const char* kFullscreenVS = R"GLSL(
#version 330 core
out vec2 vUV;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// ---------------------------------------------------------------------------
//  Shared GLSL: geodesics, blackbody radiometry, disk model (all metres, SI).
//
//  Each ray uses its own spherical coordinate frame whose equator contains
//  the ray (Schwarzschild geodesics are planar). The full (r, θ, φ) geodesic
//  equations are integrated; in this frame θ stays at π/2, which avoids the
//  coordinate singularity at the poles.
// ---------------------------------------------------------------------------
static const char* kCommonGLSL = R"GLSL(
const float PI = 3.14159265358979;
const float C_LIGHT = 299792458.0;

uniform float uRs;          // Schwarzschild radius, m
uniform float uGM;          // G M, m^3 s^-2
uniform float uStepScale;   // affine step = uStepScale * r
uniform int   uMaxSteps;

uniform int   uHasDisk;
uniform float uDiskIn;      // inner edge of the emitting disk (max(r1, r_isco)), m
uniform float uDiskOut;     // outer edge, m
uniform sampler1D uDiskTemp;
uniform float uDiskTempN;

uniform sampler1D uPlanck;  // ln(X,Y,Z) of a blackbody vs ln(T)
uniform float uPlanckN;
uniform float uLnTmin;
uniform float uLnTmax;

// Absolute XYZ radiance of a blackbody (Y in cd/m²).
vec3 planckXYZ(float T) {
    if (T <= 0.0) return vec3(0.0);
    float x = (log(T) - uLnTmin) / (uLnTmax - uLnTmin);
    if (x < 0.0) return vec3(0.0);
    x = min(x, 1.0);
    return exp(texture(uPlanck, (x * (uPlanckN - 1.0) + 0.5) / uPlanckN).rgb);
}

// Schwarzschild geodesic equations. q = (r, θ, φ); dq = dq/dλ;
// E = (1 - rs/r) dt/dλ is conserved.
void geodesicRHS(vec3 q, vec3 dq, float E, out vec3 d2q) {
    float r = q.x;
    float f = 1.0 - uRs / r;
    float dtdl = E / f;
    float s = sin(q.y), ct = cos(q.y);
    d2q.x = -(uRs / (2.0 * r * r)) * f * dtdl * dtdl
            + (uRs / (2.0 * r * r * f)) * dq.x * dq.x
            + r * f * (dq.y * dq.y + s * s * dq.z * dq.z);
    d2q.y = -2.0 * dq.x * dq.y / r + s * ct * dq.z * dq.z;
    d2q.z = -2.0 * dq.x * dq.z / r - 2.0 * ct / s * dq.y * dq.z;
}

void rk4Step(inout vec3 q, inout vec3 dq, float E, float h) {
    vec3 a1, a2, a3, a4;
    geodesicRHS(q, dq, E, a1);
    vec3 q2 = q + 0.5 * h * dq,  d2 = dq + 0.5 * h * a1;  geodesicRHS(q2, d2, E, a2);
    vec3 q3 = q + 0.5 * h * d2,  d3 = dq + 0.5 * h * a2;  geodesicRHS(q3, d3, E, a3);
    vec3 q4 = q + h * d3,        d4 = dq + h * a3;        geodesicRHS(q4, d4, E, a4);
    q  += h / 6.0 * (dq + 2.0 * d2 + 2.0 * d3 + d4);
    dq += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
}

// Start a photon at P0 (static observer) in local direction n, photon energy 1
// in the observer frame: dr/dλ = sqrt(f) n_r, dφ/dλ = n_φ / r, E = sqrt(f).
// Lz = photon angular momentum about the disk axis (y) for the physical,
// time-forward photon (opposite to the traced direction).
void initRay(vec3 P0, vec3 n, out vec3 e1, out vec3 e2, out vec3 e3,
             out vec3 q, out vec3 dq, out float E, out float fObs, out float Lz) {
    float r0 = length(P0);
    e1 = P0 / r0;
    vec3 tang = n - dot(n, e1) * e1;
    e3 = dot(tang, tang) < 1e-12
       ? normalize(cross(e1, abs(e1.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)))
       : normalize(cross(e1, tang));
    e2 = cross(e3, e1);
    fObs = 1.0 - uRs / r0;
    E = sqrt(fObs);
    q  = vec3(r0, 0.5 * PI, 0.0);
    dq = vec3(sqrt(fObs) * dot(n, e1), 0.0, dot(n, e2) / r0);
    Lz = -dot(cross(P0, n), vec3(0.0, 1.0, 0.0));
}

vec3 rayPosition(vec3 q, vec3 e1, vec3 e2, vec3 e3) {
    float st = sin(q.y);
    return q.x * (st * cos(q.z) * e1 + st * sin(q.z) * e2 + cos(q.y) * e3);
}

// World-space direction of travel (coordinate velocity) of the traced ray.
vec3 rayDirection(vec3 q, vec3 dq, vec3 e1, vec3 e2, vec3 e3) {
    float st = sin(q.y), ct = cos(q.y), cp = cos(q.z), sp = sin(q.z);
    vec3 rhat  = st * cp * e1 + st * sp * e2 + ct * e3;
    vec3 thhat = ct * cp * e1 + ct * sp * e2 - st * e3;
    vec3 phhat = -sp * e1 + cp * e2;
    return normalize(dq.x * rhat + q.x * dq.y * thhat + q.x * st * dq.z * phhat);
}

// Steady Novikov–Thorne temperature at radius r.
float diskTempNT(float r) {
    float x = clamp((r - uDiskIn) / (uDiskOut - uDiskIn), 0.0, 1.0);
    return texture(uDiskTemp, (x * (uDiskTempN - 1.0) + 0.5) / uDiskTempN).r;
}

// Exact redshift from gas on a circular geodesic at r to a static observer
// with f = fObs, for a photon with angular momentum Lz (photon energy 1 at
// the observer): g = 1 / (u^t (E - Ω Lz)), u^t = 1/sqrt(1 - 3M/r), E = sqrt(fObs).
float diskRedshift(float r, float fObs, float Lz) {
    float omega = sqrt(uGM / r) / r;                    // Ω = sqrt(GM/r³)
    return sqrt(1.0 - 1.5 * uRs / r) / (sqrt(fObs) - omega * Lz / C_LIGHT);
}

// Did the segment A->B cross the emitting part of the disk plane (y = 0)?
bool diskCrossing(vec3 A, vec3 B, out float t, out vec3 H) {
    t = 2.0;
    H = vec3(0.0);
    if (uHasDisk == 0 || A.y * B.y >= 0.0) return false;
    t = A.y / (A.y - B.y);
    H = mix(A, B, t);
    float rh = length(H);
    return rh >= uDiskIn && rh <= uDiskOut;
}
)GLSL";

// ---------------------------------------------------------------------------
//  Disk illumination pre-computation. For a grid of points (ρ, y) on one
//  meridian, trace geodesics in many directions and integrate the disk's
//  radiance into the flux vector  F = ∫ L(n) n dΩ  (one vector per X, Y, Z).
//  Axisymmetry lets us rotate it to any azimuth later.
// ---------------------------------------------------------------------------
static const char* kIrradianceFS = R"GLSL(
layout(location = 0) out vec4 outX;
layout(location = 1) out vec4 outY;
layout(location = 2) out vec4 outZ;

uniform vec2  uIrrSize;
uniform float uIrrRhoMax;
uniform float uIrrYMin;
uniform float uIrrYMax;
uniform int   uDirOffset;
uniform int   uDirCount;
uniform int   uDirTotal;

vec3 traceDiskOnly(vec3 Q, vec3 n) {
    vec3 e1, e2, e3, q, dq;
    float E, fObs, Lz;
    initRay(Q, n, e1, e2, e3, q, dq, E, fObs, Lz);
    float escR = max(length(Q), uDiskOut) * 1.05 + uRs;
    vec3 prevP = Q;
    for (int i = 0; i < uMaxSteps; i++) {
        if (q.x < 1.5 * uRs && dq.x < 0.0) return vec3(0.0);
        if (q.x > escR && dq.x > 0.0) return vec3(0.0);
        rk4Step(q, dq, E, uStepScale * q.x);
        vec3 P = rayPosition(q, e1, e2, e3);
        float t;
        vec3 H;
        if (diskCrossing(prevP, P, t, H)) {
            float r = length(H);
            return planckXYZ(diskRedshift(r, fObs, Lz) * diskTempNT(r));
        }
        prevP = P;
    }
    return vec3(0.0);
}

void main() {
    float rho = gl_FragCoord.x / uIrrSize.x * uIrrRhoMax;
    float y = uIrrYMin + gl_FragCoord.y / uIrrSize.y * (uIrrYMax - uIrrYMin);
    vec3 Q = vec3(rho, y, 0.0);
    outX = vec4(0.0);
    outY = vec4(0.0);
    outZ = vec4(0.0);
    float d = length(Q);
    if (d < 1.6 * uRs) return;

    // Far from the hole all disk light (and its lensed images) arrives from
    // within a cone around the hole: sample that cone; near it, the full sphere.
    vec3 axis = -Q / d;
    float cosMax = d > 8.0 * uRs ? sqrt(1.0 - (7.0 * uRs / d) * (7.0 * uRs / d)) : -1.0;
    float capOmega = 2.0 * PI * (1.0 - cosMax);
    vec3 t1 = normalize(cross(axis, abs(axis.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    vec3 t2 = cross(axis, t1);

    vec3 FX = vec3(0.0), FY = vec3(0.0), FZ = vec3(0.0);
    for (int k = 0; k < uDirCount; k++) {
        float idx = float(uDirOffset + k) + 0.5;
        float cz = 1.0 - (1.0 - cosMax) * idx / float(uDirTotal);
        float sz = sqrt(max(0.0, 1.0 - cz * cz));
        float ang = idx * 2.39996323;                    // golden-angle spiral
        vec3 n = cz * axis + sz * (cos(ang) * t1 + sin(ang) * t2);
        vec3 L = traceDiskOnly(Q, n);
        FX += L.x * n;
        FY += L.y * n;
        FZ += L.z * n;
    }
    float dOmega = capOmega / float(uDirTotal);
    outX = vec4(FX * dOmega, 0.0);
    outY = vec4(FY * dOmega, 0.0);
    outZ = vec4(FZ * dOmega, 0.0);
}
)GLSL";

// ---------------------------------------------------------------------------
//  Camera ray tracer.
// ---------------------------------------------------------------------------
static const char* kSceneFS = R"GLSL(
in vec2 vUV;
out vec4 fragColor;

const int MAX_OBJECTS = 8;
const int N_BLOBS = 128;

uniform vec3  uCamPos;      // static observer, metres
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform vec3  uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uPixelAngle;

uniform int   uNumObjects;
uniform vec4  uObjPosRad[MAX_OBJECTS];   // xyz position (m), w radius (m)
uniform vec4  uObjVelTemp[MAX_OBJECTS];  // xyz velocity (m/s), w temperature (K)
uniform int   uObjEmit;                  // stars emit their own light
uniform float uObjAlbedo;

uniform float uEscapeR;
uniform float uFarR;
uniform int   uShifts;

uniform float uSimTime;     // seconds (coordinate time)
uniform int   uFlow;

uniform int   uGridOn;
uniform float uGridHalf;
uniform float uGridSpacing;
uniform float uGridYOff;
uniform float uGridAlbedo;
uniform float uGridGlow;

uniform int   uIrrOn;
uniform sampler2D uIrrX;
uniform sampler2D uIrrY;
uniform sampler2D uIrrZ;
uniform float uIrrRhoMax;
uniform float uIrrYMin;
uniform float uIrrYMax;

uniform int   uSkyOn;
uniform sampler2D uSky;
uniform float uSkyGain;
uniform mat3  uWorldToSky;
uniform int   uTestSky;

uniform float uExposure;

// ---------------- disk gas flow ----------------
float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}
float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Turbulent density fluctuations carried by the disk flow. Each eddy is born
// at a random place, lives ~2 local orbits, and every part of it moves at the
// Keplerian angular velocity Ω(r) = sqrt(GM/r³) of its own radius, so the
// differential rotation shears it into a trailing spiral arc.
float flowPerturbation(float r, float phi) {
    float delta = 0.0;
    float span = uDiskOut - uDiskIn;
    float omega = sqrt(uGM / r) / r;
    for (int k = 0; k < N_BLOBS; k++) {
        float fk = float(k);
        float r0 = uDiskIn + span * (0.02 + 0.96 * hash11(fk * 1.37 + 0.11));
        float life = 2.0 * 2.0 * PI * r0 / sqrt(uGM / r0);      // two orbital periods at r0
        float ph = uSimTime / life + hash11(fk * 7.13 + 3.7);
        float cyc = floor(ph);
        float age = ph - cyc;
        float sr = r0 * (0.010 + 0.025 * hash21(vec2(fk * 2.3, cyc + 4.4)));
        float dr = (r - r0) / sr;
        if (abs(dr) > 3.5) continue;
        float phi0 = 2.0 * PI * hash21(vec2(fk * 3.1, cyc + 0.5));
        float amp = (hash21(vec2(fk + 17.0, cyc * 1.3)) < 0.6 ? 1.2 : -0.6)
                  * (0.4 + 0.6 * hash21(vec2(fk * 5.7, cyc + 9.1)));
        float sphi = 0.08 + 0.30 * hash21(vec2(fk * 9.9, cyc + 2.2));
        float dphi = phi - phi0 - omega * age * life;            // advected by the shear flow
        dphi -= 2.0 * PI * floor((dphi + PI) / (2.0 * PI));
        float env = sin(PI * age);
        delta += amp * env * env * exp(-0.5 * dr * dr - 0.5 * (dphi / sphi) * (dphi / sphi));
    }
    return delta;
}

vec3 shadeDisk(vec3 H, float fObs, float Lz) {
    float r = length(H);
    float T = diskTempNT(r);
    if (uFlow == 1) {
        float phi = atan(-H.z, H.x);              // increases along the orbital motion
        float d = flowPerturbation(r, phi);
        T *= pow(max(1.0 + d, 0.05), 0.25);        // local dissipation F ∝ (1 + δ)
    }
    float g = uShifts == 1 ? diskRedshift(r, fObs, Lz) : 1.0;
    return planckXYZ(g * T);
}

// ---------------- disk light falling on things ----------------
void sampleIrradiance(vec3 P, out vec3 FX, out vec3 FY, out vec3 FZ) {
    float rho = length(P.xz);
    vec2 uv  = vec2(rho / uIrrRhoMax, (P.y - uIrrYMin) / (uIrrYMax - uIrrYMin));
    vec2 uvc = clamp(uv, vec2(0.0), vec2(1.0));
    float fall = 1.0;
    if (uv != uvc) {                              // outside the table: 1/d² from its edge
        vec2 edge = vec2(uvc.x * uIrrRhoMax, uIrrYMin + uvc.y * (uIrrYMax - uIrrYMin));
        fall = dot(edge, edge) / max(rho * rho + P.y * P.y, 1.0);
    }
    vec3 a = texture(uIrrX, uvc).xyz;
    vec3 b = texture(uIrrY, uvc).xyz;
    vec3 d = texture(uIrrZ, uvc).xyz;
    float ang = atan(P.z, P.x);
    float ca = cos(ang), sa = sin(ang);
    FX = vec3(a.x * ca - a.z * sa, a.y, a.x * sa + a.z * ca) * fall;
    FY = vec3(b.x * ca - b.z * sa, b.y, b.x * sa + b.z * ca) * fall;
    FZ = vec3(d.x * ca - d.z * sa, d.y, d.x * sa + d.z * ca) * fall;
}

// ---------------- stars ----------------
float segSphere(vec3 A, vec3 B, vec3 C, float R) {   // all in units of rs
    vec3 d = B - A, f = A - C;
    float a = dot(d, d), b = dot(f, d), cc = dot(f, f) - R * R;
    if (cc < 0.0) return 0.0;
    float disc = b * b - a * cc;
    if (disc < 0.0) return -1.0;
    float t = (-b - sqrt(disc)) / a;
    return (t >= 0.0 && t <= 1.0) ? t : -1.0;
}

// Blackbody photosphere (Eddington limb darkening) + disk light it reflects.
vec3 shadeStar(int k, vec3 H, vec3 segment, float fObs) {
    vec3 C = uObjPosRad[k].xyz;
    vec3 N = normalize(H - C);
    float rH = length(H);
    float fH = 1.0 - uRs / rH;
    vec3 rhat = H / rH;
    vec3 radial = dot(segment, rhat) * rhat;
    vec3 nPhoton = -normalize(radial / sqrt(fH) + (segment - radial));  // static-frame direction
    vec3 L = vec3(0.0);
    if (uObjEmit == 1) {
        float mu = max(dot(N, nPhoton), 0.0);
        float g = 1.0;
        if (uShifts == 1) {
            vec3 beta = uObjVelTemp[k].xyz / C_LIGHT;
            float gamma = inversesqrt(max(1.0 - dot(beta, beta), 1e-6));
            g = sqrt(fH / fObs) / (gamma * (1.0 - dot(beta, nPhoton)));
        }
        L += planckXYZ(g * uObjVelTemp[k].w) * (0.4 + 0.6 * mu);
    }
    if (uIrrOn == 1) {
        vec3 FX, FY, FZ;
        sampleIrradiance(H, FX, FY, FZ);
        L += uObjAlbedo / PI * vec3(max(dot(FX, N), 0.0), max(dot(FY, N), 0.0), max(dot(FZ, N), 0.0));
    }
    return L;
}

// ---------------- curvature grid (Flamm's paraboloid) ----------------
// Signed height of P above the embedding surface y = 2 sqrt(rs (ρ - rs)) + offset.
float gridSurface(vec3 P, out bool valid) {
    float rho = length(P.xz);
    valid = rho > uRs && abs(P.x) <= uGridHalf && abs(P.z) <= uGridHalf;
    return valid ? P.y - (2.0 * sqrt(uRs * (rho - uRs)) + uGridYOff) : 0.0;
}

float gridCoverage(vec3 H, float pathLen) {
    vec2 g = (H.xz + uGridHalf) / uGridSpacing;
    vec2 d = abs(fract(g + 0.5) - 0.5) * uGridSpacing;      // metres to nearest line
    float w = max(pathLen * uPixelAngle * 0.75, 1e-3 * uGridSpacing);
    return 1.0 - smoothstep(0.5 * w, 1.5 * w, min(d.x, d.y));
}

vec3 gridRadiance(vec3 H) {
    vec3 L = uGridGlow * vec3(0.9505, 1.0, 1.089);           // faint so the diagram stays readable
    if (uIrrOn == 1) {
        vec3 FX, FY, FZ;
        sampleIrradiance(H, FX, FY, FZ);
        L += uGridAlbedo / PI * vec3(length(FX), length(FY), length(FZ));
    }
    return L;
}

void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    vec3 n = normalize(uCamFwd + ndc.x * uAspect * uTanHalfFov * uCamRight
                               + ndc.y * uTanHalfFov * uCamUp);
    vec3 e1, e2, e3, q, dq;
    float E, fObs, Lz;
    initRay(uCamPos, n, e1, e2, e3, q, dq, E, fObs, Lz);

    vec3 sum = vec3(0.0);       // XYZ radiance reaching the camera
    float A = 0.0;              // opacity accumulated by grid lines
    bool escaped = false;
    vec3 prevP = uCamPos;
    float pathLen = 0.0;
    bool prevValid;
    float prevS = gridSurface(prevP, prevValid);

    for (int i = 0; i < uMaxSteps; i++) {
        float r = q.x;
        if (r < 1.5 * uRs && dq.x < 0.0) break;               // inside photon sphere, falling
        if (r > uEscapeR && dq.x > 0.0) { escaped = true; break; }

        rk4Step(q, dq, E, uStepScale * r);
        vec3 P = rayPosition(q, e1, e2, e3);
        vec3 seg = P - prevP;
        float segLen = length(seg);

        // Opaque hits: stars, disk
        float tHit = 2.0;
        int kind = 0, hitObj = -1;
        for (int k = 0; k < uNumObjects; k++) {
            float t = segSphere(prevP / uRs, P / uRs, uObjPosRad[k].xyz / uRs, uObjPosRad[k].w / uRs);
            if (t >= 0.0 && t < tHit) { tHit = t; kind = 1; hitObj = k; }
        }
        float td;
        vec3 Hd;
        if (diskCrossing(prevP, P, td, Hd) && td < tHit) { tHit = td; kind = 2; }

        // Semi-transparent grid lines in front of the hit
        if (uGridOn == 1) {
            bool valid;
            float s = gridSurface(P, valid);
            if (valid && prevValid && prevS * s < 0.0) {
                float tg = prevS / (prevS - s);
                if (tg < tHit) {
                    vec3 Hg = mix(prevP, P, tg);
                    float a = 0.85 * gridCoverage(Hg, pathLen + tg * segLen);
                    if (a > 0.0) {
                        sum += (1.0 - A) * a * gridRadiance(Hg);
                        A += (1.0 - A) * a;
                    }
                }
            }
            prevS = s;
            prevValid = valid;
        }
        pathLen += segLen;

        if (kind == 1) { sum += (1.0 - A) * shadeStar(hitObj, mix(prevP, P, tHit), seg, fObs); A = 1.0; break; }
        if (kind == 2) { sum += (1.0 - A) * shadeDisk(Hd, fObs, Lz); A = 1.0; break; }
        prevP = P;
    }

    // Escaped: follow the ray far out to get its asymptotic direction.
    vec3 skyDir = vec3(0.0, 0.0, 1.0);
    if (escaped) {
        for (int j = 0; j < 80; j++) {
            if (q.x > uFarR) break;
            rk4Step(q, dq, E, 0.15 * q.x);
        }
        skyDir = rayDirection(q, dq, e1, e2, e3);
    }
    // Lensing changes the sky footprint of each pixel; the texture gradients
    // carry that, so magnified stars brighten and demagnified ones dim.
    vec3 cs = uWorldToSky * skyDir;
    vec2 uv = vec2(fract(atan(cs.y, cs.x) / (2.0 * PI)), asin(clamp(cs.z, -1.0, 1.0)) / PI + 0.5);
    vec2 gx = dFdx(uv), gy = dFdy(uv);
    gx.x -= round(gx.x);
    gy.x -= round(gy.x);
    if (escaped && A < 0.999) {
        vec3 skyL = vec3(0.0);
        if (uTestSky == 1) skyL = vec3(0.9505, 1.0, 1.089) * (0.5 / uExposure);
        else if (uSkyOn == 1) skyL = textureGrad(uSky, uv, gx, gy).rgb * uSkyGain;
        sum += (1.0 - A) * skyL;
    }

    // CIE XYZ -> linear sRGB (D65)
    const mat3 XYZ2RGB = mat3( 3.2406, -0.9689,  0.0557,
                              -1.5372,  1.8758, -0.2040,
                              -0.4986,  0.0415,  1.0570);
    fragColor = vec4(max(XYZ2RGB * sum, 0.0) * uExposure, 1.0);
}
)GLSL";

// Display transform: hue-preserving highlight roll-off, sRGB encoding, dither.
static const char* kCompositeFS = R"GLSL(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uScene;
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
void main() {
    vec3 col = texture(uScene, vUV).rgb;
    float m = max(col.r, max(col.g, col.b));
    if (m > 0.0) {
        const float W = 8.0;                         // white point
        col *= (1.0 + m / (W * W)) / (1.0 + m);      // extended Reinhard on the max channel
    }
    col = clamp(col, 0.0, 1.0);
    col = mix(col * 12.92, 1.055 * pow(col, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, col));
    col += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
    fragColor = vec4(col, 1.0);
}
)GLSL";

// ============================================================================
//  GL helpers
// ============================================================================
static GLuint compileShader(GLenum type, const std::string& src, const char* name) {
    GLuint s = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(std::max(len, 1));
        glGetShaderInfoLog(s, len, nullptr, log.data());
        std::cerr << "Shader compile error (" << name << "):\n" << log.data() << "\n";
        exit(EXIT_FAILURE);
    }
    return s;
}

static GLuint createProgram(const std::string& vsSrc, const std::string& fsSrc, const char* name) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc, name);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc, name);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(std::max(len, 1));
        glGetProgramInfoLog(p, len, nullptr, log.data());
        std::cerr << "Program link error (" << name << "):\n" << log.data() << "\n";
        exit(EXIT_FAILURE);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

static void setInt(GLuint p, const char* n, int v)          { glUniform1i(glGetUniformLocation(p, n), v); }
static void setFloat(GLuint p, const char* n, float v)      { glUniform1f(glGetUniformLocation(p, n), v); }
static void setVec2(GLuint p, const char* n, vec2 v)        { glUniform2f(glGetUniformLocation(p, n), v.x, v.y); }
static void setVec3(GLuint p, const char* n, const vec3& v) { glUniform3f(glGetUniformLocation(p, n), v.x, v.y, v.z); }

static GLuint make1DTexture(const std::vector<float>& data, int comps) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);
    GLenum ifmt = comps == 3 ? GL_RGB32F : GL_R32F;
    GLenum fmt  = comps == 3 ? GL_RGB : GL_RED;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage1D(GL_TEXTURE_1D, 0, ifmt, GLsizei(data.size() / comps), 0, fmt, GL_FLOAT, data.data());
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    return t;
}

static GLuint make2DTexture(int w, int h, GLenum ifmt, GLenum fmt, const float* data) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, GL_FLOAT, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

struct RenderTarget {
    GLuint fbo = 0, tex = 0;
    int w = 0, h = 0;
    void create(int width, int height, GLenum internalFmt, GLenum type) {
        destroy();
        w = std::max(1, width);
        h = std::max(1, height);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, internalFmt, w, h, 0, GL_RGBA, type, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            std::cerr << "[WARN] framebuffer incomplete (" << w << "x" << h << ")\n";
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    void destroy() {
        if (fbo) glDeleteFramebuffers(1, &fbo);
        if (tex) glDeleteTextures(1, &tex);
        fbo = tex = 0;
        w = h = 0;
    }
};

// ============================================================================
//  Camera, grid and settings
// ============================================================================
struct Camera {
    // A static observer orbiting the hole's centre (your camera model).
    float radius = 1.9e11f;                     // m (set to 15 rs in main)
    float minRadius = 1.4e10f, maxRadius = 1e12f;
    float azimuth = 0.0f;
    float elevation = glm::radians(80.0f);      // polar angle from +y; 90° = disk plane
    float fovY = 60.0f;
    float orbitSpeed = 0.01f;

    bool dragging = false;
    double lastX = 0.0, lastY = 0.0;

    vec3 position() const {
        float e = glm::clamp(elevation, 0.01f, float(M_PI) - 0.01f);
        return vec3(radius * std::sin(e) * std::cos(azimuth),
                    radius * std::cos(e),
                    radius * std::sin(e) * std::sin(azimuth));
    }
    void setView(float dist, float inclinationDeg) {
        radius = glm::clamp(dist, minRadius, maxRadius);
        elevation = glm::radians(90.0f - inclinationDeg);
    }
};

// Your grid: 25 x 25 cells, 1e10 m spacing, warped into Flamm's paraboloid
// y = 2 sqrt(rs (ρ - rs)) (the spatial geometry of the equatorial plane),
// placed below the disk.
struct Grid {
    double half = 12.5 * 1e10;
    double spacing = 1e10;
    double yOff = 0.0;
    void build(double rs) {
        double rhoCorner = std::sqrt(2.0) * half;
        yOff = -2.0 * std::sqrt(rs * (rhoCorner - rs)) - 0.5 * rs;
    }
    double extent() const { return std::sqrt(2.0 * half * half + yOff * yOff); }
};

struct Settings {
    bool  shifts = true;        // gravitational + Doppler frequency shifts
    bool  gravity = true;       // stars move
    bool  grid = true;          // lensed curvature grid
    bool  sky = true;           // background stars
    bool  flow = true;          // disk turbulence carried by the flow
    bool  starEmit = true;      // stars shine (off: only reflected disk light)
    bool  paused = false;
    bool  testSky = false;      // debug only
    float ev = 0.0f;            // exposure compensation, stops
    float skyBoost = 0.0f;      // extra stops for the background sky (set in main)
    double timeScale = 600.0;   // simulated seconds per real second
    float renderScale = 1.0f;
    int   maxSteps = 4000;
    float stepScale = 0.02f;    // affine step = stepScale * r
};

// ============================================================================
//  Engine
// ============================================================================
struct Engine {
    static const int MAX_OBJECTS = 8;
    static const int IRR_W = 96, IRR_H = 64;

    GLFWwindow* window = nullptr;
    GLuint vao = 0;
    GLuint sceneProg = 0, compositeProg = 0, irrProg = 0;
    GLuint planckTex = 0, diskTex = 0, skyTex = 0;
    GLuint irrTex[3] = { 0, 0, 0 };
    float irrRhoMax = 0.0f, irrYMin = 0.0f, irrYMax = 0.0f;
    RenderTarget scene;

    Engine(int width, int height, bool visible) {
        if (!glfwInit()) {
            std::cerr << "GLFW init failed\n";
            exit(EXIT_FAILURE);
        }
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
        window = glfwCreateWindow(width, height, "Black Hole", nullptr, nullptr);
        if (!window) {
            std::cerr << "Failed to create GLFW window\n";
            glfwTerminate();
            exit(EXIT_FAILURE);
        }
        glfwMakeContextCurrent(window);
        glewExperimental = GL_TRUE;
        GLenum err = glewInit();
        if (err != GLEW_OK) {
            std::cerr << "Failed to initialize GLEW: " << (const char*)glewGetErrorString(err) << "\n";
            glfwTerminate();
            exit(EXIT_FAILURE);
        }
        glGetError();
        std::cout << "OpenGL  " << glGetString(GL_VERSION) << "  |  " << glGetString(GL_RENDERER) << "\n";
        glfwSwapInterval(1);

        const std::string header = "#version 330 core\n";
        glGenVertexArrays(1, &vao);
        sceneProg     = createProgram(kFullscreenVS, header + kCommonGLSL + kSceneFS, "geodesic tracer");
        irrProg       = createProgram(kFullscreenVS, header + kCommonGLSL + kIrradianceFS, "disk illumination");
        compositeProg = createProgram(kFullscreenVS, kCompositeFS, "composite");
    }

    ~Engine() {
        scene.destroy();
        glDeleteTextures(1, &planckTex);
        glDeleteTextures(1, &diskTex);
        glDeleteTextures(1, &skyTex);
        glDeleteTextures(3, irrTex);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(sceneProg);
        glDeleteProgram(irrProg);
        glDeleteProgram(compositeProg);
        glfwDestroyWindow(window);
        glfwTerminate();
    }

    void uploadTables(const PlanckTable& planck, const DiskProfile& disk) {
        planckTex = make1DTexture(planck.lnXYZ, 3);
        diskTex = make1DTexture(disk.valid ? disk.T : std::vector<float>{ 0.0f, 0.0f }, 1);
    }

    void uploadSky(const SkyMap& sky) {
        glGenTextures(1, &skyTex);
        glBindTexture(GL_TEXTURE_2D, skyTex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        if (sky.stars > 0)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, sky.W, sky.H, 0, GL_RGB, GL_FLOAT, sky.xyz.data());
        else {
            float zero[3] = { 0.0f, 0.0f, 0.0f };
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, 1, 1, 0, GL_RGB, GL_FLOAT, zero);
        }
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        if (GLEW_EXT_texture_filter_anisotropic)
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0f);
    }

    void setCommonUniforms(GLuint p, const BlackHole& bh, const DiskProfile& disk, const PlanckTable& planck,
                           int maxSteps, float stepScale) {
        setFloat(p, "uRs", float(bh.rs()));
        setFloat(p, "uGM", float(bh.GM()));
        setFloat(p, "uStepScale", stepScale);
        setInt(p, "uMaxSteps", maxSteps);
        setInt(p, "uHasDisk", disk.valid ? 1 : 0);
        setFloat(p, "uDiskIn", float(disk.rIn));
        setFloat(p, "uDiskOut", float(disk.rOut));
        setFloat(p, "uDiskTempN", float(disk.valid ? disk.T.size() : 2));
        setFloat(p, "uPlanckN", float(planck.n));
        setFloat(p, "uLnTmin", float(planck.lnTmin));
        setFloat(p, "uLnTmax", float(planck.lnTmax));
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_1D, diskTex);
        setInt(p, "uDiskTemp", 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_1D, planckTex);
        setInt(p, "uPlanck", 1);
    }

    // Trace the disk's light to a (ρ, y) grid of points along bent geodesics.
    void computeDiskIllumination(const BlackHole& bh, const DiskProfile& disk, const PlanckTable& planck) {
        double rs = bh.rs();
        irrRhoMax = float(40.0 * rs);
        irrYMin = float(-12.0 * rs);
        irrYMax = float(12.0 * rs);
        for (int i = 0; i < 3; i++) irrTex[i] = make2DTexture(IRR_W, IRR_H, GL_RGBA32F, GL_RGBA, nullptr);
        if (!disk.valid) return;

        GLuint fbo = 0;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        GLenum bufs[3];
        for (int i = 0; i < 3; i++) {
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, irrTex[i], 0);
            bufs[i] = GL_COLOR_ATTACHMENT0 + i;
        }
        glDrawBuffers(3, bufs);
        glViewport(0, 0, IRR_W, IRR_H);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);

        glUseProgram(irrProg);
        setCommonUniforms(irrProg, bh, disk, planck, 4000, 0.02f);
        setVec2(irrProg, "uIrrSize", vec2(IRR_W, IRR_H));
        setFloat(irrProg, "uIrrRhoMax", irrRhoMax);
        setFloat(irrProg, "uIrrYMin", irrYMin);
        setFloat(irrProg, "uIrrYMax", irrYMax);
        const int total = 2048, perPass = 64;
        setInt(irrProg, "uDirTotal", total);
        setInt(irrProg, "uDirCount", perPass);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int off = 0; off < total; off += perPass) {
            setInt(irrProg, "uDirOffset", off);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish();       // keep each GPU submission short
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        glDisable(GL_BLEND);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        std::cout << "Disk light traced to " << IRR_W * IRR_H << " points x " << total
                  << " directions in " << std::fixed << std::setprecision(0) << ms << " ms\n" << std::defaultfloat;
    }

    void ensureTarget(int w, int h) {
        w = std::max(1, w);
        h = std::max(1, h);
        if (scene.w != w || scene.h != h) scene.create(w, h, GL_RGBA32F, GL_FLOAT);
    }

    void drawFullscreen() {
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    void render(const Camera& cam, const BlackHole& bh, const DiskProfile& disk, const PlanckTable& planck,
                const Grid& grid, const mat3& worldToSky, const std::vector<Body>& bodies,
                const Settings& s, double simTime, float refLuminance, GLuint outFbo, int outW, int outH) {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);

        vec3 pos   = cam.position();
        vec3 fwd   = glm::normalize(-pos);
        vec3 right = glm::normalize(glm::cross(fwd, vec3(0, 1, 0)));
        vec3 up    = glm::cross(right, fwd);
        float tanHalf = std::tan(glm::radians(cam.fovY) * 0.5f);
        float aspect = float(outW) / float(std::max(outH, 1));
        float exposure = 1.5f / refLuminance * std::pow(2.0f, s.ev);

        // Stars and the escape radius beyond which nothing can be hit.
        std::vector<vec4> posRad, velTemp;
        double escapeR = std::max({ double(cam.radius), bh.diskR2 * bh.rs(), s.grid ? grid.extent() : 0.0 });
        for (const Body& b : bodies) {
            if (!b.alive || int(posRad.size()) >= MAX_OBJECTS) continue;
            posRad.push_back(vec4(vec3(b.pos), float(b.radius)));
            velTemp.push_back(vec4(vec3(b.vel), float(b.temperature)));
            escapeR = std::max(escapeR, glm::length(b.pos) + b.radius);
        }
        escapeR = escapeR * 1.05 + bh.rs();

        // ---- 1. Geodesic ray trace into an HDR buffer ----
        glBindFramebuffer(GL_FRAMEBUFFER, scene.fbo);
        glViewport(0, 0, scene.w, scene.h);
        GLuint p = sceneProg;
        glUseProgram(p);
        setCommonUniforms(p, bh, disk, planck, s.maxSteps, s.stepScale);
        setVec3(p, "uCamPos", pos);
        setVec3(p, "uCamRight", right);
        setVec3(p, "uCamUp", up);
        setVec3(p, "uCamFwd", fwd);
        setFloat(p, "uTanHalfFov", tanHalf);
        setFloat(p, "uAspect", aspect);
        setFloat(p, "uPixelAngle", 2.0f * tanHalf / float(scene.h));
        setInt(p, "uNumObjects", int(posRad.size()));
        if (!posRad.empty()) {
            glUniform4fv(glGetUniformLocation(p, "uObjPosRad"), GLsizei(posRad.size()), glm::value_ptr(posRad[0]));
            glUniform4fv(glGetUniformLocation(p, "uObjVelTemp"), GLsizei(velTemp.size()), glm::value_ptr(velTemp[0]));
        }
        setInt(p, "uObjEmit", s.starEmit ? 1 : 0);
        setFloat(p, "uObjAlbedo", 0.5f);
        setFloat(p, "uEscapeR", float(escapeR));
        setFloat(p, "uFarR", float(2000.0 * bh.rs()));
        setInt(p, "uShifts", s.shifts ? 1 : 0);
        setFloat(p, "uSimTime", float(simTime));
        setInt(p, "uFlow", s.flow ? 1 : 0);
        setInt(p, "uGridOn", s.grid ? 1 : 0);
        setFloat(p, "uGridHalf", float(grid.half));
        setFloat(p, "uGridSpacing", float(grid.spacing));
        setFloat(p, "uGridYOff", float(grid.yOff));
        setFloat(p, "uGridAlbedo", 0.6f);
        setFloat(p, "uGridGlow", 0.02f * refLuminance);
        setInt(p, "uIrrOn", 1);
        setFloat(p, "uIrrRhoMax", irrRhoMax);
        setFloat(p, "uIrrYMin", irrYMin);
        setFloat(p, "uIrrYMax", irrYMax);
        setInt(p, "uSkyOn", s.sky ? 1 : 0);
        setFloat(p, "uSkyGain", std::pow(2.0f, s.skyBoost));
        glUniformMatrix3fv(glGetUniformLocation(p, "uWorldToSky"), 1, GL_FALSE, glm::value_ptr(worldToSky));
        setInt(p, "uTestSky", s.testSky ? 1 : 0);
        setFloat(p, "uExposure", exposure);
        const char* irrNames[3] = { "uIrrX", "uIrrY", "uIrrZ" };
        for (int i = 0; i < 3; i++) {
            glActiveTexture(GL_TEXTURE2 + i);
            glBindTexture(GL_TEXTURE_2D, irrTex[i]);
            setInt(p, irrNames[i], 2 + i);
        }
        glActiveTexture(GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_2D, skyTex);
        setInt(p, "uSky", 5);
        drawFullscreen();

        // ---- 2. Display transform ----
        glBindFramebuffer(GL_FRAMEBUFFER, outFbo);
        glViewport(0, 0, outW, outH);
        glUseProgram(compositeProg);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, scene.tex);
        setInt(compositeProg, "uScene", 0);
        drawFullscreen();
    }
};

// ============================================================================
//  Application
// ============================================================================
struct App {
    Engine* engine = nullptr;
    BlackHole hole;
    DiskProfile disk;
    PlanckTable planck;
    SkyMap sky;
    Grid grid;
    mat3 worldToSky = mat3(1.0f);
    std::vector<Body> bodies;
    Camera camera;
    Settings settings;
    double simTime = 0.0;
    float refLuminance = 1.0f;     // luminance of the disk's peak temperature, cd/m²
};

static void printHelp() {
    std::cout <<
        "\nControls\n"
        "  Left drag   orbit camera              Scroll      zoom\n"
        "  G           toggle gravity (stars)    Right hold  gravity on\n"
        "  F           toggle disk flow          D           toggle redshift/Doppler\n"
        "  V           toggle curvature grid     B           toggle background stars\n"
        "  L           toggle star emission (see only disk light reflected on them)\n"
        "  [ / ]       exposure -/+ 1/2 stop     , / .       sky boost -/+ 1 stop\n"
        "  - / =       time speed                P           pause time\n"
        "  R           cycle render scale        0-3         preset views\n"
        "  H           help                      Esc         quit\n\n";
}

static void setupCallbacks(App& app) {
    GLFWwindow* win = app.engine->window;
    glfwSetWindowUserPointer(win, &app);

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int) {
        App* a = (App*)glfwGetWindowUserPointer(w);
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            a->camera.dragging = (action == GLFW_PRESS);
            glfwGetCursorPos(w, &a->camera.lastX, &a->camera.lastY);
        }
        if (button == GLFW_MOUSE_BUTTON_RIGHT)
            a->settings.gravity = (action == GLFW_PRESS);
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double x, double y) {
        App* a = (App*)glfwGetWindowUserPointer(w);
        Camera& cam = a->camera;
        if (cam.dragging) {
            cam.azimuth   += float(x - cam.lastX) * cam.orbitSpeed;
            cam.elevation -= float(y - cam.lastY) * cam.orbitSpeed;
            cam.elevation  = glm::clamp(cam.elevation, 0.01f, float(M_PI) - 0.01f);
        }
        cam.lastX = x;
        cam.lastY = y;
    });

    glfwSetScrollCallback(win, [](GLFWwindow* w, double, double yoff) {
        App* a = (App*)glfwGetWindowUserPointer(w);
        Camera& cam = a->camera;
        cam.radius = glm::clamp(cam.radius * std::pow(0.9f, float(yoff)), cam.minRadius, cam.maxRadius);
    });

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
        App* a = (App*)glfwGetWindowUserPointer(w);
        Settings& s = a->settings;
        float rs = float(a->hole.rs());
        switch (key) {
            case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
            case GLFW_KEY_G:
                s.gravity = !s.gravity;
                std::cout << "[INFO] Gravity turned " << (s.gravity ? "ON" : "OFF") << "\n";
                break;
            case GLFW_KEY_F: s.flow = !s.flow; break;
            case GLFW_KEY_D: s.shifts = !s.shifts; break;
            case GLFW_KEY_V: s.grid = !s.grid; break;
            case GLFW_KEY_B: s.sky = !s.sky; break;
            case GLFW_KEY_L: s.starEmit = !s.starEmit; break;
            case GLFW_KEY_P: s.paused = !s.paused; break;
            case GLFW_KEY_LEFT_BRACKET:  s.ev -= 0.5f; break;
            case GLFW_KEY_RIGHT_BRACKET: s.ev += 0.5f; break;
            case GLFW_KEY_COMMA:  s.skyBoost -= 1.0f; break;
            case GLFW_KEY_PERIOD: s.skyBoost += 1.0f; break;
            case GLFW_KEY_MINUS: s.timeScale = std::max(s.timeScale / 2.0, 1.0); break;
            case GLFW_KEY_EQUAL: s.timeScale = std::min(s.timeScale * 2.0, 1e6); break;
            case GLFW_KEY_R: {
                const float scales[] = { 0.5f, 0.75f, 1.0f, 1.5f, 2.0f };
                int idx = 0;
                for (int i = 0; i < 5; i++) if (std::fabs(scales[i] - s.renderScale) < 0.01f) idx = i;
                s.renderScale = scales[(idx + 1) % 5];
                break;
            }
            case GLFW_KEY_0: a->camera.radius = 6.34194e10f; a->camera.elevation = float(M_PI) / 2.0f; break; // your original camera
            case GLFW_KEY_1: a->camera.setView(15.0f * rs, 10.0f); break;
            case GLFW_KEY_2: a->camera.setView(15.0f * rs, 0.5f);  break;
            case GLFW_KEY_3: a->camera.setView(20.0f * rs, 60.0f); break;
            case GLFW_KEY_H: printHelp(); break;
            default: break;
        }
    });
}

static void printSummary(const App& app) {
    const BlackHole& bh = app.hole;
    double rs = bh.rs();
    std::cout << std::setprecision(4)
        << "\n--- Physical setup -----------------------------------------------\n"
        << "Mass                 " << bh.massKg << " kg  (" << bh.massKg / M_SUN << " M_sun)\n"
        << "Schwarzschild radius " << rs << " m\n"
        << "Photon sphere        " << 1.5 * rs << " m   (1.5 rs)\n"
        << "Shadow edge (b_crit) " << 1.5 * std::sqrt(3.0) * rs << " m   (2.598 rs)\n"
        << "ISCO                 " << bh.rIsco() << " m   (3 rs)\n"
        << "Disk (your values)   " << bh.diskR1 << " - " << bh.diskR2 << " rs";
    if (bh.diskR1 * rs < bh.rIsco())
        std::cout << "  (gas inside 3 rs plunges and emits nothing)";
    std::cout << "\n"
        << "Accretion rate       " << bh.mdot() << " kg/s  = " << bh.mdot() * 3.15576e7 / M_SUN
        << " M_sun/yr  (" << bh.eddingtonRatio << " x Eddington)\n";
    if (app.disk.valid) {
        std::cout << "Peak disk temperature " << app.disk.Tpeak << " K at " << app.disk.rPeak / rs << " rs\n"
                  << "Disk orbital period  " << bh.orbitalPeriod(app.disk.rIn) / 60.0 << " min (inner edge) - "
                  << bh.orbitalPeriod(app.disk.rOut) / 60.0 << " min (outer edge)\n";
    }
    for (const Body& b : app.bodies) {
        double r = glm::length(b.pos);
        std::cout << b.name << ": T = " << b.temperature << " K, r = " << r / rs << " rs, v = "
                  << glm::length(b.vel) / c << " c, orbital period " << bh.orbitalPeriod(r) / 3600.0 << " h\n";
    }
    std::cout << "Background           " << app.sky.stars << " stars (Yale Bright Star Catalog)\n"
              << "------------------------------------------------------------------\n";
}

// CPU checks of the physics against textbook results.
static int selfTest(const App& app) {
    using namespace physics;
    bool ok = true;
    auto check = [&](const char* what, double got, double want, double tol) {
        bool pass = std::fabs(got - want) <= tol * std::fabs(want);
        ok = ok && pass;
        std::cout << (pass ? "  PASS  " : "  FAIL  ") << std::left << std::setw(44) << what
                  << std::right << std::setprecision(6) << got << "   (expected " << want << ")\n";
    };
    std::cout << "\nSelf-test\n";

    // σT⁴/π × 92 lm/W (blackbody luminous efficacy at 5772 K) = 1.846e9 cd/m²
    dvec3 sun = blackbodyXYZ(5772.0);
    check("blackbody 5772 K luminance (cd/m^2)", sun.y, 1.846e9, 0.02);
    dvec3 w = blackbodyXYZ(6504.0);
    check("blackbody 6504 K chromaticity x", w.x / (w.x + w.y + w.z), 0.3135, 0.01);
    check("blackbody 6504 K chromaticity y", w.y / (w.x + w.y + w.z), 0.3237, 0.01);
    check("Sun B-V 0.65 -> temperature (K)", temperatureFromBV(0.65), 5772.0, 0.03);

    double rs = 1.0, lo = 1.0, hi = 5.0, d = 0.0;
    for (int i = 0; i < 40; i++) {
        double mid = 0.5 * (lo + hi);
        if (tracePhoton(rs, 1e4, mid, d)) lo = mid; else hi = mid;
    }
    check("critical impact parameter (rs)", 0.5 * (lo + hi), 1.5 * std::sqrt(3.0), 1e-3);
    double b = 100.0;
    tracePhoton(rs, 1e6, b, d);
    check("light bending at b = 100 rs (rad)", d, 2.0 / b + 15.0 * M_PI / 16.0 / (b * b), 1e-3);

    // Far from the hole the Novikov–Thorne flux must reduce to the Newtonian
    // Shakura–Sunyaev value 3 G M Mdot / (8 pi r^3) (1 - sqrt(r_in / r)).
    BlackHole far = app.hole;
    far.diskR1 = 3.0;
    far.diskR2 = 3000.0;
    DiskProfile p;
    p.build(far, 4097);
    double r = 2000.0 * far.rs();
    double x = (r - p.rIn) / (p.rOut - p.rIn) * (p.T.size() - 1);
    double Tnt = p.T[size_t(x + 0.5)];
    double Fnewt = 3.0 * far.GM() * far.mdot() / (8.0 * M_PI * r * r * r) * (1.0 - std::sqrt(p.rIn / r));
    check("disk T at 2000 rs vs Newtonian limit (K)", Tnt, std::pow(Fnewt / SIGMA_SB, 0.25), 0.01);

    std::cout << (ok ? "All checks passed.\n" : "SOME CHECKS FAILED.\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

// ---------------------------------------------------------------------------
//  Command line
// ---------------------------------------------------------------------------
struct Options {
    std::string shotPath;
    int width = 1280, height = 720;
    float dist = -1.0f, incl = -1000.0f, az = -1000.0f, ev = 0.0f, scale = 1.0f;
    float skyBoost = -1000.0f;
    double simTime = 0.0;
    std::string recordDir;     // --record: write a camera fly-around as numbered frames
    int frames = 180;
    float fps = 30.0f;
    bool noShifts = false, noDisk = false, noGrid = false, noSky = false, noFlow = false;
    bool noStarEmit = false, testSky = false, selftest = false;
};

static Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : "0"; };
        if      (a == "--shot")       o.shotPath = next();
        else if (a == "--size")       { std::string v = next(); sscanf(v.c_str(), "%dx%d", &o.width, &o.height); }
        else if (a == "--dist")       o.dist = std::stof(next());
        else if (a == "--incl")       o.incl = std::stof(next());
        else if (a == "--az")         o.az = std::stof(next());
        else if (a == "--ev")         o.ev = std::stof(next());
        else if (a == "--skyboost")   o.skyBoost = std::stof(next());
        else if (a == "--scale")      o.scale = std::stof(next());
        else if (a == "--simtime")    o.simTime = std::stod(next());
        else if (a == "--record")     o.recordDir = next();
        else if (a == "--frames")     o.frames = std::max(1, std::stoi(next()));
        else if (a == "--fps")        o.fps = std::max(1.0f, std::stof(next()));
        else if (a == "--noshifts")   o.noShifts = true;
        else if (a == "--nodisk")     o.noDisk = true;
        else if (a == "--nogrid")     o.noGrid = true;
        else if (a == "--nosky")      o.noSky = true;
        else if (a == "--noflow")     o.noFlow = true;
        else if (a == "--nostaremit") o.noStarEmit = true;
        else if (a == "--testsky")    o.testSky = true;
        else if (a == "--selftest")   o.selftest = true;
        else std::cerr << "[WARN] unknown argument: " << a << "\n";
    }
    o.width = std::max(16, o.width);
    o.height = std::max(16, o.height);
    return o;
}

static bool writePPM(const std::string& path, int w, int h, const std::vector<unsigned char>& rgb) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << " " << h << "\n255\n";
    for (int y = h - 1; y >= 0; y--)
        f.write((const char*)&rgb[size_t(y) * w * 3], w * 3);
    return bool(f);
}

static int renderShot(App& app, const Options& o) {
    Engine& e = *app.engine;
    RenderTarget out;
    out.create(o.width, o.height, GL_RGBA8, GL_UNSIGNED_BYTE);
    e.ensureTarget(int(o.width * o.scale), int(o.height * o.scale));

    auto t0 = std::chrono::high_resolution_clock::now();
    e.render(app.camera, app.hole, app.disk, app.planck, app.grid, app.worldToSky, app.bodies,
             app.settings, app.simTime, app.refLuminance, out.fbo, o.width, o.height);
    glFinish();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::vector<unsigned char> pixels(size_t(o.width) * o.height * 3);
    glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, o.width, o.height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    out.destroy();

    if (!writePPM(o.shotPath, o.width, o.height, pixels)) {
        std::cerr << "Failed to write " << o.shotPath << "\n";
        return EXIT_FAILURE;
    }
    std::cout << "Rendered " << o.width << "x" << o.height << " in " << std::fixed << std::setprecision(1)
              << ms << " ms -> " << o.shotPath << "\n" << std::defaultfloat;
    return EXIT_SUCCESS;
}

// Fly-around for demos: the camera swings 90° around the hole while sinking
// from 12° above the disk to nearly edge-on; disk flow and star orbits run at
// the normal time scale. Frames are written as dir/frame_0000.ppm, ...
static int recordDemo(App& app, Options o) {
    float rs = float(app.hole.rs());
    double dt = app.settings.timeScale / o.fps;
    int failures = 0;
    for (int i = 0; i < o.frames; i++) {
        float u = o.frames > 1 ? float(i) / float(o.frames - 1) : 0.0f;
        float e = u * u * (3.0f - 2.0f * u);                     // smoothstep easing
        app.camera.azimuth = glm::radians(-20.0f + 90.0f * e);
        app.camera.setView((16.0f - 3.0f * e) * rs, 12.0f - 9.0f * e);
        char name[64];
        std::snprintf(name, sizeof(name), "/frame_%04d.ppm", i);
        o.shotPath = o.recordDir + name;
        if (renderShot(app, o) != EXIT_SUCCESS) failures++;
        app.simTime += dt;
        if (app.settings.gravity) stepBodies(app.bodies, app.hole, dt);
    }
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

// Orientation of the sky: Orion's belt sits behind the hole for the default
// camera, celestial north is "up" (+y).
static mat3 makeWorldToSky() {
    double ra = glm::radians(84.0), dec = glm::radians(-1.2);
    dvec3 back(std::cos(dec) * std::cos(ra), std::cos(dec) * std::sin(ra), std::sin(dec));
    dvec3 north(0, 0, 1);
    dvec3 up = glm::normalize(north - glm::dot(north, back) * back);
    dvec3 cx = -back;                       // world +x
    dvec3 cy = up;                          // world +y
    dvec3 cz = glm::cross(cx, cy);          // world +z
    return mat3(vec3(cx), vec3(cy), vec3(cz));
}

static std::string exeDirectory(const char* argv0) {
    std::string s(argv0 ? argv0 : "");
    size_t p = s.find_last_of("/\\");
    return p == std::string::npos ? std::string(".") : s.substr(0, p);
}

// ============================================================================
//  main
// ============================================================================
int main(int argc, char** argv) {
    Options opt = parseArgs(argc, argv);

    App app;
    if (opt.noDisk) app.hole.diskR2 = 0.0;
    app.disk.build(app.hole, 512);
    app.planck.build();
    app.bodies = makeBodies(app.hole);
    app.grid.build(app.hole.rs());
    app.worldToSky = makeWorldToSky();
    if (!app.sky.load("data/bsc5.dat") && !app.sky.load(exeDirectory(argv[0]) + "/data/bsc5.dat"))
        std::cerr << "[WARN] data/bsc5.dat not found - background sky will be empty\n";
    printSummary(app);
    if (opt.selftest) return selfTest(app);

    // Exposure: 0 EV puts the hottest (unshifted) disk temperature at 1.5 display units.
    double refT = app.disk.valid ? app.disk.Tpeak : 5772.0;
    app.refLuminance = float(physics::blackbodyXYZ(refT).y);
    // Sky boost: real stars are ~10^8 times fainter than the disk. The default
    // boost shows a magnitude-0 star at roughly display brightness 3.
    app.settings.skyBoost = std::round(float(std::log2(2.2 * app.refLuminance)));

    float rs = float(app.hole.rs());
    app.camera.minRadius = 1.1f * rs;
    app.camera.radius = 15.0f * rs;
    if (opt.dist > 0.0f) app.camera.radius = glm::clamp(opt.dist * rs, app.camera.minRadius, app.camera.maxRadius);
    if (opt.incl > -999.0f) app.camera.elevation = glm::radians(90.0f - opt.incl);
    if (opt.az > -999.0f) app.camera.azimuth = glm::radians(opt.az);
    Settings& s = app.settings;
    s.ev = opt.ev;
    if (opt.skyBoost > -999.0f) s.skyBoost = opt.skyBoost;
    s.shifts = !opt.noShifts;
    s.grid = !opt.noGrid;
    s.sky = !opt.noSky;
    s.flow = !opt.noFlow;
    s.starEmit = !opt.noStarEmit;
    s.testSky = opt.testSky;

    bool offline = !opt.shotPath.empty() || !opt.recordDir.empty();
    Engine engine(offline ? opt.width : 1280, offline ? opt.height : 720, !offline);
    app.engine = &engine;
    engine.uploadTables(app.planck, app.disk);
    engine.uploadSky(app.sky);
    engine.computeDiskIllumination(app.hole, app.disk, app.planck);

    if (offline) {
        app.simTime = opt.simTime;
        if (opt.simTime > 0.0) stepBodies(app.bodies, app.hole, opt.simTime);
        return opt.recordDir.empty() ? renderShot(app, opt) : recordDemo(app, opt);
    }

    setupCallbacks(app);
    printHelp();

    double lastTime = glfwGetTime();
    double lastPrintTime = lastTime;
    int framesCount = 0;

    while (!glfwWindowShouldClose(engine.window)) {
        double now = glfwGetTime();
        double dt = now - lastTime;
        lastTime = now;

        if (!s.paused) {
            app.simTime += dt * s.timeScale;
            if (s.gravity) stepBodies(app.bodies, app.hole, dt * s.timeScale);
        }

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(engine.window, &fbW, &fbH);
        if (fbW == 0 || fbH == 0) { glfwWaitEvents(); continue; }

        engine.ensureTarget(int(fbW * s.renderScale), int(fbH * s.renderScale));
        engine.render(app.camera, app.hole, app.disk, app.planck, app.grid, app.worldToSky, app.bodies,
                      s, app.simTime, app.refLuminance, 0, fbW, fbH);
        glfwSwapBuffers(engine.window);
        glfwPollEvents();

        framesCount++;
        if (now - lastPrintTime >= 0.5) {
            std::ostringstream title;
            title << std::fixed << "Black Hole  |  " << std::setprecision(0) << framesCount / (now - lastPrintTime)
                  << " fps  |  r = " << std::setprecision(1) << app.camera.radius / rs << " rs"
                  << "  |  t = " << app.simTime / 3600.0 << " h (x" << std::setprecision(0) << s.timeScale << ")"
                  << (s.paused ? " paused" : "")
                  << "  |  EV " << std::showpos << std::setprecision(1) << s.ev
                  << "  sky +" << std::noshowpos << std::setprecision(0) << s.skyBoost
                  << "  |  shifts " << (s.shifts ? "on" : "off")
                  << "  flow " << (s.flow ? "on" : "off")
                  << "  gravity " << (s.gravity ? "on" : "off");
            glfwSetWindowTitle(engine.window, title.str().c_str());
            lastPrintTime = now;
            framesCount = 0;
        }
    }
    return 0;
}
