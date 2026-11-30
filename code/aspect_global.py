"""Global 3D mantle convection driven by a plate history (gap fill part 2, second form; E-1129-D15; PARAM_AUDIT 12.12).
Method of Bunge et al. 1998 / Zhang et al. 2010: the surface velocities of the plate history are prescribed at the top of
a 3D spherical shell from T_START_MA to today, the mantle below convects freely (slabs, upwellings and their
dynamic topography come out of the solution instead of being placed). ASPECT v3.0.0 (built as tectonics/aspect_brune.py),
material model, data and solver settings of its cookbook "steinberger" (Steinberger & Calderwood 2006 viscosity with
lateral temperature dependence, pyrolite tables from Perple_X / Stixrude), in 3D.
Inputs: results/aspect_global_inputs_<delivery>.npz (mantle/aspect_global_inputs.py), written here as ASPECT ascii
boundary files (m/yr: with 'Use years in output' ASPECT divides the file values by its year, source/boundary_velocity/
ascii_data.cc:119; spherical unit vectors r, east, south).
Output per run: statistics, log, the surface dynamic topography at the step nearest to every 5 Myr mark, checkpoint
(restart.zip resumes a run in the next segment), timing. Smoke (ASPECT_SMOKE=1): a few steps only, for the cost per step.
Mesh: coarse shell of 6 x 4^(LAT_REF - GLOBAL_REF) surface cells and three radial layers (the top TOP_DZ_KM x
2^GLOBAL_REF, two equal ones below; ASPECT 3.0.0 checks the 2nd list entry against the inner radius,
spherical_shell.cc:994, so a one-entry list aborts - run 46338934638), then GLOBAL_REF global refinements: the geometric
multigrid Stokes solver needs that level hierarchy (a mesh extruded at full resolution has 1 level and the solver stalled,
run 46291941427), and its coarsest level is only smoothed, not solved (stokes_matrix_free.cc:1758, 1820), so it must be
small (1536 coarse cells: 300-500 iterations per solve, E-1129-D15 smoke 5). Result: TOP_DZ_KM layers in the top
(lithosphere, mantle/diag/boundary_layer_resolution.py), 2 x 2^GLOBAL_REF equal layers below, ~290 km laterally.
Env: ASPECT_LAT_REF (5), ASPECT_TOP_DZ_KM (50), ASPECT_WALL_H (5.3), ASPECT_STOKES (unset = default solver | amg = block AMG), ASPECT_SMOKE, ASPECT_STEPS (smoke steps, 5), DELIVERY.
Usage (cloud): python aspect_global.py
"""
import glob, json, os, re, shutil, subprocess, time, zipfile
import numpy as np

A = "/tmp/aspect"; B = "/tmp/aspect-build"; D = os.environ.get("ASPECT_DIR", "/tmp/run"); OUT = f"{D}/output"
LAT_REF = int(os.environ.get("ASPECT_LAT_REF", "5"))      # 6144 surface cells, ~290 km (as the speed test; PARAM_AUDIT 12.12)
TOP_DZ_KM = float(os.environ.get("ASPECT_TOP_DZ_KM", "50"))  # layer thickness in the lithosphere (PARAM_AUDIT 12.12)
GLOBAL_REF = 3                            # global refinements -> 4 multigrid levels, 288 coarse cells (PARAM_AUDIT 12.12)
TOP_DEPTH_KM = TOP_DZ_KM * 2 ** GLOBAL_REF   # 400 km: >= thick continental lithosphere ~250 km (PARAM_AUDIT 12.12)
WALL_H = float(os.environ.get("ASPECT_WALL_H", "5.3"))
STOKES = {"amg": "block AMG"}.get(os.environ.get("ASPECT_STOKES", ""), "default solver")   # ASPECT 'Stokes solver type': default (= block GMG here) or block AMG (PARAM_AUDIT 12.12)
SMOKE = os.environ.get("ASPECT_SMOKE") == "1"
STEPS = int(os.environ.get("ASPECT_STEPS", "5"))
DELIVERY = os.environ.get("DELIVERY", "earth_standin")
TAG = f"aspect_global_l{LAT_REF}_top{TOP_DZ_KM:g}km" + ("_amg" if "AMG" in STOKES else "") + ("_smoke" if SMOKE else "")
R_CMB, R_TOP = 3481000.0, 6371000.0       # PREM core-mantle boundary and surface (cookbook steinberger)
T_TOP, T_CMB = 273.0, 3773.0              # cookbook steinberger
T_ADIABAT = 1613.0                        # cookbook steinberger: adiabatic surface temperature
BL_AGE_YR = 1e8                           # cookbook steinberger: initial boundary-layer age
H_MANTLE = 3.2e-12                        # W/kg, mantle radiogenic heating ~13 TW / 4.0e24 kg (PARAM_AUDIT 12.12)
CHECKPOINT_S = 1800                       # technical: at most 30 min lost when a segment is cut (as aspect_brune)
DT_OUT_YR = 5e6                           # keep dynamic topography every 5 Myr (delivery snapshot spacing)
VIZ_YR = 5e7                              # technical: a picture every 50 Myr for checking
os.makedirs("results", exist_ok=True)
R_B = R_TOP - TOP_DEPTH_KM * 1e3
R_LIST = [(R_CMB + R_B) / 2, R_B]   # coarse radial splits; refinement halves each layer GLOBAL_REF times
res = {"stokes": STOKES, "lat_ref": LAT_REF, "top_dz_km": TOP_DZ_KM, "layers": 3 * 2 ** GLOBAL_REF, "smoke": SMOKE, "delivery": DELIVERY}


def run(cmd, cwd="/tmp", timeout=None):
    t = time.time()
    print(f"$ {cmd[:150]}", flush=True)
    try:
        r = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")), "timeout"
    print(out[-3000:], f"\n[exit {code}, {time.time() - t:.0f} s]", flush=True)
    return code, out, time.time() - t


def write_velocity_files():
    z = np.load(f"results/aspect_global_inputs_{DELIVERY}.npz")
    u = float(z["unit_m_per_yr"])            # m/yr
    lon, col = np.radians(z["lon_deg"]), np.radians(z["colat_deg"])
    LO, CO = np.meshgrid(lon, col)
    os.makedirs(f"{D}/vel", exist_ok=True)
    n = len(z["times_ma"])
    for j in range(n):                       # file number = age / 5 Myr: 0 today, n-1 at the start
        k = int(round(z["times_ma"][j] / 5.0))
        a = np.column_stack([LO.ravel(), CO.ravel(), np.zeros(LO.size), z["v_east"][j].ravel() * u, z["v_south"][j].ravel() * u])
        with open(f"{D}/vel/shell_3d_top.{k}.txt", "w") as f:
            f.write(f"# POINTS: {len(lon)} {len(col)}\n# Columns: longitude colatitude velocity_r velocity_phi velocity_theta\n")
            np.savetxt(f, a, fmt="%.6g")
    return float(z["times_ma"][0]), n


def prm(start_ma, first_file):
    end = f"  set End step = {STEPS}\n" if SMOKE else ""   # End step belongs to Termination criteria (end_step.cc)
    term = "end step" if SMOKE else "end time, wall time"
    return f"""
set Dimension = 3
set Use years in output instead of seconds = true
set Start time = 0
set End time = {start_ma * 1e6:g}
set Output directory = {OUT}
set Adiabatic surface temperature = {T_ADIABAT}
set Nonlinear solver scheme = single Advection, single Stokes
set Resume computation = auto
subsection Termination criteria
  set Termination criteria = {term}
{end}  set Wall time = {WALL_H:g}
  set Checkpoint on termination = true
end
subsection Checkpointing
  set Time between checkpoint = {CHECKPOINT_S}
end
subsection Geometry model
  set Model name = spherical shell
  subsection Spherical shell
    set Inner radius = {R_CMB:.0f}
    set Outer radius = {R_TOP:.0f}
    set Custom mesh subdivision = list of radial values
    set List of radial values = {', '.join(f'{r:.0f}' for r in R_LIST)}
    set Initial lateral refinement = {LAT_REF - GLOBAL_REF}
  end
end
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = top: ascii data
  set Tangential velocity boundary indicators = bottom
  subsection Ascii data model
    set Data directory = {D}/vel/
    set Data file name = shell_3d_%s.%d.txt
    set Data file time step = 5e6
    set First data file number = {first_file}
    set Decreasing file order = true
    set Use spherical unit vectors = true
  end
end
subsection Gravity model
  set Model name = ascii data
end
subsection Boundary temperature model
  set Fixed temperature boundary indicators = top, bottom
  set List of model names = spherical constant
  subsection Spherical constant
    set Inner temperature = {T_CMB}
    set Outer temperature = {T_TOP}
  end
end
subsection Initial temperature model
  set List of model names = adiabatic
  subsection Adiabatic
    set Age top boundary layer = {BL_AGE_YR:g}
    set Age bottom boundary layer = {BL_AGE_YR:g}
  end
end
subsection Material model
  set Model name = Steinberger
  subsection Steinberger model
    set Data directory = $ASPECT_SOURCE_DIR/data/material-model/steinberger/
    set Lateral viscosity file name = temp-viscosity-prefactor.txt
    set Material file names = pyr-ringwood88.txt
    set Radial viscosity file name = radial-visc.txt
    set Maximum lateral viscosity variation = 1e3
    set Maximum viscosity = 5e23
    set Minimum viscosity = 1e20
    set Use lateral average temperature for viscosity = false
    set Latent heat = false
  end
end
subsection Heating model
  set List of model names = adiabatic heating, shear heating, constant heating
  subsection Constant heating
    set Radiogenic heating rate = {H_MANTLE:g}
  end
end
subsection Formulation
  set Mass conservation = projected density field
  set Temperature equation = real density
end
subsection Compositional fields
  set Number of fields = 1
  set Names of fields = density_field
  set Types of fields = density
  set Compositional field methods = prescribed field
end
subsection Mesh refinement
  set Initial global refinement = {GLOBAL_REF}
  set Initial adaptive refinement = 0
  set Time steps between mesh refinement = 0
end
subsection Solver parameters
  subsection Stokes solver parameters
    set Stokes solver type = {STOKES}
    set GMRES solver restart length = 200
    set Number of cheap Stokes solver steps = 500
  end
  subsection Matrix Free
    set Output details = true
  end
end
subsection Postprocess
  set List of postprocessors = dynamic topography, velocity statistics, temperature statistics, heat flux statistics, visualization
  subsection Dynamic topography
    set Density above = 0
    set Output bottom = false
  end
  subsection Visualization
    set List of output variables = material properties, nonadiabatic temperature
    set Output format = vtu
    set Time between graphical output = {VIZ_YR:g}
    subsection Material properties
      set List of material properties = density, viscosity
    end
  end
end
"""


t0 = time.time()
start_ma, nfiles = write_velocity_files()
res.update(start_ma=start_ma, velocity_files=nfiles, inputs_s=round(time.time() - t0))
resume = os.path.exists("restart.zip")
os.makedirs(OUT, exist_ok=True)
if resume:
    zipfile.ZipFile("restart.zip").extractall(OUT)
open(f"{D}/global.prm", "w").write(prm(start_ma, int(round(start_ma / 5.0))))
if os.environ.get("ASPECT_INPUTS_ONLY") == "1":            # local check of the inputs, no ASPECT
    raise SystemExit(json.dumps(res))
run("lscpu | grep -E '^CPU\\(s\\)|Model name'; free -g")
run("sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libdeal.ii-dev cmake "
    "ninja-build 2>&1 | tail -3", timeout=1800)
run(f"git clone -q --depth 1 --branch v3.0.0 https://github.com/geodynamics/aspect.git {A}", timeout=900)
run(f"cmake -S {A} -B {B} -G Ninja -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3")
_, _, res["build_s"] = run(f"ninja -C {B} -j 4 2>&1 | tail -3")
EXE = f"{B}/aspect-release" if os.path.exists(f"{B}/aspect-release") else f"{B}/aspect"
mem = subprocess.Popen(["bash", "-c", "while sleep 10; do free -m | awk '/Mem:/{print $3}'; done"], stdout=open(f"{D}/mem_used_mb.txt", "w"))
code, _, s = run(f"export OMP_NUM_THREADS=1 ASPECT_SOURCE_DIR={A}; $(ls /usr/bin/mpirun.openmpi 2>/dev/null || echo mpirun) "
                 f"--use-hwthread-cpus -np 4 {EXE} global.prm >> out.txt 2>&1; e=$?; tail -25 out.txt; exit $e", cwd=D,
                 timeout=int(WALL_H * 3600 + 1200))
mem.terminate()
log = open(f"{D}/out.txt").read()
shutil.copy(f"{D}/out.txt", f"results/{TAG}_out.txt")
shutil.copy(f"{D}/global.prm", f"results/{TAG}.prm")
mu = [int(x) for x in open(f"{D}/mem_used_mb.txt").read().split() if x.isdigit()]
res.update(mem_peak_used_mb=max(mu) if mu else None, mem_before_mb=mu[0] if mu else None,
           error_lines=[l for l in log.splitlines() if re.search(r"Line <\d+>|error|Error|Exception", l)][:20])
json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
steps = re.findall(r"\*\*\* Timestep (\d+):\s+t=([\d.e+-]+) years, dt=([\d.e+-]+) years", log)
cells = re.findall(r"Number of active cells: ([\d,]+)", log)
dofs = re.findall(r"Number of degrees of freedom: ([\d,]+)", log)
res.update(exit=str(code), run_s=round(s), steps=len(steps), cells=cells[-1] if cells else None, dofs=dofs[-1] if dofs else None,
           last_model_yr=float(steps[-1][1]) if steps else None, dt_yr=[float(x[2]) for x in steps[-5:]],
           s_per_step=round(s / max(len(steps), 1), 1))
if len(steps) > 2:   # rough: wall time per step x steps needed at the recent time step (setup time included)
    res["est_total_h"] = round(s / len(steps) * start_ma * 1e6 / float(np.median([float(x[2]) for x in steps[1:]])) / 3600, 1)
# keep the dynamic topography nearest each 5 Myr mark (and the last step)
tt = {int(k): float(t) for k, t, _ in steps}
keep = ({max(tt, key=lambda k: -abs(tt[k] - m)) for m in np.arange(0, max(tt.values()) + 1, DT_OUT_YR)} | {max(tt)}) if tt else set()
with zipfile.ZipFile(f"results/{TAG}_dyntopo.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for k in sorted(keep):
        f = f"{OUT}/dynamic_topography_top.{k:05d}"
        if os.path.exists(f):
            z.write(f, f"dynamic_topography_top.{k:05d}_t{tt[k] / 1e6:.2f}Myr")
shutil.copy(f"{D}/out.txt", f"results/{TAG}_out.txt")
for f in ("statistics", "log.txt"):
    if os.path.exists(f"{OUT}/{f}"):
        shutil.copy(f"{OUT}/{f}", f"results/{TAG}_{f}")
with zipfile.ZipFile(f"results/{TAG}_restart.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/restart*") + [f"{OUT}/statistics", f"{OUT}/log.txt"]:
        if os.path.isfile(f):
            z.write(f, os.path.basename(f))
with zipfile.ZipFile(f"results/{TAG}_viz.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/solution/*") + glob.glob(f"{OUT}/solution.pvd"):
        z.write(f, os.path.relpath(f, OUT))
json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
print(json.dumps(res, indent=1))
