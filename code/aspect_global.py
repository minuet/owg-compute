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
(restart.zip resumes a run in the next segment), timing. Smoke (ASPECT_SMOKE=1): two pieces of ASPECT_STEPS steps, the
second resumed from the checkpoint of the first (tests the resume as aspect_si2d.py does).
Segments (450 Myr does not fit one job): ASPECT stops at its wall time (set from ASPECT_JOB_H minus the time already
spent and the packing margin) and checkpoints; every checkpoint is packed into results/ while ASPECT runs (a machine
stopped without warning keeps it). The next segment resumes from restart.zip in the working folder or from
ASPECT_RESTART_URL (a URL, or input:NAME.zip for a checkpoint mounted as a Kaggle dataset); cloud/github/chain.py and cloud/kaggle_chain.py submit it until the end time.
Mesh: coarse shell of 6 x 4^(LAT_REF - GLOBAL_REF) surface cells and three radial layers (the top TOP_DZ_KM x
2^GLOBAL_REF, two equal ones below; ASPECT 3.0.0 checks the 2nd list entry against the inner radius,
spherical_shell.cc:994, so a one-entry list aborts - run 46338934638), then GLOBAL_REF global refinements: the geometric
multigrid Stokes solver needs that level hierarchy (a mesh extruded at full resolution has 1 level and the solver stalled,
run 46291941427), and its coarsest level is only smoothed, not solved (stokes_matrix_free.cc:1758, 1820), so it must be
small (1536 coarse cells: 300-500 iterations per solve, E-1129-D15 smoke 5). Result: TOP_DZ_KM layers in the top
(lithosphere, mantle/diag/boundary_layer_resolution.py), 2 x 2^GLOBAL_REF equal layers below, ~290 km laterally.
Env: ASPECT_NP (4, MPI processes), ASPECT_LAT_REF (5), ASPECT_TOP_DZ_KM (50), ASPECT_JOB_H (5.6, hours this script may
take), ASPECT_STOKES (unset = default solver | amg = block AMG), ASPECT_SMOKE, ASPECT_STEPS (steps per smoke piece, 5),
ASPECT_CFL (1), ASPECT_TOL (1e-8), ASPECT_CHEAP (1000), ASPECT_EXPENSIVE (1000; 0 on 16 GB machines), ASPECT_END_MYR (model time to stop at, default the start
age), ASPECT_RESTART_URL, ASPECT_FREESLIP, DELIVERY.
Free-slip mode (ASPECT_FREESLIP=1, needs a checkpoint): the dynamic topography of the prescribed-velocity run contains the
surface stress that enforces the plate velocities (E-1129-D15 test 2: RMS ~14 km), so it is recomputed as in forward models
with imposed plate motions: resume the checkpoint, make the top free-slip, keep the temperature (no advection) and solve
the Stokes problem once. Rigid rotation is removed (free slip on both surfaces; ASPECT cookbook steinberger). ASPECT
extrapolates the temperature to the new step with the step size stored in the checkpoint (helper_functions.cc
initialize_current_linearization_point; the step size is set at the end of the previous step, core.cc), so the build of
this mode switches that extrapolation off and the solve uses the stored temperature (PARAM_AUDIT 12.12, E-1129-D15).
Usage (cloud): python aspect_global.py
"""
import glob, json, os, re, shutil, signal, subprocess, sys, threading, time, zipfile
import numpy as np

A = "/tmp/aspect"; B = "/tmp/aspect-build"; D = os.environ.get("ASPECT_DIR", "/tmp/run"); OUT = f"{D}/output"
LAT_REF = int(os.environ.get("ASPECT_LAT_REF", "5"))      # 6144 surface cells, ~290 km (as the speed test; PARAM_AUDIT 12.12)
TOP_DZ_KM = float(os.environ.get("ASPECT_TOP_DZ_KM", "50"))  # layer thickness in the lithosphere (PARAM_AUDIT 12.12)
GLOBAL_REF = int(os.environ.get("ASPECT_GLOBAL_REF", "3"))   # global refinements -> 4 multigrid levels, 288 coarse cells; 4 with TOP_DZ_KM 25 halves every layer at the same lateral cells (resolution test E-1205-M1; PARAM_AUDIT 12.12)
TOP_DEPTH_KM = TOP_DZ_KM * 2 ** GLOBAL_REF   # 400 km: >= thick continental lithosphere ~250 km (PARAM_AUDIT 12.12)
T_SCRIPT = time.time()
JOB_H = float(os.environ.get("ASPECT_JOB_H", "5.6"))   # technical: GitHub tool step 340 min = 5.67 h; Kaggle 11.5 (PARAM_AUDIT 12.12, segments)
KILL_GRACE_S = 1200                       # technical: hard stop this long after the wall time: one step (Kaggle ~12 min) + checkpoint (PARAM_AUDIT 12.12)
PACK_MARGIN_S = 600                       # technical: final packing (restart ~220 MB) and upload after ASPECT (PARAM_AUDIT 12.12)
CFL = float(os.environ.get("ASPECT_CFL", "1"))   # ASPECT default (parameters.cc:135); larger only after the comparison test (PARAM_AUDIT 12.12)
TOL = float(os.environ.get("ASPECT_TOL", "1e-8"))   # E-1211-M1 suppl. 15: 1e-7 (ASPECT default, parameters.cc:464) let T overshoot; free-slip solve 1e-5, its residual floor is 2.1e-6 (PARAM_AUDIT 12.12)
CHEAP = int(os.environ.get("ASPECT_CHEAP", "1000"))   # ASPECT default (parameters.cc:488); fewer only for a solver-history test (PARAM_AUDIT 12.12)
EXPENSIVE = int(os.environ.get("ASPECT_EXPENSIVE", "1000"))   # ASPECT default; 0 = fail cleanly instead of the 18 GB fallback on a 16 GB machine (PARAM_AUDIT 12.12)
NET_TIMEOUT_S = 900                       # technical: give up and retry a hung apt-get or git clone (as aspect_si2d.py, PARAM_AUDIT 11.17)
PACK_POLL_S, PACK_SETTLE_S = 30, 20       # technical: as aspect_si2d.py (PARAM_AUDIT 11.17)
ENV_KEYS = ("ASPECT_NP", "ASPECT_LAT_REF", "ASPECT_TOP_DZ_KM", "ASPECT_JOB_H", "ASPECT_STOKES", "ASPECT_CFL", "ASPECT_TOL", "ASPECT_CHEAP", "ASPECT_EXPENSIVE",
            "ASPECT_END_MYR", "ASPECT_RESTART_URL", "ASPECT_FREESLIP", "ASPECT_VIZ_YR", "ASPECT_VIZ_DIAG", "ASPECT_BETA", "ASPECT_AMR", "ASPECT_GLOBAL_REF", "ASPECT_MESH_DEPTHS_KM", "DELIVERY")
STOKES = {"amg": "block AMG"}.get(os.environ.get("ASPECT_STOKES", ""), "default solver")   # ASPECT 'Stokes solver type': default (= block GMG here) or block AMG (PARAM_AUDIT 12.12)
SMOKE = os.environ.get("ASPECT_SMOKE") == "1"
FREESLIP = os.environ.get("ASPECT_FREESLIP") == "1"
STEPS = int(os.environ.get("ASPECT_STEPS", "5"))
NP = int(os.environ.get("ASPECT_NP", "4"))   # MPI processes = physical cores, one per core (PARAM_AUDIT 12.12, Modal run)
DELIVERY = os.environ.get("DELIVERY", "earth_standin")
MESH_DEPTHS_KM = os.environ.get("ASPECT_MESH_DEPTHS_KM", "")   # e.g. "400,1200,2045": coarse radial boundaries (km depth), each coarse layer refined GLOBAL_REF times
TAG = f"aspect_global_l{LAT_REF}_top{TOP_DZ_KM:g}km" + ("_r" + MESH_DEPTHS_KM.replace(",", "-") if MESH_DEPTHS_KM else "") + ("_amg" if "AMG" in STOKES else "") + ("_smoke" if SMOKE else "") + ("_freeslip" if FREESLIP else "")
R_CMB, R_TOP = 3481000.0, 6371000.0       # PREM core-mantle boundary and surface (cookbook steinberger)
T_TOP, T_CMB = 273.0, 3773.0              # cookbook steinberger
T_ADIABAT = 1613.0                        # cookbook steinberger: adiabatic surface temperature
BL_AGE_YR = 1e8                           # cookbook steinberger: initial boundary-layer age
H_MANTLE = 3.2e-12                        # W/kg, mantle radiogenic heating ~13 TW / 4.0e24 kg (PARAM_AUDIT 12.12)
SH_COHESION = 2e7                         # Pa, stress cap for shear heating only (ASPECT default; prescribed plates, PARAM_AUDIT 12.12)
CHECKPOINT_S = 1800                       # technical: at most 30 min lost when a segment is cut (as aspect_brune)
DT_OUT_YR = 5e6                           # keep dynamic topography every 5 Myr (delivery snapshot spacing)
VIZ_YR = float(os.environ.get("ASPECT_VIZ_YR", "5e7"))   # technical: a picture every 50 Myr for checking; diagnosis runs set less (PARAM_AUDIT 12.12)
BETA = float(os.environ.get("ASPECT_BETA", "0.078"))   # entropy-viscosity beta: ASPECT's 3-D value (default 0.052 is the 2-D one; parameters.cc, E-1203-03, PARAM_AUDIT 12.12)
VIZ_DIAG = os.environ.get("ASPECT_VIZ_DIAG") == "1"   # diagnosis: heating terms, strain rate, alpha and cp in the pictures, reduced to one row per cell (E-1203-03)
AMR = int(os.environ.get("ASPECT_AMR", "0"))   # adaptive refinement levels above GLOBAL_REF, by the temperature criterion (E-1204-03, PARAM_AUDIT 12.12)
AMR_EVERY, AMR_REFINE, AMR_COARSEN = 5, 0.95, 0.05   # ASPECT cookbook steinberger (steps between refinements, error fractions; PARAM_AUDIT 12.12)
os.makedirs("results", exist_ok=True)
R_B = R_TOP - TOP_DEPTH_KM * 1e3
R_LIST = [(R_CMB + R_B) / 2, R_B]   # coarse radial splits; refinement halves each layer GLOBAL_REF times
if MESH_DEPTHS_KM:   # graded-mesh test (E-1205-M1 result 5, PARAM_AUDIT 12.12): coarse boundaries at these depths instead
    R_LIST = sorted(R_TOP - float(d) * 1e3 for d in MESH_DEPTHS_KM.split(","))
res = {"script": "aspect_global.py", "stokes": STOKES, "lat_ref": LAT_REF, "top_dz_km": TOP_DZ_KM, "layers": (len(R_LIST) + 1) * 2 ** GLOBAL_REF,
       "smoke": SMOKE, "freeslip": FREESLIP, "amr": AMR, "delivery": DELIVERY, "cfl": CFL, "expensive": EXPENSIVE,
       "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ}}


def run(cmd, cwd="/tmp", timeout=None):
    t = time.time()
    print(f"$ {cmd[:150]}", flush=True)
    p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        out, code = p.communicate(timeout=timeout)[0], p.returncode
    except subprocess.TimeoutExpired:      # kill the whole session: mpirun's ranks keep the pipe open (as aspect_si2d.py)
        os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(["pkill", "-9", "-s", str(p.pid)])
        out, code = p.communicate()[0], "timeout"
    print(out[-3000:], f"\n[exit {code}, {time.time() - t:.0f} s]", flush=True)
    return code, out, time.time() - t


def pack_restart():
    """The latest checkpoint into results/, written whole and then renamed, so a kill never leaves half a zip."""
    t = time.time()
    with zipfile.ZipFile(f"results/{TAG}_restart.zip.part", "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f"{OUT}/restart*") + [f"{OUT}/statistics", f"{OUT}/log.txt"]:
            if os.path.isfile(f):
                z.write(f, os.path.basename(f))
    os.replace(f"results/{TAG}_restart.zip.part", f"results/{TAG}_restart.zip")
    return time.time() - t


def pack_each_checkpoint(stop):
    """Pack every new checkpoint while ASPECT runs (Kaggle and Modal stop machines without warning)."""
    seen = None
    while not stop.wait(PACK_POLL_S):
        m = max((os.path.getmtime(f) for f in glob.glob(f"{OUT}/restart*")), default=None)
        if m is not None and m != seen and time.time() - m > PACK_SETTLE_S:
            print(f"checkpoint packed in {pack_restart():.1f} s", flush=True)
            seen = m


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


def prm(first_file, end_yr, wall_h, end_step):
    end = f"  set End step = {end_step}\n" if end_step else ""   # End step belongs to Termination criteria (end_step.cc); absolute step number
    term = "end time, wall time" + (", end step" if end_step else "")
    return f"""
set Dimension = 3
set Use years in output instead of seconds = true
set Start time = 0
set End time = {end_yr:g}
set Output directory = {OUT}
set Adiabatic surface temperature = {T_ADIABAT}
set Nonlinear solver scheme = {"no Advection, single Stokes" if FREESLIP else "single Advection, single Stokes"}
set Resume computation = auto
set CFL number = {CFL:g}
subsection Termination criteria
  set Termination criteria = {term}
{end}  set Wall time = {wall_h:.4f}
  set Checkpoint on termination = {"false" if FREESLIP else "true"}
end
subsection Checkpointing
  set Time between checkpoint = {CHECKPOINT_S}
end
subsection Discretization
  subsection Stabilization parameters
    set beta = {BETA:g}
  end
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
{"subsection Nullspace removal" + chr(10) + "  set Remove nullspace = net rotation" + chr(10) + "end" if FREESLIP else ""}
subsection Boundary velocity model
{"  set Tangential velocity boundary indicators = top, bottom" if FREESLIP else
   "  set Prescribed velocity boundary indicators = top: ascii data" + chr(10) + "  set Tangential velocity boundary indicators = bottom"}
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
  subsection Shear heating
    set Limit stress contribution to shear heating = true
    set Cohesion for maximum shear stress = {SH_COHESION:g}
    set Friction angle for maximum shear stress = 0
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
  set Initial adaptive refinement = {AMR}
  set Time steps between mesh refinement = {AMR_EVERY if AMR else 0}
{f"""  set Minimum refinement level = {GLOBAL_REF}
  set Refinement fraction = {AMR_REFINE}
  set Coarsening fraction = {AMR_COARSEN}
  set Strategy = temperature
""" if AMR else ""}end
subsection Solver parameters
  subsection Stokes solver parameters
    set Stokes solver type = {STOKES}
    set GMRES solver restart length = 200
    set Number of cheap Stokes solver steps = {CHEAP}
    set Linear solver tolerance = {TOL:g}
    set Maximum number of expensive Stokes solver steps = {EXPENSIVE}
  end
  subsection Matrix Free
    set Output details = true
  end
end
subsection Postprocess
  set List of postprocessors = dynamic topography, velocity statistics, temperature statistics, heat flux statistics, visualization, heating statistics
  subsection Dynamic topography
    set Density above = 0
    set Output bottom = false
  end
  subsection Visualization
    set List of output variables = material properties, nonadiabatic temperature{", heating, strain rate" if VIZ_DIAG else ""}
    set Output format = vtu
    set Time between graphical output = {VIZ_YR:g}
    subsection Material properties
      set List of material properties = density, viscosity{", thermal expansivity, specific heat" if VIZ_DIAG else ""}
    end
  end
end
"""


t0 = time.time()
start_ma, nfiles = write_velocity_files()
END_YR = float(os.environ.get("ASPECT_END_MYR", start_ma)) * 1e6   # model years since the start (default: up to today)
res.update(start_ma=start_ma, end_myr=END_YR / 1e6, velocity_files=nfiles, inputs_s=round(time.time() - t0))
os.makedirs(OUT, exist_ok=True)
RESTART = "restart.zip"
if os.environ.get("ASPECT_RESTART_URL", "").startswith("input:") and not os.path.exists(RESTART):
    # checkpoint mounted as a Kaggle dataset ("input:NAME.zip"); Kaggle may have unpacked the zip, then re-zip the folder
    hit = glob.glob(f"/kaggle/input/**/{os.environ['ASPECT_RESTART_URL'][6:]}", recursive=True)
    if hit and os.path.isfile(hit[0]):
        shutil.copy(hit[0], RESTART)
    else:
        mesh = glob.glob("/kaggle/input/**/restart.mesh", recursive=True)
        if mesh:
            shutil.make_archive(RESTART[:-4], "zip", os.path.dirname(mesh[0]))
elif os.environ.get("ASPECT_RESTART_URL") and not os.path.exists(RESTART):
    run(f"curl -sSfL --retry 3 -m {NET_TIMEOUT_S} -o {RESTART} {os.environ['ASPECT_RESTART_URL']}", cwd=os.getcwd())
resume = os.path.exists(RESTART) and zipfile.is_zipfile(RESTART) and "restart.mesh" in zipfile.ZipFile(RESTART).namelist()   # a zip packed before the first checkpoint holds only logs
if resume:
    zipfile.ZipFile(RESTART).extractall(OUT)
    res["resumed_from"] = sorted(os.listdir(OUT))
FIRST_FILE = int(round(start_ma / 5.0))
PIECES = [STEPS, 2 * STEPS] if SMOKE else [0]          # smoke: End step (absolute) of each piece; 0 = no step limit
if FREESLIP:                                            # one step after the stored one
    if not resume:
        raise SystemExit("ASPECT_FREESLIP needs a checkpoint (ASPECT_RESTART_URL or restart.zip)")
    n = re.findall(r"\*\*\* Timestep (\d+):", open(f"{OUT}/log.txt").read())
    res["freeslip_from_step"] = int(n[-1])
    PIECES = [int(n[-1]) + 1]
if resume and SMOKE:
    PIECES = []                                         # a smoke never continues a checkpoint
if os.environ.get("ASPECT_INPUTS_ONLY") == "1":            # local check of the inputs, no ASPECT
    open(f"{D}/global.prm", "w").write(prm(FIRST_FILE, END_YR, JOB_H, PIECES[0] if PIECES else 0))
    raise SystemExit(json.dumps(res))
run("lscpu | grep -E '^CPU\\(s\\)|Model name'; free -g")
SUDO = "sudo " if os.geteuid() != 0 else ""             # GitHub runs as a user, Kaggle and Modal as root without sudo
run(f"set -o pipefail; for i in 1 2; do {SUDO}timeout -k 30 {NET_TIMEOUT_S} apt-get update -qq && {SUDO}DEBIAN_FRONTEND=noninteractive "
    f"timeout -k 30 {NET_TIMEOUT_S} apt-get install -y -qq libdeal.ii-dev cmake ninja-build 2>&1 | tail -3 && break; done")
run(f"timeout -k 30 {NET_TIMEOUT_S} git clone -q --depth 1 --branch v3.0.0 https://github.com/geodynamics/aspect.git {A}")
if FREESLIP:                     # no extrapolation of the stored temperature (see the docstring)
    f = f"{A}/source/simulator/helper_functions.cc"; src = open(f).read()
    i = src.find("Simulator<dim>::initialize_current_linearization_point ()")
    j = src.find("if (timestep_number > 1)", i)
    if i < 0 or not 0 < j - i < 600:     # the test must sit inside that short function
        raise SystemExit("free-slip patch: extrapolation test not found in helper_functions.cc")
    open(f, "w").write(src[:j] + "if (false)" + src[j + len("if (timestep_number > 1)"):])
    res["freeslip_patch"] = "no extrapolation"
run(f"cmake -S {A} -B {B} -G Ninja -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3")
BUILD_J = min(NP, os.cpu_count())                      # compile jobs: no more than the machine's threads (np112chk: -j 112 on 4 cores ran out of memory, 4.2 h)
_, _, res["build_s"] = run(f"ninja -C {B} -j {BUILD_J} 2>&1 | tail -3")
EXE = f"{B}/aspect-release" if os.path.exists(f"{B}/aspect-release") else f"{B}/aspect"
if not os.path.exists(EXE):                             # ninja's exit is hidden by the pipe to tail
    json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
    raise SystemExit("ASPECT build failed (see the ninja lines above)")
mem = subprocess.Popen(["bash", "-c", "while sleep 10; do free -m | awk '/Mem:/{print $3}'; done"], stdout=open(f"{D}/mem_used_mb.txt", "w"))
# Live copy of the key log lines and memory into the job log (runner.py's stdout, the GitHub log): when the machine dies
# (smokes 5b and 6, exit 143, rescue/upload steps skipped) nothing else survives. step_times.txt: wall clock of each step.
live = subprocess.Popen(["bash", "-c", f"(tail -n +1 -F {D}/out.txt 2>/dev/null | grep --line-buffered -E "
                         f"'Timestep|Solving Stokes|Stokes solver:|GMG|Viscosity range|max velocity' | while IFS= read -r l; do "
                         f"echo \"$(date +%s) $l\"; case \"$l\" in *Timestep*) echo \"$(date +%s) $l\" >> {D}/step_times.txt;; esac; done) & "
                         f"while sleep 60; do echo \"mem_used_mb $(free -m | awk '/Mem:/{{print $3}}')\"; done"],
                        stdout=open(f"/proc/{os.getppid()}/fd/1", "w") if os.path.exists(f"/proc/{os.getppid()}/fd/1") else None,
                        start_new_session=True)
res["pieces"] = []
json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)   # read by cloud/github/rescue.py if the job is cut
packer = threading.Event()
packer_t = threading.Thread(target=pack_each_checkpoint, args=(packer,), daemon=True)
if not FREESLIP:                 # the free-slip solve writes no checkpoint
    packer_t.start()
log, steps = "", []
for end_step in PIECES:
    wall_h = (JOB_H * 3600 - (time.time() - T_SCRIPT) - KILL_GRACE_S - PACK_MARGIN_S) / 3600
    if wall_h < 0.1:                                     # technical: less than 6 min left is not worth a start
        res["pieces"].append({"exit": "no time", "wall_h": round(wall_h, 3)})
        break
    open(f"{D}/global.prm", "w").write(prm(FIRST_FILE, END_YR, wall_h, end_step))
    open(f"{D}/step_times.txt", "a").write(f"{int(time.time())} PIECE\n")
    n_mem = len(open(f"{D}/mem_used_mb.txt").read().split())
    code, _, s = run(f"export OMP_NUM_THREADS=1 ASPECT_SOURCE_DIR={A} OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; "
                     f"$(ls /usr/bin/mpirun.openmpi 2>/dev/null || echo mpirun) --use-hwthread-cpus --bind-to none -np {NP} {EXE} "
                     f"global.prm >> out.txt 2>&1; e=$?; tail -25 out.txt; exit $e", cwd=D, timeout=int(wall_h * 3600 + KILL_GRACE_S))
    log = open(f"{D}/out.txt").read()
    steps = re.findall(r"\*\*\* Timestep (\d+):\s+t=([\d.e+-]+) years, dt=([\d.e+-]+) years", log)
    res["pieces"].append({"exit": str(code), "run_s": round(s), "wall_h": round(wall_h, 3),
                          "last_step": int(steps[-1][0]) if steps else None, "model_yr": float(steps[-1][1]) if steps else None,
                          "mem_peak_mb": max([int(x) for x in open(f"{D}/mem_used_mb.txt").read().split()[n_mem:] if x.isdigit()], default=None)})
    json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
    if str(code) != "0":
        break
packer.set()
if not FREESLIP:
    packer_t.join()                  # a packing in progress finishes first
mem.terminate()
os.killpg(live.pid, 15)
shutil.copy(f"{D}/global.prm", f"results/{TAG}.prm")
mu = [int(x) for x in open(f"{D}/mem_used_mb.txt").read().split() if x.isdigit()]
# wall clock per step from step_times.txt, within each piece; step 0 (first solve from scratch) left out, the last step
# of a piece has no end mark
st = [l.split(None, 1) for l in open(f"{D}/step_times.txt").read().splitlines()] if os.path.exists(f"{D}/step_times.txt") else []
gaps = [int(b[0]) - int(a[0]) for a, b in zip(st, st[1:]) if "PIECE" not in (a[1], b[1]) and not re.search(r"Timestep 0:", a[1])]
cells = re.findall(r"Number of active cells: ([\d,]+)", log)
dofs = re.findall(r"Number of degrees of freedom: ([\d,]+)", log)
res.update(mem_peak_used_mb=max(mu) if mu else None, mem_before_mb=mu[0] if mu else None,
           error_lines=[l for l in log.splitlines() if re.search(r"Line <\d+>|error|Error|Exception", l)][:20],
           steps=len(steps), cells=cells[-1] if cells else None, dofs=dofs[-1] if dofs else None,
           last_model_yr=float(steps[-1][1]) if steps else None, dt_yr=[float(x[2]) for x in steps[-5:]],
           step_s=gaps, step_s_median=float(np.median(gaps)) if gaps else None)
if gaps and len(steps) > 2:   # rough: median wall time per step x steps left at the recent time step
    res["est_left_h"] = round(np.median(gaps) * (END_YR - float(steps[-1][1])) / float(np.median([float(x[2]) for x in steps[1:]])) / 3600, 1)
json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
# keep the dynamic topography nearest each 5 Myr mark (and the last step)
tt = {int(k): float(t) for k, t, _ in steps}
keep = ({max(tt, key=lambda k: -abs(tt[k] - m)) for m in np.arange(0, max(tt.values()) + 1, DT_OUT_YR)} | {max(tt)}) if tt else set()
with zipfile.ZipFile(f"results/{TAG}_dyntopo.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for k in sorted(keep):
        f = f"{OUT}/dynamic_topography_top.{k:05d}"
        if os.path.exists(f):
            z.write(f, f"dynamic_topography_top.{k:05d}_t{tt[k] / 1e6:.2f}Myr")
shutil.copy(f"{D}/out.txt", f"results/{TAG}_out.txt")
for f in ("statistics", "log.txt", "solver_history.txt"):
    if os.path.exists(f"{OUT}/{f}"):
        shutil.copy(f"{OUT}/{f}", f"results/{TAG}_{f}")
if os.path.exists(f"{D}/step_times.txt"):
    shutil.copy(f"{D}/step_times.txt", f"results/{TAG}_step_times.txt")
if not FREESLIP:
    pack_restart()
if VIZ_DIAG:                     # raw pictures are too big to bring home: one row per cell instead (mantle/diag/global_viz_reduce.py, packed beside this script)
    pv = sorted(glob.glob(f"{OUT}/solution/solution-*.pvtu"))
    if pv:
        run(f"{sys.executable} -I {os.path.abspath('global_viz_reduce.py')} {os.path.abspath(f'results/{TAG}_vizcells.npz')} " + " ".join(pv))
    for f in glob.glob(f"{OUT}/solution/*"):
        os.remove(f)
with zipfile.ZipFile(f"results/{TAG}_viz.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT}/solution/*") + glob.glob(f"{OUT}/solution.pvd"):
        z.write(f, os.path.relpath(f, OUT))
print(json.dumps(res, indent=1))
