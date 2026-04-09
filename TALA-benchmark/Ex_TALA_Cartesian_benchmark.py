# %% [markdown]
# # King / Blankenbach Benchmark Case 1
#
# ## Isoviscous thermal convection with TALA formulation.
#
# Two-dimensional, compressible, bottom heated, steady isoviscous thermal convection in a 1 x 1 box, see case 1 of [King et al. (2009)](https://doi.org/10.1111/j.1365-246X.2009.04413.x) / [Blankenbach et al. (1989) benchmark](https://academic.oup.com/gji/article/98/1/23/622167).
#
# Keywords: Truncated Anelastic Liquid Approximation, TALA, Convection
#

# %%
import sys
import petsc4py
petsc4py.init(sys.argv)
from mpi4py import MPI

import underworld3 as uw
from underworld3.systems import Stokes
from underworld3 import function
from underworld3.utilities import mem_footprint

import os
import numpy as np
import sympy
from sympy.vector import gradient, divergence, dot
import pickle
comm = MPI.COMM_WORLD

params = uw.Params(
    uw_idx=0,                           # run index
    uw_order=1,                         # advection-diffusion solver order (1=stable, 2=higher order)
    uw_Ra=1e4,                          # Rayleigh number
    uw_res=16,                          # mesh resolution (cells per side)
    uw_nsteps=5,                        # maximum number of time steps
    uw_outdir="/scratch/el06/jg0883",   # parent output directory
    uw_elem_type="P",                   # mesh element type: "P" = simplex, "Q" = quad
    uw_Vdeg=2,                          # velocity element degree
    uw_Pdeg=1,                          # pressure element degree
    uw_Pcont=1,                         # pressure continuity: 1 = continuous, 0 = discontinuous
    uw_Tdeg=3,                          # temperature element degree
)

# Build run-specific subdirectory from params
_run_name = (
    f"TALA_"
    f"{params.uw_elem_type}_"
    f"V{params.uw_Vdeg}P{params.uw_Pdeg}{'c' if params.uw_Pcont else 'd'}_"
    f"T{params.uw_Tdeg}_"
    f"ord{params.uw_order}_"
    f"res{params.uw_res}_"
    f"Ra{params.uw_Ra:.0e}"
)
outdir = os.path.join(params.uw_outdir, _run_name)

# %% [markdown]
# ### Set parameters to use

# %%
Di = 0.5        # dissipation factor
alphaBar = 1.   # set to 1 in King et al.
gammaR = 1.     # Gruneisen parameter
cp = 1          # set to 1 for now
Ts = 0.091      # non-dimensionalized surface temp (273 K / 3000 K as per Davies et al)
rho0 = 1        # non-dimensionalized surface density

k = 1.0         # diffusivity

boxLength = 1.0
boxHeight = 1.0
tempMin   = 0.
tempMax   = 1.

viscosity = 1

tol = 1e-6
epsilon_lr = 1e-8   # criteria for early stopping; relative change of Vrms between iterations
max_its = 1000

# mesh settings derived from params
elem_type = params.uw_elem_type
Tdeg      = params.uw_Tdeg
Vdeg      = params.uw_Vdeg
Pdeg      = params.uw_Pdeg

##########
# parameters needed for saving checkpoints
outfile    = f"TALA_run{params.uw_idx}"
save_every = params.uw_nsteps

if params.uw_idx == 0:
    infile = None
else:
    infile = f"TALA_run{params.uw_idx - 1}"

if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok=True)

# %% [markdown]
# ### Create mesh and variables

# %%
if elem_type == "P":
    meshbox = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0),
        maxCoords=(boxLength, boxHeight),
        cellSize=1.0 / params.uw_res,
        qdegree=max(3, params.uw_Vdeg + 1),
        regular=False
    )
elif elem_type == "Q":
    meshbox = uw.meshing.StructuredQuadBox(
        minCoords=(0.0, 0.0),
        maxCoords=(boxLength, boxHeight),
        elementRes=(params.uw_res, params.uw_res),
        qdegree=max(3, params.uw_Vdeg + 1)
    )

# %% [markdown]
# ## Reference values
# The reference state density and temperature vary with depth z.
# Note: z = 0 is the bottom, z = 1 is the top (opposite to King et al. convention, so we use 1 - z).

# %%
x, z = meshbox.X
rhoBar   = rho0 * sympy.exp(Di * (1 - z) / gammaR)
temp_bar = Ts * (sympy.exp(Di * (1 - z)) - 1)

# %%
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree=Vdeg)
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree=Pdeg, continuous=bool(params.uw_Pcont))
t_soln = uw.discretisation.MeshVariable("T", meshbox, 1, degree=Tdeg)

# additional variable for the gradient
dTdZ = uw.discretisation.MeshVariable(r"\partial T/ \partial \Z",
                                      meshbox,
                                      1,
                                      degree=Tdeg)

# projection object to calculate the gradient along Z
dTdZ_calc = uw.systems.Projection(meshbox, dTdZ)
dTdZ_calc.uw_function = t_soln.sym.diff(z)[0]
dTdZ_calc.smoothing = 1.0e-3
dTdZ_calc.petsc_options.delValue("ksp_monitor")

meshbox.dm.view()

# %% [markdown]
# ### System set-up (Stokes)
# In the Truncated Anelastic Liquid Approximation, the conservation of mass is expressed as:
# \begin{aligned}
# \nabla \cdot (\bar \rho \vec u) = \nabla \cdot \vec u + \frac{1}{\bar \rho} \vec u \nabla \bar \rho = 0.
# \end{aligned}
# While the conservation of momentum is given as:
# \begin{aligned}
# \nabla \cdot [\eta (\nabla \vec u + \nabla \vec u^T - \frac {2}{3}\nabla \cdot \vec u \bold I)] - \nabla p' - Ra \bar \rho \bar g \bar \alpha (T - \bar T)= 0.
# \end{aligned}

# %%
stokes = Stokes(
    meshbox,
    velocityField=v_soln,
    pressureField=p_soln,
)

#stokes.petsc_options["snes_type"] = "ksponly"
stokes.tolerance = tol
#stokes.petsc_options["snes_max_it"] = max_its
#stokes.petsc_options["ksp_max_it"] = max_its
stokes.petsc_options["snes_converged_reason"] = None

stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.viscosity = viscosity
stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
stokes.saddle_preconditioner = 1.0 / viscosity

# Free-slip boundary conditions
stokes.add_dirichlet_bc((sympy.oo, 0.0), "Bottom")
stokes.add_dirichlet_bc((sympy.oo, 0.0), "Top")
stokes.add_dirichlet_bc((0.0, sympy.oo), "Left")
stokes.add_dirichlet_bc((0.0, sympy.oo), "Right")

buoyancy_force = params.uw_Ra * rhoBar * alphaBar * (t_soln.sym[0] - temp_bar)
stokes.bodyforce = sympy.Matrix([0, buoyancy_force])

# TALA compressibility:
# PF0 (continuity equation): add compressibility term via stokes.constraints
stokes.constraints = sympy.Matrix([stokes.div_u + dot(v_soln.fn, gradient(rhoBar)) / rhoBar])
# UF1 (compressible stress correction -2η/3 * div_u * I): use penalty parameter
stokes.penalty = -2/3 * viscosity

# %% [markdown]
# ### System set-up (Advection-Diffusion)
# In the TALA formulation, the conservation of energy in terms of the total temperature, T, is expressed as:
#
# \begin{aligned}
# \frac{DT}{Dt} - \frac{Di \bar \alpha}{\bar c_p}\vec g \cdot \vec u (T + T_s) = \frac {1} {\bar \rho \bar c_p} \nabla \cdot (\bar k \nabla T) + \frac{Di}{Ra} \frac{1}{\bar \rho \bar c_p} \phi
# \end{aligned}

# %%
adv_diff = uw.systems.AdvDiffusionSLCN(
    meshbox,
    u_Field=t_soln,
    V_fn=v_soln,
    order=params.uw_order
)

adv_diff.constitutive_model = uw.constitutive_models.DiffusionModel
adv_diff.constitutive_model.Parameters.diffusivity = k / (rhoBar * cp)
adv_diff.tolerance = tol

# viscous dissipation term (compressible strain rate)
comp_strainrate = stokes.strainrate - (2/3) * divergence(v_soln.fn) * sympy.eye(meshbox.dim)
visc_diss = 2 * viscosity * comp_strainrate.norm()**2

# adiabatic heating term
adiab_heat = (Di * alphaBar / cp) * v_soln.sym[1] * (t_soln.sym[0] + Ts)

adv_diff.f = (Di / params.uw_Ra) * (1 / (rhoBar * cp)) * visc_diss - adiab_heat

adv_diff.theta = 0.5

# Dirichlet boundary conditions for temperature
adv_diff.add_dirichlet_bc(1.0, "Bottom")
adv_diff.add_dirichlet_bc(0.0, "Top")

adv_diff.petsc_options["snes_converged_reason"] = None
#adv_diff.petsc_options["snes_max_it"] = max_its
#adv_diff.petsc_options["ksp_max_it"] = max_its

# %% [markdown]
# ### Set initial temperature field
#
# The initial temperature field is set to a sinusoidal perturbation.

# %%
if infile is None:
    pertStrength = 0.1

    T_init = (tempMin + (tempMax - tempMin) * (boxHeight - z)
              + pertStrength * sympy.cos(sympy.pi * x / boxLength) * sympy.sin(sympy.pi * z / boxLength))

    t_soln.data[:] = 0.
    t_soln.data[:, 0] = np.clip(uw.function.evaluate(T_init, t_soln.coords).squeeze(), tempMin, tempMax)

else:
    t_soln.read_timestep(data_filename=infile,
                         data_name="T",
                         index=0,
                         outputPath=outdir)
    uw.pprint("Reading t_soln from checkpoint file ...")
    uw.pprint(f"min/max temp: {t_soln.data.min():.4f} / {t_soln.data.max():.4f}", proc="all")

# %% [markdown]
# ### Some plotting and analysis tools

# %%
def v_rms(mesh=meshbox, v_solution=v_soln):
    # v_soln must be a variable of mesh
    v_rms = np.sqrt(uw.maths.Integral(mesh, v_solution.fn.dot(v_solution.fn)).evaluate())
    return v_rms

# integrals for checking energy balance
visc_diss_int_calc  = uw.maths.Integral(meshbox, (Di / params.uw_Ra) * (1 / (rhoBar * cp)) * visc_diss)
adiab_heat_int_calc = uw.maths.Integral(meshbox, adiab_heat)

# %% [markdown]
# ### Main simulation loop

# %%
t_step = 0
time = 0.

timeVal      = np.zeros(params.uw_nsteps) * np.nan
vrmsVal      = np.zeros(params.uw_nsteps) * np.nan
NuVal        = np.zeros(params.uw_nsteps) * np.nan
viscDissVal  = np.zeros(params.uw_nsteps) * np.nan
adiabHeatVal = np.zeros(params.uw_nsteps) * np.nan

uw.pprint("Initial solve")

# %%
#### Convection model / update in time

while t_step < params.uw_nsteps:
    vrmsVal[t_step] = v_rms()
    timeVal[t_step] = time

    stokes.solve(zero_init_guess=True)

    t_adv   = adv_diff.estimate_dt()
    delta_t = 5 * t_adv
    adv_diff.solve(timestep=delta_t, zero_init_guess=False)

    # calculate Nusselt number
    #dTdZ_calc.solve()
    #up_int = uw.maths.BdIntegral(meshbox, dTdZ.sym[0], "Top").evaluate()
    #lw_int = uw.maths.BdIntegral(meshbox, t_soln.sym[0], "Bottom").evaluate()
    #NuVal[t_step] = -1. * up_int / lw_int

    # calculate energy balance diagnostics
    viscDissVal[t_step]  = visc_diss_int_calc.evaluate()
    adiabHeatVal[t_step] = adiab_heat_int_calc.evaluate()

    uw.pprint(f"Timestep {t_step}, dt {delta_t}, v_rms {vrmsVal[t_step]}, Nu {NuVal[t_step]}")
    uw.pprint(f"  visc_diss={viscDissVal[t_step]:.4f}, adiab_heat={adiabHeatVal[t_step]:.4f}")
    uw.pprint(f"  min/max temp: {t_soln.data.min():.4f} / {t_soln.data.max():.4f}", proc="all", flush=True)

    ''' save mesh variables together with mesh '''
    if t_step % save_every == 0 and t_step > 0:
        uw.pprint(f"Saving checkpoint for time step: {t_step}")
        meshbox.write_timestep(outfile, outputPath=outdir, meshVars=[t_soln, v_soln, p_soln], index=0)
        with open(os.path.join(outdir, f"TALA_run{params.uw_idx}.pkl"), "wb") as f:
            pickle.dump([timeVal, vrmsVal, NuVal, viscDissVal, adiabHeatVal], f)

    uw.pprint(f"Memory footprint for rank {uw.mpi.rank}: {mem_footprint()}", proc="all", flush=True)

    # early stopping criterion
    if t_step > 1 and abs((vrmsVal[t_step] - vrmsVal[t_step - 1]) / vrmsVal[t_step - 1]) < epsilon_lr:
        uw.pprint("Stopping criterion reached ...")
        break

    t_step += 1
    time   += delta_t

# save final mesh variables in the run
uw.pprint("End of loop reached ...")
uw.pprint(f"min/max temp: {t_soln.data.min():.4f} / {t_soln.data.max():.4f}", proc="all", flush=True)

meshbox.write_timestep(outfile, outputPath=outdir, meshVars=[t_soln, v_soln, p_soln], index=0)
with open(os.path.join(outdir, f"TALA_run{params.uw_idx}.pkl"), "wb") as f:
    pickle.dump([timeVal, vrmsVal, NuVal, viscDissVal, adiabHeatVal], f)
