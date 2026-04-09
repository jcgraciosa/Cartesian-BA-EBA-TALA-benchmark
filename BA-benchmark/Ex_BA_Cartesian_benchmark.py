# %% [markdown]
# # Constant viscosity convection, Cartesian domain (benchmark)
#
#
#
# This example solves 2D dimensionless isoviscous thermal convection with a Rayleigh number, for comparison with the [Blankenbach et al. (1989) benchmark](https://academic.oup.com/gji/article/98/1/23/622167).
#
# We set up a v, p, T system in which we will solve for a steady-state T field in response to thermal boundary conditions and then use the steady-state T field to compute a stokes flow in response.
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
import pickle
#os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE" # solve locking issue when reading file
#os.environ["HDF5"]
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
    f"BA_"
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
k = 1.0     #### diffusivity

boxLength = 1.0
boxHeight = 1.0
tempMin   = 0.
tempMax   = 1.
viscosity = 1.0

tol = 1e-6
epsilon_lr = 1e-8        ### criteria for early stopping; relative change of the Vrms in between iterations
max_its = 100

# mesh settings derived from params
elem_type = params.uw_elem_type
Tdeg      = params.uw_Tdeg
Vdeg      = params.uw_Vdeg
Pdeg      = params.uw_Pdeg

##########
# parameters needed for saving checkpoints
outfile = f"BA_run{params.uw_idx}"
save_every = params.uw_nsteps

if params.uw_idx == 0:
    infile = None
else:
    infile = f"BA_run{params.uw_idx - 1}"

if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok = True)


# %% [markdown]
# ### Create mesh and variables

# %%
if elem_type == "P":
    meshbox = uw.meshing.UnstructuredSimplexBox(
                                                    minCoords=(0.0, 0.0),
                                                    maxCoords=(boxLength, boxHeight),
                                                    cellSize=1.0 /params.uw_res,
                                                    qdegree=max(3, params.uw_Vdeg + 1),
                                                    regular = False
                                                )
elif elem_type == "Q":
    meshbox = uw.meshing.StructuredQuadBox(minCoords=(0.0, 0.0), maxCoords=(boxLength, boxHeight), elementRes=(params.uw_res, params.uw_res), qdegree=max(3, params.uw_Vdeg + 1))


# %%
# visualise the mesh if in a notebook / serial

# %%
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree=Vdeg) # degree = 2
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree=Pdeg, continuous=bool(params.uw_Pcont))
t_soln = uw.discretisation.MeshVariable("T", meshbox, 1, degree=Tdeg) # degree = 3

# additional variable for the gradient
dTdZ = uw.discretisation.MeshVariable(r"\partial T/ \partial \Z", # FIXME: Z should not be a function of x, y, z
                                      meshbox,
                                      1,
                                      degree = Tdeg) # degree = 3

# variable containing stress in the z direction
sigma_zz = uw.discretisation.MeshVariable(r"\sigma_{zz}",
                                        meshbox,
                                        1, degree=2) # degree = 3

meshbox.dm.view()

x, z = meshbox.X

# projection object to calculate the gradient along Z
dTdZ_calc = uw.systems.Projection(meshbox, dTdZ)
dTdZ_calc.uw_function = t_soln.sym.diff(z)[0]
dTdZ_calc.smoothing = 1.0e-3
dTdZ_calc.petsc_options.delValue("ksp_monitor")


# %% [markdown]
# ### System set-up
# Create solvers and set boundary conditions

# %%
# Create Stokes object

stokes = Stokes(
    meshbox,
    velocityField=v_soln,
    pressureField=p_soln)

# try these
#stokes.petsc_options['pc_type'] = 'lu' # lu if linear
# stokes.petsc_options["snes_max_it"] = 1000
#stokes.petsc_options["snes_type"] = "ksponly"
stokes.tolerance = tol
#stokes.petsc_options["snes_max_it"] = max_its
#stokes.petsc_options["ksp_max_it"] = max_its

stokes.petsc_options["snes_converged_reason"] = None

#stokes.petsc_options["snes_max_it"] = 1000

# stokes.petsc_options["snes_atol"] = 1e-6
# stokes.petsc_options["snes_rtol"] = 1e-6


#stokes.petsc_options["ksp_rtol"]  = 1e-5 # reduce tolerance to increase speed

# Set solve options here (or remove default values
# stokes.petsc_options.getAll()

#stokes.petsc_options["snes_rtol"] = 1.0e-6
# stokes.petsc_options["fieldsplit_pressure_ksp_monitor"] = None
# stokes.petsc_options["fieldsplit_velocity_ksp_monitor"] = None
# stokes.petsc_options["fieldsplit_pressure_ksp_rtol"] = 1.0e-6
# stokes.petsc_options["fieldsplit_velocity_ksp_rtol"] = 1.0e-2
# stokes.petsc_options.delValue("pc_use_amat")

stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
stokes.constitutive_model.Parameters.viscosity = viscosity
stokes.constitutive_model.Parameters.shear_viscosity_0 = viscosity
stokes.saddle_preconditioner = 1.0/viscosity

# Free-slip boundary conditions
stokes.add_dirichlet_bc((sympy.oo, 0.0), "Bottom")
stokes.add_dirichlet_bc((sympy.oo, 0.0), "Top")
stokes.add_dirichlet_bc((0.0, sympy.oo), "Left")
stokes.add_dirichlet_bc((0.0, sympy.oo), "Right")


#### buoyancy_force = rho0 * (1 + (beta * deltaP) - (alpha * deltaT)) * gravity
# buoyancy_force = (1 * (1. - (1 * (t_soln.sym[0] - tempMin)))) * -1
buoyancy_force = params.uw_Ra * t_soln.sym[0]
stokes.bodyforce = sympy.Matrix([0, buoyancy_force])

# %%
# Create adv_diff object

adv_diff = uw.systems.AdvDiffusionSLCN(
                                        meshbox,
                                        u_Field=t_soln,
                                        V_fn=v_soln,
                                        order=params.uw_order
                                    )

adv_diff.constitutive_model = uw.constitutive_models.DiffusionModel
adv_diff.constitutive_model.Parameters.diffusivity = k
adv_diff.theta = 0.5

# Dirichlet boundary conditions for temperature
adv_diff.add_dirichlet_bc(1.0, "Bottom")
adv_diff.add_dirichlet_bc(0.0, "Top")

#adv_diff.petsc_options["pc_gamg_agg_nsmooths"] = 5
adv_diff.petsc_options["snes_converged_reason"] = None

adv_diff.tolerance = tol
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
    uw.pprint("Initializing temperature since infile is None ...")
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
def v_rms(mesh = meshbox, v_solution = v_soln):
    # v_soln must be a variable of mesh
    v_rms = np.sqrt(uw.maths.Integral(mesh, v_solution.fn.dot(v_solution.fn)).evaluate())
    return v_rms

# %% [markdown]
# ### Main simulation loop

# %%
t_step = 0
time = 0.

timeVal =  np.zeros(params.uw_nsteps)*np.nan      # time values
vrmsVal =  np.zeros(params.uw_nsteps)*np.nan      # v_rms values
NuVal =  np.zeros(params.uw_nsteps)*np.nan        # Nusselt number values

# initial solve to test set up
uw.pprint("Initial solve")

# %%
#### Convection model / update in time


while t_step < params.uw_nsteps:
    vrmsVal[t_step] = v_rms()
    timeVal[t_step] = time

    stokes.solve(zero_init_guess=True) # originally True

    t_adv = adv_diff.estimate_dt() # originally 0.5
    delta_t = t_adv
    adv_diff.solve(timestep=delta_t, zero_init_guess=False) # originally False

    # calculate Nusselt number
    #dTdZ_calc.solve()
    #up_int = uw.maths.BdIntegral(meshbox, dTdZ.sym[0], "Top").evaluate()
    #lw_int = uw.maths.BdIntegral(meshbox, t_soln.sym[0], "Bottom").evaluate()

    #NuVal[t_step] = -1. * up_int/lw_int # -1 is the height

    ## stats then loop
    #tstats = t_soln.stats()

    uw.pprint(f"Timestep {t_step}, dt {delta_t}, v_rms {vrmsVal[t_step]}, Nu {NuVal[t_step]}")

    #uw.pprint(f"min/max temp: {t_soln.data.min():.4f} / {t_soln.data.max():.4f}", proc="all", flush=True)

    ''' save mesh variables together with mesh '''
    if t_step % save_every == 0 and t_step > 0:
        uw.pprint(f"Saving checkpoint for time step: {t_step}")

        meshbox.write_timestep(outfile, outputPath=outdir, meshVars=[t_soln, v_soln, p_soln], index=0)

        # save in pkl file
        with open(os.path.join(outdir, f"BA_run{params.uw_idx}.pkl"), "wb") as f:
            pickle.dump([timeVal, vrmsVal, NuVal], f)

    uw.pprint(f"Memory footprint for rank {uw.mpi.rank}: {mem_footprint()}", proc = "all", flush = True)

    # early stopping criterion
    #if t_step > 1 and abs((NuVal[t_step] - NuVal[t_step - 1])/NuVal[t_step]) < epsilon_lr:
    if t_step > 1 and abs((vrmsVal[t_step] - vrmsVal[t_step - 1])/vrmsVal[t_step - 1]) < epsilon_lr:

        uw.pprint("Stopping criterion reached ... ")

        break

    t_step += 1
    time   += delta_t

# save final mesh variables in the run
uw.pprint("End of loop reached ... ")

uw.pprint(f"min/max temp: {t_soln.data.min():.4f} / {t_soln.data.max():.4f}", proc="all", flush=True)

#meshbox.petsc_save_checkpoint(outputPath=f"{params.uw_outdir}/{outfile}", meshVars=[t_soln], index=0)
meshbox.write_timestep(outfile, outputPath=outdir, meshVars=[t_soln, v_soln, p_soln], index=0)
with open(os.path.join(outdir, f"BA_run{params.uw_idx}.pkl"), "wb") as f:
    pickle.dump([timeVal, vrmsVal, NuVal], f)

