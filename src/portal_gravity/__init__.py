"""2D finite-element gravity with portals, plus point-particle and rigid-body dynamics.

Modules
-------
geometry   Portal segments, linked portal pairs and their rigid maps
mesh       Portal-conforming triangulation, cut and re-glued along portals
fea        Poisson solve for the potential, field evaluation, field lines
environment Static or moving-portal world seen by the dynamics (keyframed FEA)
particles  Massless point particles in the field
collision  Convex polygon contact geometry
rigid      Rigid bodies (boxes etc.) with mass, collisions and portal transit
scenes     Ready-made space and planet-surface scenarios
plotting   Static figures and the pre-rendered field background
animation  Frame loop, GIF writer and live viewer
sweep      Portal-paradox parameter sweep (parallel, headless)
gui        Interactive portal-paradox explorer (sliders + playback)
cli        Command-line entry points
"""

from .geometry import Portal, PortalPair
from .mesh import PortalMesh, build_mesh
from .fea import G, Mass, Solution, solve
from .particles import ParticleSim
from .rigid import RigidBody, RigidBodySim

__all__ = ["Portal", "PortalPair", "PortalMesh", "build_mesh", "G", "Mass", "Solution",
           "solve", "ParticleSim", "RigidBody", "RigidBodySim"]
