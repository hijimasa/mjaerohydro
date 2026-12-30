"""The wind and the water on a robot in MuJoCo, on the CPU:

    from mjaerohydro import Float, Surface, Water
    from mjaerohydro.mujoco import MujocoFluids

    fluids = MujocoFluids(model,
                          surfaces=[Surface(site="wing", chord=0.3, span=1.6)],
                          floats=[Float(geom="hull", density=0.4, hydrodynamic=True)],
                          water=Water(0.0))
    while ...:
        fluids.apply(data)      # before every step
        mujoco.mj_step(model, data)

Surfaces and floating shapes are named by the model's own sites, geoms and bodies.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import buoyancy
from .robot import Layout, RobotFluids, Settings


def _rot(quat):
    w, x, y, z = quat
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat(R):
    """The quaternion (w x y z) of a rotation matrix."""
    import mujoco

    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(R, dtype=float).reshape(9))
    return tuple(out)


def _rigid_group(model, anchor):
    """The anchor and the bodies fixed to it (those without a joint of their own)."""
    group = [anchor]
    for b in range(anchor + 1, model.nbody):  # a body's parent comes before it: one pass
        if model.body_jntnum[b] == 0 and model.body_parentid[b] in group:
            group.append(b)
    return group


def _named(model, kind, name):
    import mujoco

    return mujoco.mj_name2id(model, getattr(mujoco.mjtObj, "mjOBJ_" + kind), name)


def _surface_frame(model, spec, prefix):
    """Where a surface is: (body, position and rotation in that body), or a note why not."""
    pos, rot = np.array(spec.origin_xyz, dtype=float), _rot(spec.origin_quat)
    named = [(kind, getattr(spec, kind.lower())) for kind in ("SITE", "GEOM", "BODY") if getattr(spec, kind.lower())]
    if len(named) > 1:
        return None, f"aerodynamic surface: give one of site, geom and body, not {', '.join(k.lower() for k, _ in named)}"
    if not named:
        return None, "aerodynamic surface: name the site, the geom or the body it is on; left out"
    kind, name = named[0]
    i = _named(model, kind, prefix + name)
    if i < 0 or (kind == "BODY" and i == 0):
        return None, f"aerodynamic surface: no {kind.lower()} '{prefix + name}' in the model, left out"
    if kind == "BODY":
        return (i, pos, rot), None
    body = int((model.site_bodyid if kind == "SITE" else model.geom_bodyid)[i])
    at = (model.site_pos if kind == "SITE" else model.geom_pos)[i]
    turn = _rot((model.site_quat if kind == "SITE" else model.geom_quat)[i])
    if body == 0:
        return None, f"aerodynamic surface: {kind.lower()} '{prefix + name}' is on the world, left out"
    return (body, at + turn @ pos, turn @ rot), None


def _shape_of_geom(model, geom):
    """A geom as a buoyancy.Shape in its body's frame, or None for a kind that cannot float."""
    import mujoco

    kind, size = model.geom_type[geom], model.geom_size[geom]
    shape = buoyancy.Shape(origin_xyz=tuple(model.geom_pos[geom]), origin_quat=tuple(model.geom_quat[geom]))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        shape.kind, shape.size = buoyancy.BOX, tuple(2.0 * size)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        shape.kind, shape.size = buoyancy.SPHERE, (float(size[0]), 0.0, 0.0)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        shape.kind, shape.size = buoyancy.CYLINDER, (float(size[0]), 2.0 * float(size[1]), 0.0)
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        v0, f0 = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        shape.kind = buoyancy.MESH
        shape.vertices = [tuple(v) for v in model.mesh_vert[v0:v0 + model.mesh_vertnum[mesh]].astype(float)]
        shape.triangles = [tuple(int(i) for i in f) for f in model.mesh_face[f0:f0 + model.mesh_facenum[mesh]]]
    else:
        return None
    return shape


def _float_body(model, spec, prefix):
    """The body a floating shape is on and the spec with its shape: (body, spec), or a note."""
    if bool(spec.geom) == bool(spec.body):
        return None, f"buoyancy: name the geom or the body that floats, one of the two ('{spec.geom}', '{spec.body}'); left out"
    if spec.geom:
        geom = _named(model, "GEOM", prefix + spec.geom)
        if geom < 0:
            return None, f"buoyancy: no geom '{prefix + spec.geom}' in the model, left out"
    else:
        body = _named(model, "BODY", prefix + spec.body)
        if body <= 0 or model.body_geomnum[body] == 0:
            return None, f"buoyancy: no body '{prefix + spec.body}' with a geom in the model, left out"
        geom = int(model.body_geomadr[body])
    body = int(model.geom_bodyid[geom])
    shape = _shape_of_geom(model, geom)
    if body == 0 or shape is None:
        why = "it is on the world" if body == 0 else "the geom is neither a box, a sphere, a cylinder nor a mesh"
        return None, f"buoyancy on '{spec.geom or spec.body}': {why}, left out"
    spec = buoyancy.prepare(dataclasses.replace(spec, shape=shape, voxels=[], link_vertices=[]))
    if not spec.voxels:
        return None, f"buoyancy on '{spec.geom or spec.body}': the shape has no size, left out"
    return (body, spec), None


def _propeller_frame(model, spec, prefix, reference):
    """Where a propeller is: (body, hub and axis in that body, the place of its hinge's
    speed in qvel or -1, and that speed's sign for a propeller that pushes), or a note."""
    site = _named(model, "SITE", prefix + spec.site) if spec.site else -1
    if site < 0:
        return None, f"propeller: no site '{prefix + spec.site}' in the model, left out"
    body = int(model.site_bodyid[site])
    if body == 0:
        return None, f"propeller: site '{prefix + spec.site}' is on the world, left out"
    axis = _rot(model.site_quat[site]) @ np.array(spec.axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    dof, sign = -1, 1.0
    if spec.joint:
        import mujoco

        joint = _named(model, "JOINT", prefix + spec.joint)
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            return None, f"propeller on '{spec.site}': no hinge '{prefix + spec.joint}' in the model, left out"
        along = float(reference.xaxis[joint] @ (reference.xmat[body].reshape(3, 3) @ axis))
        if abs(along) < 0.5:
            return None, f"propeller on '{spec.site}': the hinge '{spec.joint}' does not turn about the propeller's axis, left out"
        dof, sign = int(model.jnt_dofadr[joint]), (1.0 if along > 0.0 else -1.0) * (1.0 if spec.turns >= 0 else -1.0)
    return (body, np.array(model.site_pos[site], dtype=float), axis, dof, sign), None


def layout_from_model(model, surfaces, floats, prefix="", propellers=()):
    """Where surfaces, floating shapes and propellers are in a model: (Layout, the surfaces
    kept, the floating shapes kept - with their shapes read from the model -, notes on those
    left out). The propellers kept are layout.propellers. prefix: what goes before every
    name given (an entity's "robot/")."""
    notes, kept_surfaces, kept_floats = [], [], []
    s_body, s_pos, s_rot, s_anchor, s_groups = [], [], [], [], []
    for spec in surfaces:
        frame, note = _surface_frame(model, spec, prefix)
        if frame is None:
            notes.append(note)
            continue
        body, pos, rot = frame
        anchor = body  # the body that moves: the nearest above (or itself) with a joint
        while anchor > 0 and model.body_jntnum[anchor] == 0 and model.body_parentid[anchor] > 0:
            anchor = model.body_parentid[anchor]
        kept_surfaces.append(spec)
        s_body.append(body), s_pos.append(pos), s_rot.append(rot), s_anchor.append(anchor), s_groups.append(_rigid_group(model, anchor))
    f_body, f_groups = [], []
    for spec in floats:
        found, note = _float_body(model, spec, prefix)
        if found is None:
            notes.append(note)
            continue
        kept_floats.append(found[1])
        f_body.append(found[0]), f_groups.append(_rigid_group(model, found[0]))

    def padded(groups):
        width = max([len(g) for g in groups] + [1])
        ids = np.array([g + [g[0]] * (width - len(g)) for g in groups], dtype=np.int64).reshape(len(groups), width)
        mass = np.array([[model.body_mass[b] for b in g] + [0.0] * (width - len(g)) for g in groups]).reshape(len(groups), width)
        return ids, mass

    layout = Layout(nbody=model.nbody, timestep=float(model.opt.timestep), gravity=float(-model.opt.gravity[2]),
                    body_root=np.array(model.body_rootid, dtype=np.int64))
    layout.surface_body, layout.surface_anchor = np.array(s_body, dtype=np.int64), np.array(s_anchor, dtype=np.int64)
    layout.surface_pos, layout.surface_rot = np.array(s_pos).reshape(-1, 3), np.array(s_rot).reshape(-1, 3, 3)
    layout.surface_group, layout.surface_group_mass = padded(s_groups)
    layout.surface_group_inertia = np.array(model.body_inertia)[layout.surface_group] * (layout.surface_group_mass > 0.0)[..., None]
    layout.surface_fixed = np.array([model.body_jntnum[a] == 0 for a in s_anchor], dtype=bool)  # welded to the world
    layout.float_body = np.array(f_body, dtype=np.int64)
    layout.float_group, layout.float_group_mass = padded(f_groups)
    layout.float_group_inertia = np.array(model.body_inertia)[layout.float_group] * (layout.float_group_mass > 0.0)[..., None]
    layout.propellers, frames = [], []
    if len(propellers):
        import mujoco

        reference = mujoco.MjData(model)  # the model as it is made, to see which way the hinges turn
        mujoco.mj_kinematics(model, reference)
        for spec in propellers:
            frame, note = _propeller_frame(model, spec, prefix, reference)
            if frame is None:
                notes.append(note)
                continue
            layout.propellers.append(spec), frames.append(frame)
    layout.propeller_body = np.array([f[0] for f in frames], dtype=np.int64)
    layout.propeller_pos = np.array([f[1] for f in frames]).reshape(-1, 3)
    layout.propeller_axis = np.array([f[2] for f in frames]).reshape(-1, 3)
    layout.propeller_dof = np.array([f[3] for f in frames], dtype=np.int64)
    layout.propeller_sign = np.array([f[4] for f in frames])
    return layout, kept_surfaces, kept_floats, notes


def build(model, surfaces=(), floats=(), prefix="", num_envs=1, backend=None, settings=None, water=None, wind=(0.0, 0.0, 0.0),
          current=(0.0, 0.0, 0.0), controller_density=0.0, propellers=()):
    """A RobotFluids for a model, and notes on what was left out.

    controller_density: 0 for every surface in the medium it names; a density [kg/m3] puts
    every surface that is not on "auto" in a fluid of that density.
    """
    layout, surfaces, floats, notes = layout_from_model(model, surfaces, floats, prefix, propellers)
    if water is not None and backend is not None and water.xp is not backend:  # a Water made for another backend
        water = type(water)(water.level, water.given, water.extent, backend=backend, gravity=water.gravity)
    return RobotFluids(layout, surfaces, controller_density, floats, num_envs, backend, settings or Settings(), water, wind, current,
                       layout.propellers), notes


class MujocoFluids:
    """One robot in one MuJoCo simulation on the CPU.

    surfaces: Surface(site=.. | geom=.. | body=.., chord=.., span=.., ...) for each wing or
    fin. floats: Float(geom=.. | body=.., density=.., hydrodynamic=..) for each shape that
    floats or sinks. propellers: Propeller(site=.., diameter=.., pitch=.., ...) for each
    propeller or rotor; how fast they turn is that of their hinge (Propeller(joint=..)), or
    what set_propeller_speed() says. settings: Settings. water: Water, or None for none.
    wind, current: the air's and the water's own velocity [m/s]. notes: what was left out,
    and why.

    fresh: where the bodies are and how they move is worked out from qpos and qvel before
    the forces are (mj_step leaves in the data what it found before it moved the bodies: a
    step old). False: the data is taken as it is.
    """

    def __init__(self, model, surfaces=(), floats=(), prefix="", settings=None, water=None, wind=(0.0, 0.0, 0.0),
                 current=(0.0, 0.0, 0.0), fresh=True, propellers=()):
        self.model, self.fresh = model, fresh
        self.fluids, self.notes = build(model, surfaces, floats, prefix, settings=settings, water=water, wind=wind, current=current,
                                        propellers=propellers)
        self._last = np.zeros((model.nbody, 6))
        layout = self.fluids.layout
        self._speed = np.zeros(len(layout.propeller_dof))  # of the propellers without a hinge, as set
        self._hinged = layout.propeller_dof >= 0

    def set_propeller_speed(self, speed):
        """How fast the propellers turn [rad/s], one each in the order given (those left
        out, see notes, not counted): above zero pushing along their axes, below zero
        turned the other way. Stays until set again. (One with a hinge turns as its hinge.)"""
        self._speed = np.zeros(len(self._speed)) + np.asarray(speed, dtype=float)

    def reset(self):
        self.fluids.reset()
        self._last[:] = 0.0

    def wrench(self, data):
        """(nbody, 6): what apply() would add."""
        n = self.model.nbody
        if self.fresh:
            import mujoco

            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            mujoco.mj_comVel(self.model, data)
        if len(self._speed):
            layout = self.fluids.layout
            hinge = layout.propeller_sign * data.qvel[np.maximum(layout.propeller_dof, 0)]
            self.fluids.set_propeller_speed(np.where(self._hinged, hinge, self._speed)[None])
        state = {"xpos": data.xpos[None], "xipos": data.xipos[None], "subtree_com": data.subtree_com[None],
                 "xmat": data.xmat.reshape(1, n, 3, 3), "ximat": data.ximat.reshape(1, n, 3, 3), "cvel": data.cvel[None]}
        return self.fluids.wrench(state, data.time)[0]

    def apply(self, data):
        """Before every mj_step: takes what it added the last time out of xfrc_applied and
        adds this step's (other forces in xfrc_applied stay). After mj_resetData, reset()."""
        data.xfrc_applied -= self._last
        self._last = self.wrench(data)
        data.xfrc_applied += self._last
