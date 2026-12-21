"""Stable lamp grasping for the simulated SO-101 gripper.

Two parts:
* tune_contacts(model): contact and actuator settings that stop the jaws from sinking into the
  30 g lamp and flinging it out (stiff lamp/pad contacts, torque-limited gripper, jaw meshes do not
  touch lamps - only the flat pads do). Arm links no longer collide with each other or the base:
  their convex hulls are much fatter than the printed parts and jam the arm on its way to rest.
* GraspAssist: when both pads press on the same lamp, a weld holds the lamp in the gripper; it is
  released as soon as the gripper is commanded open again. This is a simulation aid, not physics.
"""
import numpy as np
import mujoco

LAMPS = range(1, 5)
PADS = ('pad_fixed', 'pad_moving')
JAW_BODIES = ('gripper_link', 'moving_jaw_so101_v1_link')
ARM_BODIES = ('shoulder_link', 'upper_arm_link', 'lower_arm_link', 'wrist_link')
# collision bits: 1 = default scene, 2 = jaw meshes, 4 = arm and base meshes.
# Bits 2 and 4 only collide with geoms whose conaffinity includes them (floor, trays, lamps).
JAW_BIT, ARM_BIT = 2, 4
GRIP_TORQUE_NM = 0.3          # torque limit of the simulated gripper servo
# With the torque limit, top speed ~ torque / damping: keep the damping low (the original
# 1.5 + 0.35 made the jaw take 2 s to open) and give the joint some rotor inertia to stay stable.
GRIP_KV = 0.15                # actuator velocity gain (N.m.s/rad)
GRIP_DAMPING = 0.02           # joint damping (N.m.s/rad)
GRIP_ARMATURE = 0.0005        # reflected rotor inertia (kg.m^2)
CONTACT_SOLREF = (0.004, 1.0)  # time constant must stay >= 2 x timestep (~2 ms here)
CONTACT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
PAD_FRICTION = (2.0, 0.03, 0.0001)  # sliding, torsional, rolling


def weld_name(index):
    return f'grasp_weld_{index}'


def add_grasp_welds(spec):
    """Add one inactive weld per lamp; call on the MjSpec before compiling."""
    for index in LAMPS:
        spec.add_equality(name=weld_name(index), type=mujoco.mjtEq.mjEQ_WELD,
                          objtype=mujoco.mjtObj.mjOBJ_BODY, name1='gripper_link',
                          name2=f'halogen_{index}', active=False, solref=[0.02, 1.0])


def tune_contacts(model):
    lamp_bodies = {model.body(f'halogen_{index}').id for index in LAMPS}
    jaw_bodies = {model.body(name).id for name in JAW_BODIES}
    arm_bodies = {model.body(name).id for name in ARM_BODIES} | {0}  # 0 = world: the base meshes
    pads = {model.geom(name).id for name in PADS}
    mesh = mujoco.mjtGeom.mjGEOM_MESH
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if geom in pads or body in lamp_bodies:
            model.geom_solref[geom] = CONTACT_SOLREF
            model.geom_solimp[geom] = CONTACT_SOLIMP
        if geom in pads:
            model.geom_condim[geom] = 4
            model.geom_friction[geom] = PAD_FRICTION
        elif model.geom_type[geom] != mesh or not model.geom_contype[geom]:
            continue
        elif body in jaw_bodies:
            # MuJoCo collides meshes as their convex hull: the hull of the printed jaws is a wedge
            # that squeezes the lamp out. Keep these meshes colliding with the trays and the floor.
            model.geom_contype[geom] = JAW_BIT
            model.geom_conaffinity[geom] = 0
        elif body in arm_bodies:
            model.geom_contype[geom] = ARM_BIT
            model.geom_conaffinity[geom] = 0
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if name == 'floor' or name.startswith(('tray_', 'place_col')):
            model.geom_conaffinity[geom] |= JAW_BIT | ARM_BIT
        elif int(model.geom_bodyid[geom]) in lamp_bodies and model.geom_contype[geom]:
            model.geom_conaffinity[geom] |= ARM_BIT  # the arm can still push lamps, the jaw meshes cannot
    actuator = model.actuator('act_gripper').id
    model.actuator_forcelimited[actuator] = 1
    model.actuator_forcerange[actuator] = (-GRIP_TORQUE_NM, GRIP_TORQUE_NM)
    model.actuator_biasprm[actuator, 2] = -GRIP_KV
    dof = int(model.joint('gripper').dofadr[0])
    model.dof_damping[dof] = GRIP_DAMPING
    model.dof_armature[dof] = GRIP_ARMATURE
    model.opt.noslip_iterations = max(int(model.opt.noslip_iterations), 4)


class GraspAssist:
    def __init__(self, model):
        self.model = model
        joint = model.joint('gripper')
        self.grip_qpos = int(joint.qposadr[0])
        self.gripper = model.body('gripper_link').id
        self.pads = {model.geom(name).id: name for name in PADS}
        self.lamps = {model.body(f'halogen_{index}').id: index for index in LAMPS}
        self.welds = {}
        for index in LAMPS:
            eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_name(index))
            if eq >= 0:
                self.welds[index] = eq
        self.held = None
        self.held_q = 0.0
        self.min_force_n = 0.2
        self.release_rad = 0.05
        self._force = np.zeros(6)

    @property
    def available(self):
        return len(self.welds) == len(self.lamps)

    def _touching(self, data):
        pressed = {}
        for i in range(data.ncon):
            contact = data.contact[i]
            pair = ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1))
            for pad, other in pair:
                if pad in self.pads:
                    lamp = self.lamps.get(int(self.model.geom_bodyid[other]))
                    if lamp is not None:
                        mujoco.mj_contactForce(self.model, data, i, self._force)
                        sides = pressed.setdefault(lamp, {})
                        sides[pad] = sides.get(pad, 0.0) + max(0.0, float(self._force[0]))
        return [lamp for lamp, sides in pressed.items()
                if len(sides) == 2 and min(sides.values()) >= self.min_force_n]

    def release(self, data):
        if self.held is not None:
            data.eq_active[self.welds[self.held]] = 0
            self.held = None

    def update(self, data, requested):
        """Call after each physics step with the commanded gripper angle (rad)."""
        if not self.available:
            return None
        q = float(data.qpos[self.grip_qpos])
        if self.held is not None:
            if float(requested) > self.held_q + self.release_rad:
                self.release(data)
                return 'release'
            return None
        if float(requested) >= q:
            return None
        touching = self._touching(data)
        if not touching:
            return None
        lamp = touching[0]
        body = self.model.body(f'halogen_{lamp}').id
        eq = self.welds[lamp]
        r1 = data.xmat[self.gripper].reshape(3, 3)
        rel_pos = r1.T @ (data.xpos[body] - data.xpos[self.gripper])
        inv = np.zeros(4)
        mujoco.mju_negQuat(inv, data.xquat[self.gripper])
        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, inv, data.xquat[body])
        self.model.eq_data[eq, 0:3] = 0.0
        self.model.eq_data[eq, 3:6] = rel_pos
        self.model.eq_data[eq, 6:10] = rel_quat
        self.model.eq_data[eq, 10] = 1.0
        data.eq_active[eq] = 1
        self.held, self.held_q = lamp, q
        return 'grasp'
