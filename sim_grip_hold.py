"""Stop the simulated gripper closing as soon as a jaw contacts a lamp."""
import numpy as np
import mujoco


class GripHold:
    def __init__(self, model):
        self.model = model
        joint = model.joint('gripper')
        self.grip_qpos = int(joint.qposadr[0])
        self.minimum = float(model.jnt_range[joint.id, 0])
        self.fixed = model.body('gripper_link').id
        self.moving = model.body('moving_jaw_so101_v1_link').id
        self.lamps = {model.body(f'halogen_{index}').id for index in range(1, 5)}
        self.hold = None
        self.threshold_n = 0.15
        self.release_rad = 0.02

    def target(self, requested):
        requested = float(requested)
        if self.hold is None:
            return requested
        if requested > self.hold + self.release_rad:
            self.hold = None
            return requested
        return max(requested, self.hold)

    def observe(self, data, requested):
        if self.hold is not None or float(requested) >= float(data.qpos[self.grip_qpos]):
            return False
        forces = {}
        force = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            a = int(self.model.geom_bodyid[contact.geom1])
            b = int(self.model.geom_bodyid[contact.geom2])
            for finger, lamp in ((a, b), (b, a)):
                if finger in (self.fixed, self.moving) and lamp in self.lamps:
                    mujoco.mj_contactForce(self.model, data, i, force)
                    pair = forces.setdefault(lamp, {self.fixed: 0.0, self.moving: 0.0})
                    pair[finger] += max(0.0, float(force[0]))
        for pair in forces.values():
            if pair[self.fixed] >= self.threshold_n or pair[self.moving] >= self.threshold_n:
                self.hold = max(self.minimum, float(data.qpos[self.grip_qpos]))
                return True
        return False
