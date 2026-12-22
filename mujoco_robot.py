# mujoco ile konusan tek dosya
import math
import sys

import numpy as np

try:
    import mujoco
except ImportError:
    sys.exit("mujoco is not installed:  pip install mujoco")

from params import resolve_path
from kinematic import quat_to_mat


class MujocoRobot:

    def __init__(self, cfg):
        self.cfg = cfg
        cfg.xml_path = resolve_path(cfg.xml_path)
        self.model = mujoco.MjModel.from_xml_path(cfg.xml_path)
        self.data = mujoco.MjData(self.model)

        self.torso_id = self._body_id(cfg.torso_body)
        if self.torso_id < 0:
            sys.exit(f"ERROR: body '{cfg.torso_body}' not found.")

        if self.model.nu != len(cfg.joint_order):
            sys.exit(f"ERROR: model has {self.model.nu} actuators, expected "
                     f"{len(cfg.joint_order)}. Check robot_walk.xml.")

        self.qadr, self.ctrl_idx = [], []
        for name in cfg.joint_order:
            jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if jid < 0 or aid < 0:
                sys.exit(f"ERROR: joint/actuator '{name}' not found.")
            self.qadr.append(int(self.model.jnt_qposadr[jid]))
            self.ctrl_idx.append(int(aid))
        self.qadr = np.array(self.qadr)
        self.ctrl_idx = np.array(self.ctrl_idx)

        self.ankle_roll_jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, cfg.joint_order[5])

        self.ball_qadr = self.ball_dofadr = -1
        self.ball_mass = 0.0
        bjid = self._id(mujoco.mjtObj.mjOBJ_JOINT, cfg.ball_joint)
        if bjid >= 0:
            self.ball_qadr = int(self.model.jnt_qposadr[bjid])
            self.ball_dofadr = int(self.model.jnt_dofadr[bjid])
            self.ball_mass = float(self.model.body_mass[self._body_id(cfg.ball_body)])

        self.robot_mass = float(self.model.body_subtreemass[self.torso_id])
        if self.robot_mass < cfg.min_robot_mass:
            sys.exit("ERROR: robot mass is ~0. Check the inertials in robot_walk.xml.")

    def _id(self, objtype, name):
        return mujoco.mj_name2id(self.model, objtype, name)

    def _body_id(self, name):
        return self._id(mujoco.mjtObj.mjOBJ_BODY, name)

    @property
    def time(self):
        return float(self.data.time)

    @property
    def timestep(self):
        return float(self.model.opt.timestep)

    @property
    def base_height(self):
        return float(self.data.qpos[2])

    @property
    def base_rotation(self):
        return quat_to_mat(self.data.qpos[3:7])

    @property
    def base_angular_velocity(self):
        return self.data.qvel[3:6].copy()

    @property
    def n_contacts(self):
        return int(getattr(self.data, "ncon", -1))

    def com_state(self):
        mujoco.mj_subtreeVel(self.model, self.data)
        return (self.data.subtree_com[self.torso_id].copy(),
                self.data.subtree_linvel[self.torso_id].copy())

    def is_finite(self):
        return bool(np.all(np.isfinite(self.data.qpos))
                    and np.all(np.isfinite(self.data.qvel)))

    def lowest_foot_point(self):
        zmin = np.inf
        for gi in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                      self.model.geom_bodyid[gi])
            if bname not in self.cfg.foot_bodies:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            gp = self.data.geom_xpos[gi]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            if self.model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[gi]
                a = self.model.mesh_vertadr[mid]
                n = self.model.mesh_vertnum[mid]
                v = self.model.mesh_vert[a:a + n]
                zmin = min(zmin, float(np.min((v @ gR.T)[:, 2] + gp[2])))
            else:
                zmin = min(zmin, float(gp[2] - self.model.geom_rbound[gi]))
        return zmin

    def measure_ankle_height(self):
        self.data.qpos[:] = 0.0
        self.data.qpos[2] = 0.30
        self.data.qpos[3] = 1.0
        self.forward()
        zmin = self.lowest_foot_point()
        ank_z = float(self.data.xanchor[self.ankle_roll_jid][2])
        return ank_z - zmin

    def foot_sole_bounds(self, foot_body, ankle_joint, tol=0.003):
        jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, ankle_joint)
        anchor = self.data.xanchor[jid]
        pts = []
        for gi in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                      self.model.geom_bodyid[gi])
            if bname != foot_body:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            if self.model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = self.model.geom_dataid[gi]
            a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            pts.append(self.model.mesh_vert[a:a + n] @ gR.T + self.data.geom_xpos[gi])
        if not pts:
            return None
        P = np.vstack(pts)
        sole = P[P[:, 2] < P[:, 2].min() + tol]
        lat = sole[:, 0] - anchor[0]
        fwd = -(sole[:, 1] - anchor[1])
        return float(fwd.min()), float(fwd.max()), float(lat.min()), float(lat.max())

    def touch_forces(self):
        return (float(self.data.sensor("touch_left").data[0]),
                float(self.data.sensor("touch_right").data[0]))

    def ankle_height_difference(self, kin):
        R_w = self.base_rotation
        pa, _ = kin.ankle_center(self.data.qpos[self.qadr[:6]], True)
        pb, _ = kin.ankle_center(self.data.qpos[self.qadr[6:]], False)
        return float((R_w @ (pa - pb))[2])

    def torso_tilt(self):
        R = self.base_rotation
        pitch = -math.asin(float(np.clip(R[1, 2], -1.0, 1.0)))
        roll = math.asin(float(np.clip(R[0, 2], -1.0, 1.0)))
        w = R @ self.data.qvel[3:6]
        return pitch, roll, float(w[0]), float(w[1])

    def make_com_model(self):
        d = mujoco.MjData(self.model)

        def com(torso_pos, q_a, q_b):
            d.qpos[:] = self.model.qpos0
            d.qpos[0:3] = torso_pos
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[self.qadr[:6]] = q_a
            d.qpos[self.qadr[6:]] = q_b
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            return d.subtree_com[self.torso_id].copy()
        return com

    def setup_whole_body(self):
        jid = int(self.model.body_jntadr[self.torso_id])
        base = int(self.model.jnt_dofadr[jid])
        joint_dofs = [int(self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, n)])
                      for n in self.cfg.joint_order]
        self.dof_idx = np.array(list(range(base, base + 6)) + joint_dofs)
        self.nv_robot = len(self.dof_idx)
        self.foot_ids = tuple(self._body_id(b) for b in self.cfg.foot_bodies)
        self.ankle_jids = (self._id(mujoco.mjtObj.mjOBJ_JOINT, self.cfg.joint_order[5]),
                           self._id(mujoco.mjtObj.mjOBJ_JOINT, self.cfg.joint_order[11]))
        self._robot_bodies = [b for b in range(1, self.model.nbody)
                              if self.model.body_rootid[b] == self.torso_id
                              and self.model.body_mass[b] > 0.0]
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))
        self._M = np.zeros((self.model.nv, self.model.nv))

    def set_torque_mode(self):
        m = self.model
        for a in self.ctrl_idx:
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :] = 0.0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a, :] = 0.0
            m.actuator_ctrllimited[a] = 1
            m.actuator_ctrlrange[a] = m.actuator_forcerange[a]
        self.torque_limits = m.actuator_forcerange[self.ctrl_idx].copy()

    def send_torque(self, tau12):
        self.data.ctrl[self.ctrl_idx] = tau12

    @property
    def q_joints(self):
        return self.data.qpos[self.qadr].copy()

    @property
    def v_robot(self):
        return self.data.qvel[self.dof_idx].copy()

    def mass_matrix(self):
        if hasattr(self.data, "qM"):
            mujoco.mj_fullM(self.model, self._M, self.data.qM)
        else:
            mujoco.mj_fullM(self.model, self.data, self._M)
        return self._M[np.ix_(self.dof_idx, self.dof_idx)].copy()

    def bias_forces(self):
        h = self.data.qfrc_bias - self.data.qfrc_passive
        return h[self.dof_idx].copy()

    def point_jacobian(self, body_id, point_w):
        p = np.asarray(point_w, float).reshape(3)
        mujoco.mj_jac(self.model, self.data, self._jp, self._jr, p, body_id)
        Jp = self._jp[:, self.dof_idx].copy()
        Jr = self._jr[:, self.dof_idx].copy()
        mujoco.mj_jacDot(self.model, self.data, self._jp, self._jr, p, body_id)
        v = self.data.qvel[self.dof_idx]
        dJp_v = self._jp[:, self.dof_idx] @ v
        dJr_v = self._jr[:, self.dof_idx] @ v
        return Jp, Jr, dJp_v, dJr_v

    def com_jacobian(self):
        m = self.model
        mass = 0.0
        Jc = np.zeros((3, self.nv_robot))
        dJc_v = np.zeros(3)
        v = self.data.qvel[self.dof_idx]
        for b in self._robot_bodies:
            mb = float(m.body_mass[b])
            p = self.data.xipos[b]
            mujoco.mj_jac(m, self.data, self._jp, self._jr, p, b)
            Jc += mb * self._jp[:, self.dof_idx]
            mujoco.mj_jacDot(m, self.data, self._jp, self._jr, p, b)
            dJc_v += mb * (self._jp[:, self.dof_idx] @ v)
            mass += mb
        Jc /= mass
        dJc_v /= mass
        com = self.data.subtree_com[self.torso_id].copy()
        return com, Jc @ v, Jc, dJc_v

    def body_pose(self, body_id):
        return (self.data.xpos[body_id].copy(),
                self.data.xmat[body_id].reshape(3, 3).copy())

    def ankle_point(self, side):
        return self.data.xanchor[self.ankle_jids[side]].copy()

    def sole_corners_local(self, side, tol=0.003):
        foot = self.foot_ids[side]
        pts = []
        for gi in range(self.model.ngeom):
            if self.model.geom_bodyid[gi] != foot:
                continue
            if self.model.geom_contype[gi] == 0 and self.model.geom_conaffinity[gi] == 0:
                continue
            if self.model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = self.model.geom_dataid[gi]
            a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            gR = self.data.geom_xmat[gi].reshape(3, 3)
            pts.append(self.model.mesh_vert[a:a + n] @ gR.T + self.data.geom_xpos[gi])
        P = np.vstack(pts)
        sole = P[P[:, 2] < P[:, 2].min() + tol]
        x0, x1 = sole[:, 0].min(), sole[:, 0].max()
        y0, y1 = sole[:, 1].min(), sole[:, 1].max()
        z = sole[:, 2].min()
        corners_w = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        pf, Rf = self.body_pose(foot)
        return (corners_w - pf) @ Rf

    def set_pose(self, torso_pos, q_a, q_b):
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[0:3] = torso_pos
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qadr[0]:self.qadr[0] + 6] = q_a
        self.data.qpos[self.qadr[6]:self.qadr[6] + 6] = q_b
        self.forward()

    def settle_on_ground(self):
        self.data.qpos[2] -= self.lowest_foot_point()
        self.forward()

    def send(self, q_a, q_b):
        self.data.ctrl[self.ctrl_idx[:6]] = q_a
        self.data.ctrl[self.ctrl_idx[6:]] = q_b

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def step_begin(self):
        mujoco.mj_step1(self.model, self.data)

    def step_end(self):
        mujoco.mj_step2(self.model, self.data)

    def clear_push(self):
        self.data.xfrc_applied[self.torso_id, :] = 0.0

    def apply_push(self, force, axis):
        if axis == "lat":
            self.data.xfrc_applied[self.torso_id, 0] = force
        else:
            self.data.xfrc_applied[self.torso_id, 1] = -force

    def push_direction(self, axis, force):
        d = np.array([1.0, 0.0, 0.0]) if axis == "lat" else np.array([0.0, -1.0, 0.0])
        return d * (1.0 if force >= 0 else -1.0)

    def arrow_points(self, axis, force):
        p = self.data.xipos[self.torso_id].copy()
        d = self.push_direction(axis, force)
        length = 0.10 + 0.010 * min(abs(force), 40.0)
        return p - d * length, p + d * 0.05, d

    def launch_projectile(self, axis, force, duration,
                          distance=0.60):
        if self.ball_qadr < 0:
            return None
        d = self.push_direction(axis, force)
        v = abs(force) * duration / max(1e-6, self.ball_mass)
        self.data.qpos[self.ball_qadr:self.ball_qadr + 3] = \
            self.data.xipos[self.torso_id] - d * distance
        self.data.qpos[self.ball_qadr + 3:self.ball_qadr + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_dofadr:self.ball_dofadr + 3] = d * v
        self.data.qvel[self.ball_dofadr + 3:self.ball_dofadr + 6] = 0.0
        return v


def add_arrow(scn, p_from, p_to, width, rgba):
    if scn is None or scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW,
                        np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    a, b = np.asarray(p_from, float), np.asarray(p_to, float)
    try:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, a, b)
    except AttributeError:
        mujoco.mjv_makeConnector(g, mujoco.mjtGeom.mjGEOM_ARROW, width,
                                 a[0], a[1], a[2], b[0], b[1], b[2])
    scn.ngeom += 1


def draw_push(scn, robot, axis, force,
              alpha, reset=True):
    if scn is None:
        return
    if reset:
        scn.ngeom = 0
    if alpha <= 0.0:
        return
    a, b, _ = robot.arrow_points(axis, force)
    add_arrow(scn, a, b, 0.012, [1.0, 0.15, 0.1, float(alpha)])
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.018, 0.0, 0.0]), b, np.eye(3).flatten(),
                            np.array([1.0, 0.6, 0.1, float(alpha)], dtype=np.float32))
        scn.ngeom += 1


class VideoRecorder:

    def __init__(self, model, path, fps, width, height):
        self.path, self.fps = path, fps
        try:
            self.renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as e:
            sys.exit(f"Renderer failed: {e}\nResolution may exceed offwidth/offheight "
                     f"declared in the XML.")
        self.kind, self.writer = self._open(path, fps)

    @staticmethod
    def _open(path, fps):
        try:
            import imageio.v2 as imageio
            return "imageio", imageio.get_writer(path, fps=fps, macro_block_size=None,
                                                 codec="libx264", quality=8)
        except Exception as e1:
            try:
                import cv2
                return "cv2", [cv2, None]
            except Exception as e2:
                sys.exit("Video writing needs:  pip install imageio imageio-ffmpeg\n"
                         f"  imageio: {e1}\n  opencv : {e2}")

    @property
    def scene(self):
        return self.renderer.scene

    def capture(self, data, camera=None):
        if camera is None:
            self.renderer.update_scene(data)
        else:
            self.renderer.update_scene(data, camera)

    def follow(self, data, distance=0.75, azimuth=130.0, elevation=-18.0, height=0.10,
               target=None):
        if getattr(self, "_follow_cam", None) is None:
            self._follow_cam = mujoco.MjvCamera()
            self._follow_cam.distance = distance
            self._follow_cam.azimuth = azimuth
            self._follow_cam.elevation = elevation
        x, y = (data.qpos[0], data.qpos[1]) if target is None else target
        self._follow_cam.lookat[:] = [x, y, height]
        self.renderer.update_scene(data, self._follow_cam)

    def write(self):
        frame = self.renderer.render()
        if self.kind == "imageio":
            self.writer.append_data(frame)
        else:
            cv2, vw = self.writer
            if vw is None:
                h, w = frame.shape[:2]
                vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.fps, (w, h))
                self.writer = [cv2, vw]
            vw.write(frame[:, :, ::-1])

    def close(self):
        if self.kind == "imageio":
            self.writer.close()
        else:
            _, vw = self.writer
            if vw is not None:
                vw.release()
        self.renderer.close()
