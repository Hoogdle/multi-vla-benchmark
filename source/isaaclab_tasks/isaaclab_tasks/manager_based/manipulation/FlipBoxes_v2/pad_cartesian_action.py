"""Use a link-origin Jacobian for the pad's link-origin Cartesian command."""
import torch
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils import math as math_utils

from .jacobian_frames import com_to_link_jacobian


class PadCartesianAction(DifferentialInverseKinematicsAction):
    def clear_queued_joint_position_target(self):
        """Cancel a target queued by an earlier phase check in this decision."""
        self._pending_joint_position_target = None

    def queue_joint_position_target(self, target):
        """Queue one interval of joint servo targets; never write physical joint state."""
        target = torch.as_tensor(target, device=self._asset.device, dtype=self._asset.data.joint_pos.dtype)
        expected = self._asset.data.joint_pos[:, self._joint_ids].shape
        if target.shape != expected or not bool(torch.isfinite(target).all()):
            raise ValueError('Joint action must contain one finite target per controlled joint')
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        self._pending_joint_position_target = torch.clamp(target, min=limits[..., 0], max=limits[..., 1]).clone()

    def apply_actions(self):
        target = getattr(self, '_joint_position_target', None)
        if target is None:
            return super().apply_actions()
        self._asset.set_joint_position_target(target, self._joint_ids)

    def queue_free_tool_twist(self, enabled):
        if enabled and not hasattr(self._ik_controller, "set_free_tool_twist"):
            raise ValueError("Free tool twist requires the bounded IK decoder")
        self._pending_free_tool_twist = bool(enabled)

    def queue_joint_reference(self, reference):
        if not hasattr(self._ik_controller, "set_joint_reference"):
            raise ValueError("Joint-reference guidance requires the bounded IK decoder")
        self._pending_joint_reference = reference.detach().clone()

    def process_actions(self, actions):
        self._joint_position_target = getattr(self, '_pending_joint_position_target', None)
        self._pending_joint_position_target = None
        # A reference belongs to one action decision, including all its physics
        # substeps. The next decision clears it unless a new one was queued.
        setter = getattr(self._ik_controller, "set_joint_reference", None)
        if setter is not None:
            setter(getattr(self, "_pending_joint_reference", None))
        self._pending_joint_reference = None
        twist_setter = getattr(self._ik_controller, "set_free_tool_twist", None)
        if twist_setter is not None:
            twist_setter(getattr(self, "_pending_free_tool_twist", False))
        self._pending_free_tool_twist = False
        super().process_actions(actions)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._joint_position_target = None
        self._pending_joint_position_target = None
        self._pending_joint_reference = None
        setter = getattr(self._ik_controller, "set_joint_reference", None)
        if setter is not None:
            setter(None)
        self._pending_free_tool_twist = False
        twist_setter = getattr(self._ik_controller, "set_free_tool_twist", None)
        if twist_setter is not None:
            twist_setter(False)

    @property
    def jacobian_w(self):
        raw = super().jacobian_w
        if getattr(self, "use_recorded_com_jacobian", False):
            # Explicit compatibility profile for pre-v67 recorded actions.
            # This changes only the decoder, never PhysX or object states.
            return raw
        # PhysX returns the Jacobian at the body's COM in this runtime. The
        # inherited pose reader uses body_link_pos_w. The pad/stem changes the
        # hand COM, so using the raw linear rows introduces a rotational lever
        # arm that is absent from the controlled point.
        offset_w = math_utils.quat_apply(
            self._asset.data.body_link_quat_w[:, self._body_idx],
            self._asset.data.body_com_pos_b[:, self._body_idx],
        )
        return com_to_link_jacobian(raw, offset_w)
