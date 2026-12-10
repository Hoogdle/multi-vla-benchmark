"""Dependency-light CoverObjects tests. Never write datasets or checkpoints."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
GROOT = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
sys.path.insert(0, str(GROOT))
from CoverObjects_FourAgents_v2.task_contract import (
    AGENTS, MemoryBank, SCHEMA, SHAPES, TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE, STATE_DIM, ACTION_DIM,
    TRAINING_ACTION_DIM,
)
from CoverObjects_FourAgents_v2.qwen_coordinator import validate_decision
from CoverObjects_FourAgents_v2 import paths
from CoverObjects_FourAgents_v2.dataset_contract import validate_manifest


def decision(memory):
    return dict(schema=SCHEMA, stage_id=memory.stage_id, decision="approve", object_shape="rectangle",
                cover_shape="rectangle", reason="Current images show the required state.", evidence={
                    "matching_shapes": True, "object_centered": True, "object_stable": True,
                    "south_clear": True, "cover_seated": True, "all_clear": True})


class ContractTests(unittest.TestCase):
    def test_corner_load_gate_excludes_other_cargo_frame_and_old_contacts(self):
        from CoverObjects_FourAgents_v2.teacher_contacts import object_finger_loads
        robot="/World/RobotSouthLeft/"
        pairs={"object_left":dict(step=99,force_n=3.,actors=["/Object",robot+"panda_leftfinger"]),
               "frame_right":dict(step=99,force_n=50.,actors=["/Frame",robot+"panda_rightfinger"]),
               "cover_right":dict(step=99,force_n=20.,actors=["/Cover",robot+"panda_rightfinger"]),
               "old_object_right":dict(step=94,force_n=30.,actors=["/Object",robot+"panda_rightfinger"])}
        self.assertEqual(object_finger_loads(pairs,"/Object","RobotSouthLeft",100),[3.,0.])
        pairs["current_object_right"]=dict(step=100,force_n=4.,actors=[robot+"panda_rightfinger","/Object"])
        self.assertEqual(object_finger_loads(pairs,"/Object","RobotSouthLeft",100),[3.,4.])

    def test_convex_clearance_detects_crossing_without_contained_vertices(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from CoverObjects_FourAgents_v2.teacher_contacts import convex_separation
        signs=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
        a=signs*[1.,.1,.1]
        b=signs*[.1,1.,.1]
        self.assertFalse(np.any(np.all(np.abs(a)<=[.1,1.,.1],axis=1)))
        self.assertFalse(np.any(np.all(np.abs(b)<=[1.,.1,.1],axis=1)))
        self.assertAlmostEqual(convex_separation(a,b),-.2,places=7)
        b=b+[0.,0.,.25]
        self.assertAlmostEqual(convex_separation(a,b),.05,places=7)
        r=Rotation.from_euler("xyz",[.3,.7,-.2]).as_matrix()
        self.assertAlmostEqual(convex_separation(a@r.T+[2.,3.,4.],b@r.T+[2.,3.,4.]),.05,places=7)

    def test_two_closeups_keep_distinct_views_and_reject_mismatched_shapes(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        c=HandoffQwenCoordinator("unused","unused",handoff_endpoint="cover",handoff_model="cover",
            inspect_crops=True,object_closeup=True,cover_closeup=True)
        views={"external_north":np.zeros((448,448,3),dtype=np.uint8),
               "object_inspection":np.full((448,448,3),127,dtype=np.uint8),
               "cover_inspection":np.full((448,448,3),255,dtype=np.uint8)}
        with patch.object(c,"_image",return_value={"type":"text","text":"image"}) as encode, patch.object(
                c,"_request",side_effect=[
                    '{"outline":"triangle","explanation":"Three upper edges."}',
                    '{"outline":"rectangle","explanation":"Four opening edges."}',
                    '{"decision":"reject","matching_shapes":false,"reason":"Different outlines."}']):
            value=c.decide(views,MemoryBank(),frame=10)
        self.assertEqual(value["decision"],"reject")
        self.assertIs(encode.call_args_list[0].args[0],views["object_inspection"])
        self.assertIs(encode.call_args_list[1].args[0],views["cover_inspection"])
        self.assertEqual(encode.call_args_list[1].args[1],(0,0,448,448))
        self.assertEqual(c.last_audit["visual_inputs"]["cover"]["camera"],"cover_inspection")
        with patch.object(c,"_request") as request:
            with self.assertRaisesRegex(ValueError,"Cover closeup inspection requires its camera"):
                c.decide({k:v for k,v in views.items() if k!="cover_inspection"},MemoryBank(),frame=11)
            request.assert_not_called()

    def test_object_closeup_routes_only_object_visual_input(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator,INSPECTION_CROPS
        c=HandoffQwenCoordinator("unused","unused",handoff_endpoint="cover",handoff_model="cover",
            inspect_crops=True,object_endpoint="object",object_model="object",object_closeup=True)
        views={"external_north":np.zeros((448,448,3),dtype=np.uint8),
               "object_inspection":np.full((448,448,3),127,dtype=np.uint8)}
        with patch.object(c,"_image",return_value={"type":"text","text":"image"}) as encode, patch.object(
                c,"_request",side_effect=[
                    '{"outline":"triangle","explanation":"Three upper edges."}',
                    '{"outline":"triangle","explanation":"Three opening edges."}',
                    '{"decision":"approve","matching_shapes":true,"reason":"Both triangular."}']):
            value=c.decide(views,MemoryBank(),frame=10)
        self.assertEqual(value["decision"],"approve")
        self.assertIs(encode.call_args_list[0].args[0],views["object_inspection"])
        self.assertEqual(encode.call_args_list[0].args[1],(0,0,448,448))
        self.assertIs(encode.call_args_list[1].args[0],views["external_north"])
        self.assertEqual(encode.call_args_list[1].args[1],INSPECTION_CROPS["cover"])
        self.assertEqual(c.last_audit["visual_inputs"]["object"]["camera"],"object_inspection")

    def test_object_closeup_never_falls_back_to_a_distant_view(self):
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        c=HandoffQwenCoordinator("unused","unused",handoff_endpoint="cover",handoff_model="cover",
            inspect_crops=True,object_closeup=True)
        with patch.object(c,"_request") as request:
            with self.assertRaisesRegex(ValueError,"requires its camera"):
                c.decide({"external_north":None},MemoryBank(),frame=10)
            request.assert_not_called()

    def test_final_closeup_requires_same_episode_history_and_copies_pixels(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.final_coordinator import FinalQwenCoordinator
        images = {name:np.zeros((448,448,3),dtype=np.uint8)
                  for name in ("external_north","external_south","assembly_inspection")}
        memory = MemoryBank(episode_id=12,phase="verify_cover",stage_id=4)
        with patch("CoverObjects_FourAgents_v2.final_coordinator.load_reference",return_value=([],{"episode_id":9})):
            c = FinalQwenCoordinator("unused","unused",handoff_endpoint="seven",handoff_model="seven",
                final_endpoint="three",final_model="three",final_reference="unused")
        with patch.object(c,"_request") as request:
            for history in (None,dict(episode_id=11,frame=5,pixels=images["assembly_inspection"]),
                            dict(episode_id=12,frame=20,pixels=images["assembly_inspection"])):
                c.assembly_history = history
                with self.assertRaisesRegex(ValueError,"earlier handoff imagery"):
                    c.decide(images,memory,frame=20)
            request.assert_not_called()
        memory.phase,memory.stage_id = "verify_object",2
        with patch("CoverObjects_FourAgents_v2.final_coordinator.HandoffQwenCoordinator.decide",
                   return_value={"decision":"approve"}):
            c.decide(images,memory,frame=10)
        images["assembly_inspection"].fill(100)
        self.assertEqual(int(c.assembly_history["pixels"].max()),0)
        memory.phase,memory.stage_id = "verify_cover",4
        with patch.object(c,"_request",side_effect=[
                '{"cover_seated":"unknown","all_clear":true,"decision":"wait","reason":"Ambiguous rim."}',
                'No, the supply is empty.',
                '{"decision":"wait","reason":"Need clearer evidence."}']):
            self.assertEqual(c.decide(images,memory,frame=20)["decision"],"wait")
        self.assertEqual(c.last_audit["visual_inputs"]["assembly"]["history_frame"],10)

    def test_final_reasoning_preserves_wait_and_rejects_supply_contradiction(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.final_coordinator import FinalQwenCoordinator
        images = {name:np.zeros((448,448,3),dtype=np.uint8) for name in ("external_north","external_south")}
        memory = MemoryBank(episode_id=12,phase="verify_cover",stage_id=4)
        with patch("CoverObjects_FourAgents_v2.final_coordinator.load_reference",return_value=([],{"episode_id":9})):
            coordinator = FinalQwenCoordinator("unused","unused",handoff_endpoint="seven",handoff_model="seven",
                final_endpoint="three",final_model="three",final_reference="unused")
        # A visually complete proposal cannot overrule a cover still at supply.
        with patch.object(coordinator,"_request",side_effect=[
                '{"cover_seated":true,"all_clear":true,"decision":"approve","reason":"A visible rim."}',
                'Yes, a hollow container remains.',
                '{"decision":"approve","reason":"Proceed."}']):
            with self.assertRaisesRegex(ValueError,"contradicts the supply"):
                coordinator.decide(images,memory,frame=10)
        # Even true findings must preserve the final model's explicit wait.
        with patch.object(coordinator,"_request",side_effect=[
                '{"cover_seated":true,"all_clear":true,"decision":"approve","reason":"A visible rim."}',
                'No, the supply is empty.',
                '{"decision":"wait","reason":"Need another observation."}']):
            self.assertEqual(coordinator.decide(images,memory,frame=11)["decision"],"wait")
        with self.assertRaisesRegex(ValueError,"fresh"):
            coordinator.decide(images,memory,frame=11)

    def test_final_reasoning_does_not_override_assembly_wait_or_reuse_reference(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.final_coordinator import FinalQwenCoordinator
        images = {name:np.zeros((448,448,3),dtype=np.uint8) for name in ("external_north","external_south")}
        memory = MemoryBank(episode_id=12,phase="verify_cover",stage_id=4)
        with patch("CoverObjects_FourAgents_v2.final_coordinator.load_reference",return_value=([],{"episode_id":9})):
            coordinator = FinalQwenCoordinator("unused","unused",handoff_endpoint="seven",handoff_model="seven",
                final_endpoint="three",final_model="three",final_reference="unused")
        with patch.object(coordinator,"_request",side_effect=[
                '{"cover_seated":true,"all_clear":true,"decision":"wait","reason":"Ambiguous fit."}',
                'No, the supply is empty.',
                '{"decision":"approve","reason":"Proceed."}']):
            with self.assertRaisesRegex(ValueError,"assembly verdict"):
                coordinator.decide(images,memory,frame=10)
        memory.episode_id = 9
        with self.assertRaisesRegex(ValueError,"itself"):
            coordinator.decide(images,memory,frame=12)

    def test_separate_object_model_preserves_role_routing(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank()
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="cover-service",handoff_model="cover-model",
                                  inspect_crops=True,object_endpoint="object-service",object_model="object-model")
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        with patch.object(c,"_request",side_effect=[
                '{"outline":"triangle","explanation":"Three top edges."}',
                '{"outline":"triangle","explanation":"Three opening edges."}',
                '{"decision":"approve","matching_shapes":true,"reason":"Both triangular."}']) as request:
            value = c.decide(views,m,frame=10)
        self.assertEqual(value["decision"],"approve")
        self.assertEqual(request.call_args_list[0].kwargs,{"endpoint":"object-service","model":"object-model"})
        self.assertEqual(request.call_args_list[1].kwargs,{})
        self.assertEqual(request.call_args_list[2].kwargs,{})
        self.assertEqual(c.last_audit["visual_models"],{"object":"object-model","cover":"cover-model"})

    def test_inspection_crops_reject_mismatched_approval(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank()
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="unused",handoff_model="test",inspect_crops=True)
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        with patch.object(c,"_request",side_effect=[
                '{"outline":"circle","explanation":"Round upper face."}',
                '{"outline":"triangle","explanation":"Three sides."}',
                '{"decision":"approve","matching_shapes":true,"reason":"Match."}']):
            with self.assertRaisesRegex(ValueError,"visibly matching"):
                c.decide(views,m,frame=10)

    def test_inspection_crops_preserve_wait_for_matching_outlines(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank()
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="unused",handoff_model="test",inspect_crops=True)
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        with patch.object(c,"_request",side_effect=[
                '{"outline":"circle","explanation":"Round upper face."}',
                '{"outline":"circle","explanation":"Round opening."}',
                '{"decision":"wait","matching_shapes":true,"reason":"Another view required."}']):
            value = c.decide(views,m,frame=10)
        self.assertEqual(value["decision"],"wait")
        self.assertEqual(value["object_shape"],"cylinder")
        self.assertIsNotNone(c.last_audit)

    def test_handoff_preserves_model_wait_and_requires_fresh_frames(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank(phase="verify_object",stage_id=2)
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="unused",handoff_model="test")
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        with patch.object(c,"_request",side_effect=["Yes. Centered.","Yes. Stable.","Yes. Clear.",
                          '{"decision":"wait","reason":"Additional observation requested."}']):
            response = c.decide(views,m,frame=10,previous_images=views,elapsed_seconds=.5)
        self.assertEqual(response["decision"],"wait")
        self.assertEqual(response["stage_id"],2)
        self.assertTrue(response["evidence"]["south_clear"])
        with self.assertRaisesRegex(ValueError,"fresh"):
            c.decide(views,m,frame=10,previous_images=views,elapsed_seconds=.5)

    def test_handoff_cannot_approve_unknown_visual_evidence(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank(phase="verify_object",stage_id=2)
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="unused",handoff_model="test")
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        with patch.object(c,"_request",side_effect=["Unknown.","Yes.","Yes.",'{"decision":"approve","reason":"Proceed."}']):
            with self.assertRaisesRegex(ValueError,"contradicts"):
                c.decide(views,m,frame=10,previous_images=views,elapsed_seconds=.5)

    def test_handoff_rejects_stage_changed_during_model_request(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
        m = MemoryBank(phase="verify_object",stage_id=2)
        c = HandoffQwenCoordinator("unused","unused",handoff_endpoint="unused",handoff_model="test")
        views = {"external_north":np.zeros((448,448,3),dtype=np.uint8)}
        calls = []
        def request(*args):
            calls.append(args)
            if len(calls)<4:
                return "Yes."
            m.stage_id += 1
            return '{"decision":"approve","reason":"Proceed."}'
        with patch.object(c,"_request",side_effect=request):
            with self.assertRaisesRegex(ValueError,"Stale"):
                c.decide(views,m,frame=10,previous_images=views,elapsed_seconds=.5)

    def test_bounded_pose_step_uses_available_joint_and_recovers_outside_reserve(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.teacher_kinematics import bounded_pose_step
        # Both joints move the same TCP coordinate. The first is at its
        # upper limit; clipping an unconstrained equal split loses half the motion.
        step = bounded_pose_step([[1.,1.]],[.04],[1.,0.],[-1.,-1.],[1.,1.])
        self.assertAlmostEqual(float(step[0]),0.,places=8)
        self.assertLess(abs(float(step.sum())-.04),1e-4)
        self.assertLessEqual(float(np.abs(step).max()),.04)
        # If a new reserve is already exceeded, recovery is still bounded.
        step = bounded_pose_step(np.eye(2),[.1,.1],[1.2,0.],[-1.,-1.],[1.,1.])
        self.assertAlmostEqual(float(step[0]),-.04,places=8)
        self.assertLessEqual(float(np.abs(step).max()),.04)

    def test_shoulder_wrist_model_detects_observed_triangle_collision(self):
        try:
            from CoverObjects_FourAgents_v2.teacher_kinematics import PandaKinematics
        except ImportError:
            self.skipTest("Kinematics check requires the server's SciPy environment")
        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
        if not descriptor.is_file():
            self.skipTest("Installed Isaac robot collision model is required")
        model = PandaKinematics()
        model.filter_shoulder_wrist_collision(descriptor)
        home = [-.65,-.569,0.,-2.81,0.,3.037,.741]
        # Recorded triangle approach contacted panda_link1 and panda_link5.
        collided = [-.219413,-1.729387,-1.444860,-2.952041,-1.047907,2.966908,.457681]
        self.assertGreater(model.shoulder_wrist_clearances(home).min(),.1)
        self.assertLess(model.shoulder_wrist_clearances(collided).min(),.005)

    def test_rectangle_regrasp_detects_link2_link5_contact_missed_by_default_pair(self):
        try:
            from CoverObjects_FourAgents_v2.teacher_kinematics import PandaKinematics
        except ImportError:
            self.skipTest("Robot collision checks require the server's SciPy environment")
        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
        if not descriptor.exists():
            self.skipTest("Installed Isaac robot collision model is required")
        # Measured configuration at the 20.8 N link2/link5 impact in
        # full_rectangle_source_align_005; link1/link5 was still separated.
        collided = [.267134,-1.157708,.717516,-3.035363,-1.633847,2.669794,.028337]
        model = PandaKinematics()
        model.filter_shoulder_wrist_collision(descriptor)
        self.assertGreater(model.shoulder_wrist_clearances(collided).min(),.02)
        model.filter_shoulder_wrist_collision(descriptor,pairs=((1,5),(2,5)))
        self.assertLess(model.shoulder_wrist_clearances(collided).min(),0.)
        with self.assertRaisesRegex(ValueError,"nonadjacent"):
            model.filter_shoulder_wrist_collision(descriptor,pairs=((2,3),))

    def test_obstacle_clearance_uses_world_transform_and_detects_frame_contact(self):
        try:
            import numpy as np
            from CoverObjects_FourAgents_v2.teacher_kinematics import PandaKinematics
        except ImportError:
            self.skipTest("Obstacle geometry check requires the server's SciPy environment")
        model = PandaKinematics()
        # A synthetic joint-centred sphere gives analytical signed distances,
        # including penetration inside a box and rotation of the robot base.
        model.obstacle_spheres = {1:[dict(center=[0.,0.,0.],radius=.1)]}
        model.obstacle_boxes = np.array([[[1.,-1.,-1.],[2.,1.,1.]]])
        model.obstacle_base_position = np.zeros(3)
        model.obstacle_base_rotation = np.eye(3)
        self.assertAlmostEqual(float(model.obstacle_clearances(np.zeros(7))[0]),.9)
        model.obstacle_base_position[0] = 1.5
        self.assertAlmostEqual(float(model.obstacle_clearances(np.zeros(7))[0]),-.6)
        model.obstacle_base_position[0] = 0.
        model.obstacle_spheres[1][0]["center"] = [1.,0.,0.]
        model.obstacle_base_rotation = np.diag([-1.,-1.,1.])
        self.assertAlmostEqual(float(model.obstacle_clearances(np.zeros(7))[0]),1.9)
        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
        if not descriptor.is_file():
            self.skipTest("Installed Isaac robot collision model is required for recorded-pose regression")
        # full_rectangle_face_019: link6 contacted the central conveyor frame.
        boxes = [[[-2.700576,-.345277,0.],[-1.000574,.345295,1.155475]]]
        model.filter_obstacle_boxes(descriptor,boxes,[-1.25517,-.44721,.7],np.diag([-1.,-1.,1.]))
        self.assertLess(model.obstacle_clearances([.812153,.22489,-.995768,-2.659435,2.046995,1.556628,1.179666]).min(),0.)
        self.assertGreater(model.obstacle_clearances([.65,-.569,0.,-2.81,0.,3.037,.741]).min(),.1)

    def test_obstacle_clearance_supports_fixed_joint_hand_frame(self):
        try:
            import numpy as np
            import tempfile
            from CoverObjects_FourAgents_v2.teacher_kinematics import PandaKinematics
        except ImportError:
            self.skipTest("Hand collision check requires NumPy/SciPy")
        descriptor_text = """collision_spheres:
  - panda_link6:
      - {center: [0.0, 0.0, 0.0], radius: 0.01}
  - panda_link7:
      - {center: [0.0, 0.0, 0.0], radius: 0.01}
  - panda_hand:
      - {center: [0.0, 0.0, 0.0], radius: 0.01}
"""
        with tempfile.TemporaryDirectory() as temporary:
            descriptor = Path(temporary) / "robot_descriptor.yaml"
            descriptor.write_text(descriptor_text)
            model = PandaKinematics()
            model.filter_obstacle_boxes(descriptor, [[[-10., -10., -10.], [10., 10., 10.]]],
                                        np.zeros(3), np.eye(3), links=(6, 7, "hand"),
                                        hand_boxes=[[[-1., -1., -1.], [1., 1., 1.]]])
            self.assertEqual(set(model.obstacle_spheres), {6, 7, 9})
            clearances = model.obstacle_clearances(np.zeros(7))
            self.assertEqual(clearances.shape, (3,))
            self.assertTrue(np.all(clearances < 0.))
            with self.assertRaisesRegex(ValueError, "Hand-specific"):
                model.filter_obstacle_boxes(descriptor, [[[-1., -1., -1.], [1., 1., 1.]]],
                                            np.zeros(3), np.eye(3), links=(7,),
                                            hand_boxes=[[[-1., -1., -1.], [1., 1., 1.]]])
        with self.assertRaisesRegex(ValueError, "links 1..7"):
            model.filter_obstacle_boxes(descriptor, [[[-1., -1., -1.], [1., 1., 1.]]],
                                        np.zeros(3), np.eye(3), links=(8,))

    def test_hand_rail_screen_separates_success_from_observed_frame_impact(self):
        try:
            import numpy as np
            from CoverObjects_FourAgents_v2.teacher_kinematics import (
                PandaKinematics, conveyor_side_rail_top_boxes)
        except ImportError:
            self.skipTest("Recorded hand collision regression requires NumPy/SciPy")
        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
        if not descriptor.is_file():
            self.skipTest("Installed Isaac robot collision model is required")
        south_frames = [
            [[-2.1452768393,-1.9292293774,-.2],[-1.4547055043,-1.3892286731,.9554745072]],
            [[-2.1452768208,-1.3892277899,-.2],[-1.4547054858,-.8492270856,.9554745072]],
            [[-2.1452768023,-.8492262024,-.2],[-1.4547054674,-.3092254982,.9554745072]],
        ]
        rails = conveyor_side_rail_top_boxes(south_frames)
        success_q = [-.1148323509,-1.1148897786,-1.4869986414,-2.8333361556,
                     -.1215159544,2.5972826318,-.7141748931]
        failure_q = [.5221436125,-.0250301580,.5697941199,-2.4908213788,
                     -1.4592952718,2.1922164228,-.0132568692]
        success = PandaKinematics()
        success.filter_obstacle_boxes(descriptor,south_frames,[-2.19496,-.44721,.70],np.eye(3),
                                      links=("hand",),hand_boxes=rails)
        failure = PandaKinematics()
        failure.filter_obstacle_boxes(descriptor,south_frames,[-1.25517,-.44721,.70],
                                      np.diag([-1.,-1.,1.]),links=("hand",),hand_boxes=rails)
        self.assertGreater(success.obstacle_clearances(success_q).min(),.005)
        self.assertLess(failure.obstacle_clearances(failure_q).min(),.005)

    def test_force_balance_relieves_the_more_loaded_finger(self):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
        except ImportError:
            self.skipTest("Contact feedback check runs in the server's NumPy/SciPy environment")
        from CoverObjects_FourAgents_v2.teacher_contacts import FingerForceBalance
        fingers = [np.array([[0.,.04,.008]]),np.array([[0.,-.04,.008]])]
        rotation = Rotation.from_euler("y",90,degrees=True).as_matrix()
        normal = np.array([1.,0,0])
        balance = FingerForceBalance(fingers,rotation,normal)
        _,changed = balance.update(np.zeros(3),rotation,[[-8.,0,0],[-2.,0,0]])
        self.assertLess(float((fingers[0]@changed.T@normal)[0]-(fingers[1]@changed.T@normal)[0]),0.)
        before = balance.compression
        balance.update(np.zeros(3),rotation,[[-1.,0,0],[-1.,0,0]])
        self.assertGreater(balance.compression,before)
        before = balance.compression
        balance.update(np.zeros(3),rotation,[[-15.,0,0],[-15.,0,0]])
        self.assertLess(balance.compression,before)
        for _ in range(200):
            balance.update(np.zeros(3),rotation,[[0.,0,0],[0.,0,0]])
        self.assertLessEqual(balance.compression,.015)

    def test_calibrated_wrist_motion_starts_at_loaded_pose_and_preserves_contact_plane(self):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
        except ImportError:
            self.skipTest("Calibrated wrist geometry requires the server's SciPy environment")
        from CoverObjects_FourAgents_v2.teacher_contacts import calibrated_finger_plane_motion
        fingers = [np.array([[0.,.04,.008]]),np.array([[0.,-.04,.012]])]
        initial = (Rotation.from_euler("z",15,degrees=True).as_matrix()
                   @Rotation.from_euler("y",90,degrees=True).as_matrix())
        position = np.array([.3,-.2,.8])
        contact = position+np.array([.01,0.,0.])
        args = (fingers,position,initial,np.array([1.,0.,0.]),contact)
        p0,r0,report = calibrated_finger_plane_motion(*args,initial)
        np.testing.assert_allclose(p0,position,atol=1e-12)
        np.testing.assert_allclose(r0,initial,atol=1e-12)
        self.assertGreater(report["initial_plan_shift_m"],1e-4)
        normal = np.asarray(report["normal"])
        plane = float(((fingers[0]@r0.T+p0)@normal).max())
        for angle in (.001,.1,.3):
            candidate = initial@Rotation.from_euler("z",angle).as_matrix()
            point,frame,actual = calibrated_finger_plane_motion(*args,candidate)
            np.testing.assert_allclose(actual["normal"],normal,atol=1e-12)
            for finger in fingers:
                self.assertAlmostEqual(float(((finger@frame.T+point)@normal).max()),plane,places=10)

    def test_pitched_tool_preserves_horizontal_grasp_normal(self):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
        except ImportError:
            self.skipTest("Contact geometry check runs in the server's NumPy/SciPy environment")
        from CoverObjects_FourAgents_v2.teacher_contacts import horizontal_grasp_axis
        yaw = Rotation.from_euler("z",.37).as_matrix()
        for pitch in (30.,45.,60.,90.):
            tool = yaw@Rotation.from_euler("y",pitch,degrees=True).as_matrix()
            np.testing.assert_allclose(horizontal_grasp_axis(tool),[np.cos(.37),np.sin(.37),0.],atol=1e-12)
        with self.assertRaises(ValueError):
            horizontal_grasp_axis(np.eye(3))

    def test_pitched_asymmetric_fingers_share_wall_plane(self):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
        except ImportError:
            self.skipTest("Contact geometry check runs in the server's NumPy/SciPy environment")
        from CoverObjects_FourAgents_v2.teacher_contacts import paired_finger_plane
        corners = np.array([[x,y,z] for x in (-.005,.005) for y in (-.005,.005) for z in (-.005,.005)])
        fingers = [corners+[.012,.04,.008],corners+[-.012,-.04,.008]]
        normal,contact = np.array([1.,0,0]),np.array([-.2,.1,1.])
        for roll in (0.,15.,30.):
            with self.subTest(roll=roll):
                orientation = (Rotation.from_euler("y",140,degrees=True).as_matrix()
                               @Rotation.from_euler("z",roll,degrees=True).as_matrix())
                tcp,rotation,report = paired_finger_plane(fingers,orientation,normal,contact)
                for points in fingers:
                    world = points @ rotation.T + tcp
                    self.assertAlmostEqual(float((world@normal).max()),float(contact@normal),places=8)
                self.assertAlmostEqual(float(rotation[2,2]),float(orientation[2,2]),places=8)
                self.assertGreater(abs(report["yaw_correction_deg"]),1.)

    def test_prism_vertex_contacts_and_vertical_clipping(self):
        try:
            import numpy as np
            from CoverObjects_FourAgents_v2.teacher_contacts import prism_fingertip_pose
        except ImportError:
            self.skipTest("Prism contact geometry requires the server's SciPy environment")
        width = .225/np.sqrt(3.)
        prism = np.array([[x,y,z] for y in (0.,.3)
                          for x,z in ((-.15,0.),(.075,-width),(.075,width))])
        corners = np.array([[x,y,z] for x in (-.002,.002) for y in (-.008,.008)
                            for z in (-.003,.003)])
        fingers = [corners+[0,0,-.006],corners+[0,0,.006]]
        pose,report = prism_fingertip_pose(prism,fingers,np.eye(3),[1,0,0],[-.16,.25,0])
        # Analytic intersection: the two inner box corners meet the sloping
        # prism walls 3 mm from the vertex centerline.
        np.testing.assert_allclose(pose,[-.15+np.sqrt(3.)*.003-.002,.25,0],atol=1e-8)
        self.assertAlmostEqual(report["contact_depth_derivative"],-2*np.sqrt(3.),places=7)
        # A compliant pair of actual triangular wall slopes must converge
        # from either side of the vertex, including a rotated world frame.
        from CoverObjects_FourAgents_v2.teacher_contacts import PrismVertexForceBalance
        from scipy.spatial.transform import Rotation
        rotation = Rotation.from_euler("xyz",[90,0,37],degrees=True).as_matrix()
        normal = rotation@np.array([1.,0.,0.])
        tangent = rotation@np.asarray(report["transverse_direction"])
        for miscentering in (-.002,.002):
            balance = PrismVertexForceBalance(fingers,rotation,normal,tangent,
                                               report["contact_depth_derivative"])
            point = np.zeros(3)
            for _ in range(200):
                t = miscentering+float(point@tangent)
                magnitudes = np.maximum(0.,[5.+1000*np.sqrt(3.)*t,5.-1000*np.sqrt(3.)*t])
                point = balance.balance_position(np.zeros(3),rotation,magnitudes[:,None]*normal)
            self.assertLess(abs(miscentering+float(point@tangent)),1e-6)
            self.assertLessEqual(np.linalg.norm(point),.005)
        elevated = [fingers[0],fingers[1]+[0,.02,0]]
        with self.assertRaisesRegex(ValueError,"within the prism height"):
            prism_fingertip_pose(prism,elevated,np.eye(3),[1,0,0],[-.16,.29,0])

    def test_triangle_clearance_and_exterior(self):
        try:
            import numpy as np
            from scipy.spatial import ConvexHull
        except ImportError:
            self.skipTest("Geometry check runs in the server's NumPy/SciPy environment")
        from CoverObjects_FourAgents_v2.asset_conversion import read_obj, triangle_clearance_vertices
        root = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/CoverObjects_FourAgents_v2/assets"
        original = np.asarray(read_obj(root/"TriangleCase.obj")[0])
        obj = np.asarray(read_obj(root/"TriangleObject.obj")[0])
        changed = np.asarray(triangle_clearance_vertices(original,obj))
        np.testing.assert_array_equal(original[:,1],changed[:,1])
        planar = np.unique(original[:,[0,2]],axis=0)
        outer = planar[ConvexHull(planar).vertices]
        for index,point in enumerate(original[:,[0,2]]):
            if any(np.array_equal(point,p) for p in outer):
                np.testing.assert_array_equal(original[index],changed[index])
        planar = np.unique(changed[:,[0,2]],axis=0)*.25
        outer_ids = ConvexHull(planar).vertices
        inner = planar[[i for i in range(len(planar)) if i not in outer_ids]]
        planes = ConvexHull(inner).equations
        clearance = -(obj[:,[0,2]]*.25@planes[:,:2].T+planes[:,2]).max(axis=0)
        np.testing.assert_allclose(clearance,.002,atol=1e-10)

    def test_dimensions(self):
        self.assertEqual(STATE_DIM, 26)
        self.assertEqual(ACTION_DIM, 10)
        self.assertEqual(len(MemoryBank().observation()), 17)

    def test_all_source_meshes_parse_without_geometry_loss(self):
        from CoverObjects_FourAgents_v2.asset_conversion import read_obj
        root = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/CoverObjects_FourAgents_v2/assets"
        for path in root.rglob("*.obj"):
            vertices, counts, indices, normals = read_obj(path)
            self.assertEqual(sum(counts), len(indices))
            self.assertEqual(len(vertices), sum(line.startswith("v ") for line in path.read_text().splitlines()))
            self.assertGreater(len(vertices), 0)

    def test_four_agent_handoff_and_dispatch(self):
        memory = MemoryBank()
        memory.accept_visual_decision(stage_id=0, decision="approve")
        self.assertEqual(memory.active_agents, AGENTS[2:])
        for agent in AGENTS[2:]:
            memory.publish(agent, stage_id=1, ready=True, clear=False, done=True)
        self.assertFalse(memory.request_verification())
        for agent in AGENTS[2:]:
            memory.publish(agent, stage_id=1, ready=True, clear=True, done=True)
        self.assertTrue(memory.request_verification())
        self.assertEqual(memory.active_agents, ())
        self.assertFalse(any(memory.ready.values()))
        memory.accept_visual_decision(stage_id=2, decision="approve")
        self.assertEqual(memory.active_agents, AGENTS[:2])
        for agent in AGENTS[:2]:
            memory.publish(agent, stage_id=3, ready=True, clear=True, done=True)
        self.assertTrue(memory.request_verification())
        memory.accept_visual_decision(stage_id=4, decision="approve")
        self.assertEqual(memory.active_agents, ("north_left",))
        with self.assertRaises(ValueError):
            memory.complete_dispatch(button_pressed=True, assembly_exited_intact=False)
        memory.complete_dispatch(button_pressed=True, assembly_exited_intact=True)
        self.assertEqual(memory.phase, "done")

    def test_stale_messages_rejected(self):
        memory = MemoryBank()
        memory.accept_visual_decision(stage_id=0, decision="approve")
        with self.assertRaises(ValueError):
            memory.publish("south_left", stage_id=0, ready=True, clear=True, done=True)
        with self.assertRaises(ValueError):
            memory.accept_visual_decision(stage_id=0, decision="approve")

    def test_inactive_cannot_claim_ready(self):
        memory = MemoryBank()
        memory.accept_visual_decision(stage_id=0, decision="approve")
        memory.publish("north_left", stage_id=1, ready=True, clear=True, done=True)
        self.assertFalse(memory.ready["north_left"])
        self.assertFalse(memory.done["north_left"])

    def test_qwen_unknown_is_not_approval(self):
        memory = MemoryBank(phase="verify_cover")
        response = decision(memory)
        response["evidence"]["cover_seated"] = "unknown"
        with self.assertRaises(ValueError):
            validate_decision(response, memory)
        response["decision"] = "wait"
        validate_decision(response, memory)

    def test_qwen_shape_mismatch(self):
        memory = MemoryBank()
        response = decision(memory)
        response["cover_shape"] = "triangle"
        with self.assertRaises(ValueError):
            validate_decision(response, memory)

    def test_unconfigured_checkout_rejected(self):
        with patch.object(paths, "SERVER_REPO", Path("/nonexistent/mavla-test-isaaclab")):
            with self.assertRaises(RuntimeError):
                paths.artifact_path(paths.RUN_ROOT / "datasets/raw")

    def test_server_cannot_write_outside_run_root(self):
        with patch.object(paths, "checkout_root", return_value=paths.SERVER_REPO):
            with self.assertRaises(ValueError):
                paths.artifact_path("/tmp/coverobjects_dataset")
            with self.assertRaises(ValueError):
                paths.artifact_path(paths.RUN_ROOT / "../another_task")
            self.assertEqual(paths.artifact_path(paths.RUN_ROOT / "logs/check.json"), paths.RUN_ROOT / "logs/check.json")

    def test_dataset_duplicates_and_counts(self):
        manifest = dict(schema=SCHEMA, representation="relative_ee_cartesian_axis_angle_10hz", fps=10,
            state_dim=26, action_dim=10, stored_action_dim=TRAINING_ACTION_DIM,
            ee_label_source="executed_relative_ee_command",native_ee_execution=True,
            ee_delta_frame="robot_base",ee_rotation="axis_angle_rotation_vector_radians",ee_action_scale=.5,
            ee_translation_norm_limit_m=.025,ee_rotation_norm_limit_rad=.12,
            instruction_label_source="recorded_simulator_oracle_phase_instruction",vlm_output_in_vla_dataset=False,
            object_scale=1.0,
            normalization_split="train", agents=list(AGENTS), episodes=[
                dict(episode_id=f"{s}_{i}", shape=s, source_sha256=f"{s}_{i}", spawn_seed=i,
                     success=True, split="train", dispatch_verified=True,
                     source_frames=120, converted_frames=100,
                     dropped_ranges=[dict(phase="cover_assembly",start=10,end=30,frames=20)])
                for s in TRAINING_SHAPES for i in range(DEMONSTRATIONS_PER_SHAPE)],
            temporal_preprocessing=dict(schema="coverobjects_temporal_contract_v2",
                training_phase_guard="stored_last_dimension_not_model_output",
                cross_phase_future_actions="masked_from_loss",
                cover_assembly_physics_settle_frames_removed=20))
        validate_manifest(manifest)
        manifest["episodes"][-1] = manifest["episodes"][-2]
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_training_quota_rejects_legacy_mix_imbalance_and_each_duplicate_identity(self):
        from copy import deepcopy
        from CoverObjects_FourAgents_v2.train_collected import validate_inventory_metadata
        self.assertEqual(SHAPES, ("rectangle", "cylinder", "triangle"))
        self.assertEqual(TRAINING_SHAPES, ("rectangle", "cylinder"))
        self.assertEqual(DEMONSTRATIONS_PER_SHAPE, 20)
        episodes = [dict(episode_id=i, shape="rectangle" if i < 20 else "cylinder",
                         source_sha256=f"source_{i}", spawn_seed=i, success=True,
                         split="train", dispatch_verified=True) for i in range(40)]
        manifest = dict(schema=SCHEMA, representation="relative_ee_cartesian_axis_angle_10hz", fps=10,
            state_dim=STATE_DIM, action_dim=ACTION_DIM, stored_action_dim=TRAINING_ACTION_DIM,
            ee_label_source="executed_relative_ee_command",native_ee_execution=True,
            ee_delta_frame="robot_base",ee_rotation="axis_angle_rotation_vector_radians",ee_action_scale=.5,
            ee_translation_norm_limit_m=.025,ee_rotation_norm_limit_rad=.12,
            instruction_label_source="recorded_simulator_oracle_phase_instruction",vlm_output_in_vla_dataset=False,
            object_scale=1.0,
            normalization_split="train",
            agents=list(AGENTS), episodes=episodes,
            temporal_preprocessing=dict(schema="coverobjects_temporal_contract_v2",
                training_phase_guard="stored_last_dimension_not_model_output",
                cross_phase_future_actions="masked_from_loss",
                cover_assembly_physics_settle_frames_removed=20))

        def validate_both(candidate):
            validate_manifest(manifest | {"episodes": candidate})
            metadata = [e | dict(frames=100, schema=SCHEMA, fps=10, object_attachment=False,
                action_representation="relative_ee_cartesian_axis_angle_10hz",
                action_label_source="executed_relative_ee_command",joint_label_source=None,
                result={"task_success_measured": True,"object_scale":1.0}, initialization="belt_matched_feed",
                control_configuration={"physics_dt": .01}) for e in candidate]
            return validate_inventory_metadata(candidate, metadata)

        # Inventory rows must independently agree with complete raw episode metadata.
        episodes = [e | {"frames": 100,"source_frames":120,"converted_frames":100,
                         "dropped_ranges":[dict(phase="cover_assembly",start=10,end=30,frames=20)]}
                    for e in episodes]
        validate_both(episodes)
        cases = {
            "legacy_20_20_20": [dict(episodes[i % 40], episode_id=100+i, source_sha256=f"legacy_{i}", spawn_seed=100+i, shape=SHAPES[i // 20]) for i in range(60)],
            "rectangle19_cylinder21": [e | {"shape": "cylinder"} if i == 19 else e
                                        for i, e in enumerate(episodes)],
            "triangle_mixed_in": episodes[:-1] + [episodes[-1] | {"shape": "triangle"}],
            "only39": episodes[:-1],
        }
        for field in ("episode_id", "source_sha256", "spawn_seed"):
            changed = deepcopy(episodes)
            changed[-1][field] = changed[-2][field]  # Preserve the valid 20/20 shape counts.
            cases[f"duplicate_{field}"] = changed
        for name, candidate in cases.items():
            with self.subTest(case=name, gate="manifest"), self.assertRaises(ValueError):
                validate_manifest(manifest | {"episodes": candidate})
            metadata = [e | dict(schema=SCHEMA, fps=10, object_attachment=False,
                action_representation="relative_ee_cartesian_axis_angle_10hz",
                action_label_source="executed_relative_ee_command",joint_label_source=None,
                result={"task_success_measured": True,"object_scale":1.0}, initialization="belt_matched_feed",
                control_configuration={"physics_dt": .01}) for e in candidate]
            with self.subTest(case=name, gate="inventory"), self.assertRaises(ValueError):
                validate_inventory_metadata(candidate, metadata)

    def test_training_aggregation_checks_inventory_against_episode_metadata(self):
        from copy import deepcopy
        from CoverObjects_FourAgents_v2.train_collected import validate_inventory_metadata
        entries, metadata = [], []
        for index in range(40):
            entry = dict(episode_id=index,shape=TRAINING_SHAPES[index//20],spawn_seed=index,
                         source_sha256=f"source_{index}",frames=100)
            entries.append(entry)
            metadata.append(entry | dict(schema=SCHEMA,fps=10,object_attachment=False,
                action_representation="relative_ee_cartesian_axis_angle_10hz",
                action_label_source="executed_relative_ee_command",joint_label_source=None,
                success=True,dispatch_verified=True,result={"task_success_measured":True,"object_scale":1.0},
                initialization="belt_matched_feed",control_configuration={"physics_dt":.01}))
        validate_inventory_metadata(entries,metadata)
        with self.assertRaisesRegex(ValueError,"40 distinct"):
            validate_inventory_metadata(entries[:17],metadata[:17])
        changed = deepcopy(metadata)
        changed[0]["source_sha256"] = "replaced"
        with self.assertRaisesRegex(ValueError,"disagree"):
            validate_inventory_metadata(entries,changed)
        changed = deepcopy(metadata)
        changed[0]["control_configuration"]["physics_dt"] = .02
        with self.assertRaisesRegex(ValueError,"same initialization and actuator profile"):
            validate_inventory_metadata(entries,changed)

    def test_pi_shared_contract_has_no_isaac_dependency(self):
        path = GROOT.parent / "pi/pi05/CoverObjects_FourAgents_v2/shared.py"
        spec = importlib.util.spec_from_file_location("coverobjects_pi_shared_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.task_contract.AGENTS, AGENTS)
        self.assertEqual(module.task_contract.STATE_DIM, STATE_DIM)
        self.assertEqual(module.task_contract.TRAINING_SHAPES, ("rectangle", "cylinder"))
        self.assertEqual(module.task_contract.DEMONSTRATIONS_PER_SHAPE, 20)


class PolicyTests(unittest.TestCase):
    def test_chunk_timing_and_memory_invalidation(self):
        import numpy as np
        from CoverObjects_FourAgents_v2.four_agent_policy import FourAgentPolicy
        clients = []
        class Client:
            def __init__(self, **kwargs):
                self.calls = 0
                clients.append(self)
            def ping(self): return True
            def set_policy_seed(self, seed): pass
            def close(self): pass
            def get_action(self, request):
                self.calls += 1
                return {"action." + key: np.repeat(np.arange(16)[:, None], dim, axis=1)
                        for key, dim in (("cartesian_translation", 3), ("cartesian_rotation", 3),
                                         ("gripper", 1), ("ready", 1), ("clear", 1), ("done", 1))}
        policy = FourAgentPolicy(dict(zip(AGENTS, range(19001, 19005))), client_factory=Client)
        memory = MemoryBank()
        joints = {a: np.zeros(9) for a in AGENTS}
        images = {k: np.zeros((224, 224, 3), dtype=np.uint8)
                  for k in [*(f"{a}_wrist" for a in AGENTS), "external_north", "external_south"]}
        try:
            for _ in range(5):
                actions = policy.select_action(joints, images, memory, memory.instructions())
                self.assertEqual(actions[AGENTS[0]][0], 0)
            actions = policy.select_action(joints, images, memory, memory.instructions())
            self.assertEqual(actions[AGENTS[0]][0], 1)
            self.assertTrue(all(c.calls == 1 for c in clients))
            memory.accept_visual_decision(stage_id=0, decision="approve")
            policy.select_action(joints, images, memory, memory.instructions())
            self.assertTrue(all(c.calls == 2 for c in clients))
        finally:
            policy.close()


if __name__ == "__main__":
    unittest.main()
