"""Runtime requirements for the user's learned motor policy (IK teachers allowed).

This is a motor provenance contract, not a claim that the discrete safety/memory
supervisor or the separate VLM is differentiable through the policy.
"""
import argparse


def prepare_arguments(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--controller', default='groot')
    parser.add_argument('--policy_representation', default='absolute_joint_10hz')
    parser.add_argument('--verify_no_ik_only', action='store_true')
    forbidden = ('expert_completion', 'diagnostic_bounded_ik', 'diagnostic_corrected_tcp_ik',
                 'collision_probe', 'early_button_probe')
    for name in forbidden:
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--smoke_steps', type=int, default=0)
    args, rest = parser.parse_known_args(argv)
    if args.controller != 'groot' or args.policy_representation != 'absolute_joint_10hz':
        raise ValueError('This entry point requires GR00T direct joint actions; Cartesian/IK/expert control is forbidden')
    if any(getattr(args, name) for name in forbidden) or args.smoke_steps:
        raise ValueError('Expert, IK, scripted completion and diagnostic motion are forbidden')
    return rest + ['--controller', 'groot', '--policy_representation', 'absolute_joint_10hz'], args.verify_no_ik_only


def verify_action_terms(manager, arm_type, gripper_type):
    """Check concrete instantiated classes, not potentially misleading config names."""
    expected = {f'{agent}_{part}': cls for agent in ('north', 'south')
                for part, cls in (('arm', arm_type), ('gripper', gripper_type))}
    if set(manager.active_terms) != set(expected):
        raise RuntimeError('Unexpected action terms in learned-only execution')
    report = {}
    for name, cls in expected.items():
        actual = type(manager.get_term(name))
        if actual is not cls:
            raise RuntimeError(f'{name}: expected direct {cls.__name__}, got {actual.__name__}')
        report[name] = f'{actual.__module__}.{actual.__name__}'
    return report


def reject_expert_motion(*args, **kwargs):
    raise RuntimeError('Expert motion/IK fallback is forbidden in learned-only execution')
