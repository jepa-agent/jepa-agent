"""Explicit viscous drag for this preview's cable (rates in inverse seconds)."""

import warp as wp


@wp.kernel
def cable_drag(
    ids: wp.array[int],
    pose: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vectorf],
    mass: wp.array[float],
    inertia: wp.array[wp.mat33],
    forces: wp.array[wp.spatial_vectorf],
):
    i = ids[wp.tid()]
    rotation = wp.transform_get_rotation(pose[i])
    linear = wp.spatial_top(velocity[i])
    angular = wp.spatial_bottom(velocity[i])
    local_angular = wp.quat_rotate_inv(rotation, angular)
    force = -20.0 * mass[i] * linear
    torque = wp.quat_rotate(rotation, -200.0 * (inertia[i] * local_angular))
    # Warp compiles vector constructors/indexed writes; its Python stubs omit these forms.
    wrench = wp.spatial_vector(force, torque)  # type: ignore[call-overload]
    forces[i] = forces[i] + wrench  # type: ignore[index]


def register(manager):
    model = manager.get_model()
    ids: wp.array[int] = wp.array(
        [i for i, s in enumerate(model.body_label) if "/Cable" in s], dtype=int, device=model.device
    )
    if not len(ids):
        raise RuntimeError("no native cable bodies found for viscous drag")

    def apply(state):
        wp.launch(
            cable_drag,
            dim=len(ids),
            inputs=[
                ids,
                state.body_q,
                state.body_qd,
                model.body_mass,
                model.body_inertia,
                state.body_f,
            ],
            device=model.device,
        )

    manager.register_state_force_callback(apply)
