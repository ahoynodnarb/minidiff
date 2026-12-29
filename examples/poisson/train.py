from minidl.layers import ActivationLayer, Dense
from minidl.neural_networks import NeuralNetwork
from minidl.optimizers import AdamW, CosineAnnealingLR

import minidiff as md


# Burgers' equation: du/dt + u * du/dx - v * d^2u/dx^2 = 0
def get_train_resources():
    with md.no_grad():
        # collocation points:
        N_collocation = 5000
        N_boundaries = 500
        N_points = N_collocation + N_boundaries
        x_f = md.rand(N_collocation)
        y_f = md.rand(N_collocation)
        z_f = md.rand(N_collocation)

        # boundary conditions:
        faces = md.randint(0, 6, (N_boundaries,))
        a1 = faces % 3
        a2 = (a1 + 1) % 3
        a3 = (a2 + 1) % 3
        bc_1 = 1 if faces >= 3 else 0
        bc_2 = md.rand(N_boundaries)
        bc_3 = md.rand(N_boundaries)
        u_bc = md.zeros(N_boundaries)

        all_indices = md.permutation(N_points)
        collocation_indices = all_indices[:N_collocation]
        boundary_indices = all_indices[N_collocation:]

        ds = md.zeros((N_points, 3), allow_grad=True)
        ds[collocation_indices, 0] = x_f
        ds[collocation_indices, 1] = y_f
        ds[collocation_indices, 2] = z_f
        ds[boundary_indices, a1] = bc_1
        ds[boundary_indices, a2] = bc_2
        ds[boundary_indices, a3] = bc_3

    def mse_loss(u: md.Tensor) -> md.Tensor:
        u.backward(allow_higher_order=True)
        # we will eventually be calling backward() on the losses, so the gradients themselves
        # will contribute to further downstream gradients hence we need them to track gradients
        dx, dy, dz = ds.grad[collocation_indices].T
        dx.backward(allow_higher_order=True)
        dxx = ds.grad[collocation_indices, 0]
        dy.backward(allow_higher_order=True)
        dyy = ds.grad[collocation_indices, 1]
        dz.backward(allow_higher_order=True)
        dzz = ds.grad[collocation_indices, 2]

        laplacian = dxx + dyy + dzz
        source = (
            -3 * md.pi**2 * md.prod(md.sin(md.pi * ds[collocation_indices]), axis=1)
        )
        residual = laplacian - source

        L_r = md.mean(residual**2)
        L_bc = md.mean((u_bc - u[boundary_indices].ravel()) ** 2)

        print(L_r, L_bc)

        return L_r + 10 * L_bc

    return ds, mse_loss


def train_PINN(model: NeuralNetwork, optimizer, epochs=5000):
    assert model.trainable
    model.setup_layers(optimizer)

    for epoch in range(epochs):
        data, loss_fn = get_train_resources()
        prediction = model(data)
        loss = loss_fn(prediction)
        loss.backward(cleanup_mode="destroy")

        print(f"Epoch #{epoch}: {loss.item()}")
        with md.no_grad():
            model.update_layer_weights()


def main():
    model = NeuralNetwork()
    model.trainable = True
    model.set_layers(
        Dense(32, 3),
        ActivationLayer(md.tanh),
        Dense(32, 32),
        ActivationLayer(md.tanh),
        Dense(32, 32),
        ActivationLayer(md.tanh),
        Dense(32, 32),
        ActivationLayer(md.tanh),
        Dense(1, 32),
    )
    train_PINN(model, AdamW(learning_rate=1e-4))
    model.save_network("out/poisson_pinn.npy")


if __name__ == "__main__":
    main()
