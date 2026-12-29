import mlx.core as mx
import numpy as np
from minidl.layers import ActivationLayer, Dense
from minidl.neural_networks import NeuralNetwork

import minidiff as md


def main():
    model = NeuralNetwork()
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
    model.load_network("out/poisson_pinn.npy")
    # test_ds = md.Tensor(
    #     [
    #         [0.0, 0.5, 0.5],
    #         [0.25, 0.5, 0.5],
    #         [0.5, 0.5, 0.5],
    #         [0.75, 0.5, 0.5],
    #         [1.0, 0.5, 0.5],
    #     ]
    # )

    # pred = model(test_ds).ravel()

    # true = md.prod(
    #     md.sin(md.pi * test_ds),
    #     axis=1,
    # )

    # print("pred:", pred)
    # print("true:", true)
    # print("MSE:", md.mean((pred - true) ** 2))

    N_points = 10000
    x = np.random.rand(N_points)
    y = np.random.rand(N_points)
    z = np.random.rand(N_points)
    ds = md.Tensor(np.vstack((x, y, z)).T)
    u = model(ds).ravel()
    true = md.prod(md.sin(md.pi * ds), axis=1)
    print("solution MSE:", md.mean((u - true) ** 2))
    print("solution MAE:", md.mean(md.abs(u - true)))
    print("prediction MSE:", md.mean(u**2))
    print("true MSE:", md.mean(true**2))


if __name__ == "__main__":
    md.backend.set_backend(md.backend.numpy)
    main()
