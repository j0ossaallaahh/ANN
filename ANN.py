from math import exp

inputs = [0.05, 0.10]
weights = [0.01, 0.08, 0.04, 0.001, 0.18, 0.19, 0.36, 0.06]
bias = [0.5, 0.7]

def activation_Function(x):
    return (exp(x) - exp(-x)) / (exp(x) + exp(-x))   # Tanh

def For_input_layer(inputs, weights, bias):
    
    # Hidden layer
    h3 = inputs[0] * weights[0] + inputs[1] * weights[1] + bias[0]
    h4 = inputs[0] * weights[2] + inputs[1] * weights[3] + bias[0]

    out_h3 = activation_Function(h3)
    out_h4 = activation_Function(h4)
    print("Hidden layer outputs:", out_h3, out_h4)

    # Output layer
    o1 = out_h3 * weights[4] + out_h4 * weights[5] + bias[1]
    o2 = out_h3 * weights[6] + out_h4 * weights[7] + bias[1]

    out_o1 = activation_Function(o1)
    out_o2 = activation_Function(o2)
    print("Output layer outputs:", out_o1, out_o2)

For_input_layer(inputs, weights, bias)