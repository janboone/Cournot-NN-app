import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

tab1, tab2, tab3 = st.tabs(
    [
        "About & Explanation",
        "Model & Results",
        "PyTorch Neural Network Code"
    ]
)

with tab1:
    st.title("Cournot Oligopoly Nash Equilibrium: Neural Network Approximation")

    st.markdown(r"""
This app demonstrates how a neural network can be used to approximate Nash equilibria in the Cournot oligopoly model with $n$ firms, each with its own cost parameter $c_i$.

### What does this app do?

- **Analytical solution:** For any number of firms $n$, the Nash equilibrium can be computed by solving a system of $n$ linear equations.
- **Neural network approximation:** The app trains a neural network to output the Nash equilibrium quantities for each firm, given the vector of cost parameters $[c_1, ..., c_n]$, by minimizing the squared first order conditions.

### What can you experiment with?

- **Number of hidden layers and nodes:** Increasing these makes the neural network more expressive, but also harder to train. Too few layers/nodes may underfit; too many may overfit or cause optimization issues.
- **Learning rate:** Controls how fast the neural network learns. Too high can cause instability; too low can make training very slow or get stuck.
- **Number of firms ($n$):** As $n$ increases, the Nash equilibrium system becomes higher-dimensional and harder for the neural network to approximate. For $n \geq 4$, the risk of vanishing gradients increases, and the network may predict zero output unless initialized and trained carefully.

### Why can the neural network fail for large $n$?

- **Vanishing gradients:** With more firms, the loss surface becomes more complex and gradients can vanish, especially with deep networks and certain activations.
- **Initialization:** If the network is initialized with biases near zero, it may get stuck predicting zero for all outputs.
- **Training difficulty:** More firms means more equations to satisfy simultaneously, making optimization harder.

**Try adjusting the sliders in the sidebar and click "Calculate" to see how the neural network approximation compares to the analytical solution for different settings!**
    """)

with tab2:
    st.title("Cournot Oligopoly Nash Equilibrium Approximation with PyTorch Neural Network")

    st.markdown(r"""
    ## Model (Generalized to $n$ Firms)

    - **Demand:** $p(x_1, \ldots, x_n) = 1 - \sum_{i=1}^n x_i$
    - **Cost for firm $i$:** $C_i(x_i) = 0.5 \, c_i \, x_i^2$

    Firm $i$ chooses $x_i \geq 0$ to maximize profit:
    $$
    \pi_i(x_1, \ldots, x_n) = x_i \cdot p(x_1, \ldots, x_n) - 0.5 c_i x_i^2 = x_i \left(1 - \sum_{j=1}^n x_j \right) - 0.5 c_i x_i^2
    $$

    ## Analytical Nash Equilibrium (General $n$)

    The first order condition for firm $i$:
    $$
    \frac{\partial \pi_i}{\partial x_i} = 1 - 2x_i - \sum_{j \neq i} x_j - c_i x_i = 0
    $$

    Rearranging:
    $$
    (2 + c_i)x_i + \sum_{j \neq i} x_j = 1
    $$

    This gives a system of $n$ linear equations in $n$ unknowns, which can be written in matrix form as:
    $$
    A \mathbf{x} = \mathbf{1}
    $$
    where $A_{ii} = 2 + c_i$, $A_{ij} = 1$ for $i \neq j$, and $\mathbf{1}$ is a vector of ones.

    The Nash equilibrium quantities are:
    $$
    \mathbf{x}^* = A^{-1} \mathbf{1}
    $$
    """)

    st.header("Neural Network Approximation (First Order Conditions)")

    st.write("We use a neural network to approximate the Nash equilibrium by minimizing the squared first order conditions.")

    # User input for number of firms
    n_firms = st.sidebar.slider("Number of firms (n)", min_value=2, max_value=10, value=2, step=1)

    # User input for cost parameters
    st.sidebar.header("Cost parameters $c_i$")
    default_costs = [1.0] * n_firms
    costs = []
    for i in range(n_firms):
        costs.append(
            st.sidebar.slider(f"Firm {i+1} cost parameter ($c_{i+1}$)", min_value=0.1, max_value=3.0, value=default_costs[i], step=0.05)
        )
    costs = np.array(costs)

    # User input for neural network architecture
    st.sidebar.header("Neural Network Architecture")
    num_hidden_layers = st.sidebar.slider("Number of hidden layers", min_value=1, max_value=5, value=3, step=1)
    num_nodes = st.sidebar.slider("Nodes per hidden layer", min_value=2, max_value=50, value=10, step=1)
    learning_rate = st.sidebar.slider("Learning rate", min_value=0.0001, max_value=0.1, value=0.01, step=0.0001, format="%.4f")

    # Calculate button
    calculate = st.sidebar.button("Calculate")

    if calculate:
        # Neural network definition
        class NashNet(nn.Module):
            def __init__(self, n_firms, num_hidden_layers=3, num_nodes=10):
                super().__init__()
                layers = []
                layers.append(nn.Linear(n_firms, num_nodes))
                layers.append(nn.ReLU())
                for _ in range(num_hidden_layers - 1):
                    layers.append(nn.Linear(num_nodes, num_nodes))
                    layers.append(nn.ReLU())
                final_linear = nn.Linear(num_nodes, n_firms)
                nn.init.constant_(final_linear.bias, 0.5)  # Initialize bias to positive value
                layers.append(final_linear)
                layers.append(nn.Softplus())  # Ensure outputs are non-negative
                self.net = nn.Sequential(*layers)
            def forward(self, c):
                # c: tensor of shape (batch, n_firms) with [c1, ..., cn]
                return self.net(c)

        def first_order_conditions(x, costs):
            # x: shape (batch, n_firms)
            # costs: shape (batch, n_firms)
            # Vectorized version for stability and speed
            xi = x
            sum_x = x.sum(dim=1, keepdim=True)
            focs = 1 - 2*xi - (sum_x - xi) - costs*xi
            return focs

        # Training grid for cost parameters
        cost_grid = np.linspace(0.1, 3.0, 40)
        # Only vary the first firm's cost for plotting, keep others fixed
        cost_train = []
        for c1 in cost_grid:
            cost_vec = costs.copy()
            cost_vec[0] = c1
            cost_train.append(cost_vec)
        cost_train = np.array(cost_train)
        cost_train_tensor = torch.tensor(cost_train, dtype=torch.float32)

        # Neural network and optimizer
        net = NashNet(n_firms=n_firms, num_hidden_layers=num_hidden_layers, num_nodes=num_nodes)
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

        # Training loop
        epochs = 2000
        for epoch in range(epochs):
            optimizer.zero_grad()
            x_pred = net(cost_train_tensor)  # shape (batch, n_firms)
            focs = first_order_conditions(x_pred, cost_train_tensor)
            # Use .sum() instead of .mean() to avoid vanishing gradients for higher n
            loss = (focs**2).sum()
            loss.backward()
            optimizer.step()
            if epoch % 500 == 0:
                st.write(f"Epoch {epoch}, Loss: {loss.item():.6f}")

        # Get NN predictions for plotting
        with torch.no_grad():
            x_pred = net(cost_train_tensor).numpy()
        x1_nn = x_pred[:, 0]

        # Analytical solution for x1 as function of c1 (for fixed other costs)
        def analytical_nash(costs):
            n = len(costs)
            A = np.ones((n, n))
            np.fill_diagonal(A, 2 + np.array(costs))
            b = np.ones(n)
            x_star = np.linalg.solve(A, b)
            return x_star

        x1_analytical = []
        for c1 in cost_grid:
            cost_vec = costs.copy()
            cost_vec[0] = c1
            x_star = analytical_nash(cost_vec)
            x1_analytical.append(x_star[0])
        x1_analytical = np.array(x1_analytical)

        # Plotting
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot x1
        ax1.plot(cost_grid, x1_analytical, label="Analytical $x_1^*$", color='black', linewidth=2)
        ax1.plot(cost_grid, x1_nn, label="NN $x_1$", linestyle='--', color='red')
        ax1.set_xlabel("$c_1$")
        ax1.set_ylabel("$x_1$")
        ax1.set_title(f"$x_1$ as a function of $c_1$ (n={n_firms}, other $c_i$ fixed)")
        ax1.legend()

        # Compute and plot total output X
        X_analytical = []
        for c1 in cost_grid:
            cost_vec = costs.copy()
            cost_vec[0] = c1
            x_star = analytical_nash(cost_vec)
            X_analytical.append(x_star.sum())
        X_analytical = np.array(X_analytical)
        X_nn = x_pred.sum(axis=1)

        ax2.plot(cost_grid, X_analytical, label="Analytical $X^*$", color='black', linewidth=2)
        ax2.plot(cost_grid, X_nn, label="NN $X$", linestyle='--', color='blue')
        ax2.set_xlabel("$c_1$")
        ax2.set_ylabel("$X = \\sum_i x_i$")
        ax2.set_title(f"Total output $X$ as a function of $c_1$")
        ax2.legend()

        st.pyplot(fig)

with tab3:
    st.header("PyTorch Neural Network Code")

    st.markdown("Below we show the PyTorch code that defines and trains the neural network used to approximate the Nash equilibrium for $n$ firms. This is useful for understanding how the neural network is constructed and how it learns to solve the Cournot oligopoly model.")

    st.markdown("### 1. Importing Libraries")
    st.code(
        '''import torch
import torch.nn as nn
import numpy as np
''', language='python')

    st.markdown("""
    We import PyTorch for building and training the neural network, and NumPy for numerical operations.
    """)

    st.markdown("### 2. Neural Network Architecture (General $n$)")

    st.code(
        f'''class NashNet(nn.Module):
    def __init__(self, n_firms, num_hidden_layers={num_hidden_layers}, num_nodes={num_nodes}):
        super().__init__()
        layers = []
        layers.append(nn.Linear(n_firms, num_nodes))
        layers.append(nn.ReLU())
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(num_nodes, num_nodes))
            layers.append(nn.ReLU())
        final_linear = nn.Linear(num_nodes, n_firms)
        nn.init.constant_(final_linear.bias, 0.5)  # Initialize bias to positive value
        layers.append(final_linear)
        layers.append(nn.Softplus())  # Ensure outputs are non-negative
        self.net = nn.Sequential(*layers)
    def forward(self, c):
        # c: tensor of shape (batch, n_firms) with [c1, ..., cn]
        return self.net(c)
''', language='python')

    st.markdown("""
    This class defines the neural network for $n$ firms. The input is a vector $[c_1, ..., c_n]$ (the cost parameters), and the output is a vector $[x_1, ..., x_n]$ (the equilibrium quantities for each firm). The architecture is flexible: you can set the number of hidden layers and the number of nodes per layer. The final activation is a Softplus to ensure non-negative outputs.
    """)

    st.markdown("### 3. First Order Conditions Function (General $n$)")

    st.code(
        '''def first_order_conditions(x, costs):
    # x: shape (batch, n_firms)
    # costs: shape (batch, n_firms)
    # Vectorized version for stability and speed
    xi = x
    sum_x = x.sum(dim=1, keepdim=True)
    focs = 1 - 2*xi - (sum_x - xi) - costs*xi
    return focs
''', language='python')

    st.markdown("""
    This function computes the first order conditions for profit maximization for all $n$ firms, given their outputs and cost parameters. The Nash equilibrium is characterized by all first order conditions being zero.
    """)

    st.markdown("### 4. Training the Neural Network")

    st.code(
        '''# Training grid for cost parameters
cost_grid = np.linspace(0.1, 3.0, 40)
# Only vary the first firm's cost for plotting, keep others fixed
cost_train = []
for c1 in cost_grid:
    cost_vec = costs.copy()
    cost_vec[0] = c1
    cost_train.append(cost_vec)
cost_train = np.array(cost_train)
cost_train_tensor = torch.tensor(cost_train, dtype=torch.float32)

# Neural network and optimizer
net = NashNet(n_firms=n_firms, num_hidden_layers=num_hidden_layers, num_nodes=num_nodes)
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

# Training loop
epochs = 2000
for epoch in range(epochs):
    optimizer.zero_grad()
    x_pred = net(cost_train_tensor)  # shape (batch, n_firms)
    focs = first_order_conditions(x_pred, cost_train_tensor)
    loss = (focs**2).mean()
    loss.backward()
    optimizer.step()
''', language='python')

    st.markdown("""
    We create a grid of cost parameters $c_1$ (with other $c_i$ fixed) and train the neural network to minimize the mean squared error of the first order conditions. This means the network learns to output $x_1, ..., x_n$ that approximately solve the Nash equilibrium equations for each $c_1$.
    """)

    st.markdown("### 5. Analytical Solution (General $n$)")

    st.code(
        '''def analytical_nash(costs):
    n = len(costs)
    A = np.ones((n, n))
    np.fill_diagonal(A, 2 + np.array(costs))
    b = np.ones(n)
    x_star = np.linalg.solve(A, b)
    return x_star
''', language='python')

    st.markdown("""
    This function computes the analytical Nash equilibrium for $n$ firms by solving the system $A \\mathbf{x} = \\mathbf{1}$, where $A_{ii} = 2 + c_i$ and $A_{ij} = 1$ for $i \\neq j$.
    """)

    st.markdown("### 6. Using the Trained Network")

    st.code(
        '''with torch.no_grad():
    x_pred = net(cost_train_tensor).numpy()
x1_nn = x_pred[:, 0]
''', language='python')

    st.markdown("""
    After training, we use the network to predict the equilibrium quantities for each value of $c_1$.
    """)
