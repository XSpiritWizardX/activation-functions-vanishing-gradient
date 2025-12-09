# Activation functions quick demo

Simple repo to compare Sigmoid, ReLU, and tanh activations with their gradients.

## Setup

```bash
pipenv install -r requirements.txt
pipenv shell
```

## Run the plot

```bash
python plot_activations.py
```

Matplotlib will open a window showing each activation and its derivative side by side.

## Run tests

```bash
pytest
```

Or with `pipenv`:

```bash
pipenv run pytest
```
