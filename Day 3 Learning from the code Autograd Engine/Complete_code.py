
class Value:
    """ stores a single scalar value and its gradient """

    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        # internal variables used for autograd graph construction
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op # the op that produced this node, for graphviz / debugging / etc

    def __add__(self, other):
        # If ``other`` is a plain number, wrap it in a Value object. If it is
        # already a Value, keep it unchanged so its graph and gradient are preserved.
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # This runs later, when backward() reaches `out`. If this output
            # is z and we call z.backward(), backward() explicitly sets
            # z.grad = 1: the derivative of z with respect to itself is 1
            # (dz/dz = 1). That seed is then passed back to the inputs below.
            # For a + b, a change of 1 in either input changes the result by 1,
            # so pass `out.grad` back to both inputs.
            # Example: if x = 2 and y = 3, then z = x + y = 5.
            # Calling z.backward() starts with z.grad = 1, so x.grad and
            # y.grad each increase by 1: dz/dx = 1 and dz/dy = 1.
            self.grad += out.grad
            other.grad += out.grad
        # Store this rule to run later during backward(); it is not a previous
        # Value. The previous Values are stored in `out._prev` above.
        out._backward = _backward

        return out

    def __mul__(self, other):
        # Keep existing Value nodes (and their gradients); wrap plain numbers so they can join the graph.
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        # `int` and `float` are class objects. isinstance checks whether
        # `other` is an instance of either class (or a subclass), ensuring
        # the exponent is a plain numeric value rather than a Value node.
        # If not, assert raises AssertionError with this message.
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            # If out = x**n, the power rule gives d(out)/dx = n*x**(n-1).
            # out.grad is the upstream derivative dL/d(out), so the chain
            # rule gives dL/dx = dL/d(out) * d(out)/dx. Add this contribution
            # because x may affect the final result through multiple paths.
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        """Apply ReLU: keep positive values and clamp negatives to zero.

        The backward rule passes the upstream gradient through for positive
        inputs and blocks it otherwise (including at zero).
        """
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def backward(self):

        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # Apply the chain rule from the output back through the graph.
        #
        # `self` is the Value on which backward() was called, usually the final
        # result. We want the derivative of that result with respect to every
        # Value that contributed to it. At the starting point, the result's
        # derivative with respect to itself is always 1: d(self)/d(self) = 1.
        # This is why we seed its gradient with 1. In reverse-mode
        # differentiation, `grad` represents the derivative of the final result
        # with respect to that node, so this seed is the initial upstream
        # derivative passed into the graph.
        #
        # For example, if z = x + y and we call z.backward(), then `self` is z,
        # so z.grad starts at 1 (dz/dz). The addition backward rule multiplies
        # this upstream gradient by the local derivatives: dz/dx = 1 and
        # dz/dy = 1. Thus x.grad and y.grad each receive 1. If instead the
        # output were z = 3 * (x + y), the same initial dz/dz = 1 would flow
        # backward through the operations, and the chain rule would produce
        # dz/dx = 3 and dz/dy = 3.
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self): # -self
        return self * -1

    def __radd__(self, other): # other + self
        return self + other

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * other**-1

    def __rtruediv__(self, other): # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"


if __name__ == "__main__":
    # Run with: python Complete_code.py
    # Fresh Values are used for each example so gradients are easy to follow.
    def demonstrate(title, result, *named_values):
        print(f"\n--- {title} ---")
        print("Before backward:", result)
        result.backward()
        print("After backward:")
        for name, value in named_values:
            print(f"  {name} = {value}")

    # __init__ initializes data and a zero gradient; __repr__ formats a Value.
    x = Value(2)
    print("--- __init__ and __repr__ ---")
    print("x =", x)

    # __add__: each input gets the output gradient multiplied by 1.
    x, y = Value(2), Value(3)
    z = x + y
    demonstrate("__add__: z = x + y", z, ("x", x), ("y", y), ("z", z))

    # __mul__: local derivatives are y.data for x, and x.data for y.
    x, y = Value(2), Value(3)
    z = x * y
    demonstrate("__mul__: z = x * y", z, ("x", x), ("y", y), ("z", z))

    # __pow__: d(x**n)/dx = n*x**(n-1).
    x = Value(2)
    z = x**3
    demonstrate("__pow__: z = x**3", z, ("x", x), ("z", z))

    # relu passes gradients for positive input and blocks them for negative input.
    for number in (2, -2):
        x = Value(number)
        z = x.relu()
        demonstrate(f"relu: z = ReLU({number})", z, ("x", x), ("z", z))

    # backward builds a topological order, seeds the result gradient with 1,
    # then applies each local backward rule from result toward the leaves.
    # Since x occurs twice, its two path contributions are added: 2*x + 1 = 5.
    x = Value(2)
    z = x * x + x
    demonstrate("backward and gradient accumulation: z = x*x + x", z,
                ("x", x), ("z", z))

    # Convenience operators delegate to multiplication/addition/power rules.
    x = Value(3)
    z = -x
    demonstrate("__neg__: z = -x", z, ("x", x), ("z", z))

    x = Value(3)
    z = 4 + x
    demonstrate("__radd__: z = 4 + x", z, ("x", x), ("z", z))

    x = Value(3)
    z = x - 4
    demonstrate("__sub__: z = x - 4", z, ("x", x), ("z", z))

    x = Value(3)
    z = 4 - x
    demonstrate("__rsub__: z = 4 - x", z, ("x", x), ("z", z))

    x = Value(3)
    z = 4 * x
    demonstrate("__rmul__: z = 4 * x", z, ("x", x), ("z", z))

    x = Value(4)
    z = x / 2
    demonstrate("__truediv__: z = x / 2", z, ("x", x), ("z", z))

    x = Value(2)
    z = 8 / x
    demonstrate("__rtruediv__: z = 8 / x", z, ("x", x), ("z", z))