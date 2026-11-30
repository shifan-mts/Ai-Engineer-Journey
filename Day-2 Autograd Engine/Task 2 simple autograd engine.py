class Value:

  def __init__(self,data,children=(),_op='',label=''):
    self.grad = 0
    self.data = data
    self._prev = set(children)
    self._op = _op
    self.label = label
  def __add__(self,other):
    return Value(self.data+other.data
    ,(self,other),'+'
    )
  def __mul__(self,other):
    return Value(self.data*other.data
    ,(self,other),'*'
    )

def trace(root):
    nodes = set()
    edges = set()

    def build(v):
        if v not in nodes:
            nodes.add(v)

            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)

    return nodes, edges
a = Value(2.0,label='a')
b = Value(3.0,label='b')

c = a * b
d = c + a

nodes, edges = trace(d)

print("Nodes:", len(nodes))
print("Edges:", len(edges))