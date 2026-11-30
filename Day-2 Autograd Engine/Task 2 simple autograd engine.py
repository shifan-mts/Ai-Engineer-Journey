class Value:

  def __init__(self,data,children=(),_op='',label=''):
    self.grad = 0
    self.data = data
    self._prev = set(children)
    self._op = _op
    self.label = label


a = Value(2.0,label='a')
b = Value(3.0,label='b')

print(a.data)
print(a.grad)
#print(b.data)
print(a._prev)
print(a._op)
print(a.label)