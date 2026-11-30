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


a = Value(2.0,label='a')
b = Value(3.0,label='b')

c = a*b
print(c.data)
print(c._prev)
print(c._op)