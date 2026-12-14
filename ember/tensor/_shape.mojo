"""Shape rules shared by tensor operations and their backward passes."""


def _broadcast_shape(a: List[Int], b: List[Int]) raises -> List[Int]:
    var rank = max(len(a), len(b))
    var shape = List[Int](length=rank, fill=1)
    for i in range(rank):
        var j = i + len(a) - rank
        var k = i + len(b) - rank
        var x = a[j] if j >= 0 else 1
        var y = b[k] if k >= 0 else 1
        if x != y and x != 1 and y != 1:
            raise Error(
                "incompatible broadcast shapes at dimension ",
                i,
                ": ",
                x,
                " and ",
                y,
            )
        # A zero extent broadcast against a singleton stays zero.
        shape[i] = y if x == 1 else x
    return shape^


struct _Reduction(Movable):
    """Group reduced dimensions last, in input order, to form dense rows."""

    var axes: List[Int]
    var order: List[Int]
    var result: List[Int]
    var width: Int
    var rows: Int

    def __init__(
        out self, shape: List[Int], dims: List[Int], keepdim: Bool
    ) raises:
        var rank = len(shape)
        var seen = List[Bool](length=max(rank, 1), fill=False)
        for dim in dims:
            var axis = dim + len(seen) if dim < 0 else dim
            if axis < 0 or axis >= len(seen):
                raise Error("axis ", dim, " out of range for rank ", rank)
            if seen[axis]:
                raise Error("duplicate reduction axis ", dim)
            seen[axis] = True
        self.axes = List[Int]()
        self.order = List[Int]()
        self.result = List[Int]()
        self.width = 1
        self.rows = 1
        for i in range(rank):
            if len(dims) == 0 or seen[i]:
                self.axes.append(i)
                self.width *= shape[i]
                if keepdim:
                    self.result.append(1)
            else:
                self.order.append(i)
                self.result.append(shape[i])
                self.rows *= shape[i]
        for axis in self.axes:
            self.order.append(axis)

    def inverse(self) -> List[Int]:
        var result = List[Int](length=len(self.order), fill=0)
        for i in range(len(self.order)):
            result[self.order[i]] = i
        return result^
