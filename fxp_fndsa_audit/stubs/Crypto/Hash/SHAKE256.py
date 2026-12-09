import hashlib
class _S:
    def __init__(self,data=b""): self._d=b"" if data is None else bytes(data)
    def update(self,d): self._d+=bytes(d)
    def read(self,n): return hashlib.shake_256(self._d).digest(int(n))
def new(data=None): return _S(data)
