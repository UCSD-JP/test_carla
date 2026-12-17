"""Front <-> engine message encoding (jp 12-01). Connection.send() pickles torch CPU tensors by sharing their storage
through a file descriptor (torch's ForkingPickler reduction), which needs both processes to come from one parent; the
front (py3.8, torch 2.2) and the engine (py3.10, torch 2.9) do not, so send() fails at the first message ("digest sent
was rejected"). Here every tensor travels as raw bytes + dtype name + shape inside a plain pickle (protocol 4)."""
import pickle, torch

def _pack(x):
    if torch.is_tensor(x):
        t = x.detach().cpu().contiguous()
        b = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        return ("__tensor__", str(t.dtype).split(".")[-1], tuple(t.shape), b)
    if isinstance(x, dict): return {k: _pack(v) for k, v in x.items()}
    if isinstance(x, list): return [_pack(v) for v in x]
    if isinstance(x, tuple): return tuple(_pack(v) for v in x)
    return x

def _unpack(x):
    if isinstance(x, tuple) and len(x) == 4 and x[0] == "__tensor__":
        dt = getattr(torch, x[1])
        if not x[3]: return torch.empty(x[2], dtype=dt)
        return torch.frombuffer(bytearray(x[3]), dtype=torch.uint8).view(dt).reshape(x[2])
    if isinstance(x, dict): return {k: _unpack(v) for k, v in x.items()}
    if isinstance(x, list): return [_unpack(v) for v in x]
    if isinstance(x, tuple): return tuple(_unpack(v) for v in x)
    return x

def wsend(conn, obj): conn.send_bytes(pickle.dumps(_pack(obj), protocol=4))
def wrecv(conn): return _unpack(pickle.loads(conn.recv_bytes()))
